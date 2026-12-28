# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import logging
from typing import Dict

import torch

from executorch.exir.dialects._ops import ops
from executorch.exir.passes.replace_view_copy_with_view_pass import (
    _alias_root,
    _mutated_inputs,
)
from torch.fx.passes.infra.pass_base import PassBase, PassResult


def _is_view_copy(node: torch.fx.Node) -> bool:
    return node.op == "call_function" and node.target in (
        torch.ops.aten.view_copy.default,
        ops.edge.aten.view_copy.default,
    )


def _rebase_crosses_mutation(node: torch.fx.Node, intermediate: torch.fx.Node) -> bool:
    """Return True if rebasing ``node`` onto ``intermediate``'s base is unsafe.

    A later view of a copy must keep seeing that copy. If the copy or its base
    is written after the copy is created, pointing the later view at the base
    would read the write, or miss a write to the copy.
    """
    aliases = frozenset()
    roots: Dict[torch.fx.Node, torch.fx.Node] = {}
    watched = {
        _alias_root(intermediate, aliases, roots),
        _alias_root(intermediate.args[0], aliases, roots),
    }
    seen_intermediate = False
    for current in node.graph.nodes:
        if current is intermediate:
            seen_intermediate = True
            continue
        if not seen_intermediate or current is node:
            continue
        mutated = {
            _alias_root(mutated_node, aliases, roots)
            for mutated_node in _mutated_inputs(current)
        }
        if watched & mutated:
            return True
    return False


class NormalizeViewCopyBasePass(PassBase):
    """
    Point each view_copy to the first upstream non-view.

    After this pass, the base of each view_copy is not a view_copy.

    When combined with dead-code elimination, this pass removes redundant
    view_copy nodes.
    """

    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:
        n_updated = 0
        for module in graph_module.modules():
            if not isinstance(module, torch.fx.GraphModule):
                continue
            for node in module.graph.nodes:
                if _is_view_copy(node):
                    base, size = node.args
                    if _is_view_copy(base) and not _rebase_crosses_mutation(node, base):
                        # Point base to bases's base and update node's args
                        # Base's base will not be a view_copy because we iterate
                        # through the graph in topological order, replacing as we go.
                        base = base.args[0]
                        node.args = (base, size)
                        n_updated += 1

            module.recompile()

        logging.debug(f"Updated the base on {n_updated} view_copy nodes.")
        return PassResult(graph_module, n_updated > 0)

    def ensures(self, graph_module: torch.fx.GraphModule) -> None:
        for module in graph_module.modules():
            if not isinstance(module, torch.fx.GraphModule):
                continue
            for node in module.graph.nodes:
                if _is_view_copy(node):
                    base, size = node.args
                    # Nested view_copy is kept when rebasing would cross a write.
                    if _is_view_copy(base):
                        assert _rebase_crosses_mutation(node, base)
