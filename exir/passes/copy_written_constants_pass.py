# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import operator
from typing import Dict, List, Set

import torch
from executorch.exir.dialects._ops import ops as exir_ops
from torch.export.exported_program import ExportedProgram, InputKind

_AUTO_FUNCTIONALIZED = {
    torch.ops.higher_order.auto_functionalized,
    torch.ops.higher_order.auto_functionalized_v2,
}

_VIEW_TARGETS = {
    operator.getitem,
    torch.ops.aten.view.default,
    torch.ops.aten.view_copy.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.slice_copy.Tensor,
    torch.ops.aten.select.int,
    torch.ops.aten.permute.default,
    torch.ops.aten.permute_copy.default,
    torch.ops.aten.transpose.int,
    torch.ops.aten.t.default,
    torch.ops.aten.squeeze.default,
    torch.ops.aten.squeeze_copy.default,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.unsqueeze_copy.default,
    torch.ops.aten.expand.default,
    torch.ops.aten.expand_copy.default,
    exir_ops.edge.aten.view_copy.default,
    exir_ops.edge.aten.permute_copy.default,
    exir_ops.edge.aten.slice_copy.Tensor,
    exir_ops.edge.aten.select_copy.int,
    exir_ops.edge.aten.squeeze_copy.default,
    exir_ops.edge.aten.unsqueeze_copy.default,
    exir_ops.edge.aten.expand_copy.default,
}


def _constant_placeholder_names(program: ExportedProgram) -> Set[str]:
    mutable_buffers = set(program.graph_signature.buffers_to_mutate.values())
    names: Set[str] = set()
    for spec in program.graph_signature.input_specs:
        if spec.kind in (InputKind.PARAMETER, InputKind.CONSTANT_TENSOR):
            names.add(spec.arg.name)
        elif spec.kind == InputKind.BUFFER and spec.target not in mutable_buffers:
            names.add(spec.arg.name)
    return names


def _alias_root(node: torch.fx.Node) -> torch.fx.Node:
    current = node
    seen: Set[torch.fx.Node] = set()
    while current.op == "call_function" and current not in seen:
        seen.add(current)
        if current.target not in _VIEW_TARGETS and not getattr(
            current.target, "is_view", False
        ):
            break
        if not current.args or not isinstance(current.args[0], torch.fx.Node):
            break
        current = current.args[0]
    return current


def _is_copy_op(target: object) -> bool:
    name = str(target)
    return "clone" in name or "to_copy" in name


def _clones_constant(node: torch.fx.Node, constant_names: Set[str]) -> bool:
    if node.op != "call_function" or not node.args or not _is_copy_op(node.target):
        return False
    src = node.args[0]
    if not isinstance(src, torch.fx.Node):
        return False
    root = _alias_root(src)
    return root.op == "placeholder" and root.name in constant_names


def _aliases_constant(node: torch.fx.Node, constant_names: Set[str]) -> bool:
    root = _alias_root(node)
    if root.op == "placeholder" and root.name in constant_names:
        return True
    return _clones_constant(root, constant_names)


def _mutated_bases(node: torch.fx.Node) -> List[torch.fx.Node]:
    if node.target == torch.ops.higher_order.auto_functionalized_v2:
        bases = node.kwargs.get("_all_bases", [])
        return [base for base in bases if isinstance(base, torch.fx.Node)]
    if node.target == torch.ops.higher_order.auto_functionalized:
        op = node.args[0] if node.args else None
        schema = getattr(op, "_schema", None)
        if schema is None:
            return []
        bases: List[torch.fx.Node] = []
        for schema_arg in schema.arguments:
            alias_info = schema_arg.alias_info
            if alias_info is None or not alias_info.is_write:
                continue
            value = node.kwargs.get(schema_arg.name)
            if isinstance(value, torch.fx.Node):
                bases.append(value)
        return bases
    return []


def _clone_before(
    graph: torch.fx.Graph, before: torch.fx.Node, base: torch.fx.Node
) -> torch.fx.Node:
    with graph.inserting_before(before):
        clone = graph.call_function(exir_ops.edge.aten.clone.default, (base,))
    if "val" in base.meta:
        clone.meta["val"] = base.meta["val"]
    if "spec" in base.meta:
        clone.meta["spec"] = base.meta["spec"]
    return clone


def copy_written_constants_pass(program: ExportedProgram) -> ExportedProgram:
    """
    Copy a constant before a functionalized operator writes it.

    to_executorch turns auto_functionalized custom ops back into in-place
    writes. Earlier passes can drop the copy that made the written tensor
    unique, so the write lands on a parameter, buffer, or lifted constant.
    Equal constants also share one buffer, so the write can change other
    constants and, for a mapped program, fault on read-only storage.
    """
    constant_names = _constant_placeholder_names(program)
    if not constant_names:
        return program

    graph = program.graph_module.graph
    replacements: Dict[torch.fx.Node, List[torch.fx.Node]] = {}
    changed = False

    for node in list(graph.nodes):
        if node.op != "call_function" or node.target not in _AUTO_FUNCTIONALIZED:
            continue
        bases = _mutated_bases(node)
        if not bases:
            continue
        new_bases: List[torch.fx.Node] = []
        node_changed = False
        for base in bases:
            if _aliases_constant(base, constant_names):
                new_bases.append(_clone_before(graph, node, base))
                node_changed = True
            else:
                new_bases.append(base)
        if node_changed:
            replacements[node] = new_bases
            changed = True

    if not changed:
        return program

    for node, new_bases in replacements.items():
        if node.target == torch.ops.higher_order.auto_functionalized_v2:
            kwargs = dict(node.kwargs)
            kwargs["_all_bases"] = new_bases
            node.kwargs = kwargs
        else:
            op = node.args[0]
            schema = op._schema
            kwargs = dict(node.kwargs)
            write_names = [
                schema_arg.name
                for schema_arg in schema.arguments
                if schema_arg.alias_info is not None and schema_arg.alias_info.is_write
            ]
            for name, base in zip(write_names, new_bases):
                kwargs[name] = base
            node.kwargs = kwargs

    program.graph_module.recompile()
    return program
