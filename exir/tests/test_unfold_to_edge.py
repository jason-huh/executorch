# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.exir import to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from torch.export import export


class TestUnfoldToEdge(unittest.TestCase):
    def test_to_edge_accepts_unfold(self) -> None:
        class Unfold(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.unfold(dimension=-1, size=3, step=2)

        exported = export(Unfold(), (torch.randn(2, 16),), strict=True)
        edge = to_edge(exported)
        targets = [
            node.target
            for node in edge.exported_program().graph.nodes
            if node.op == "call_function"
        ]
        self.assertIn(exir_ops.edge.aten.unfold_copy.default, targets)
        self.assertNotIn(exir_ops.edge.aten.unfold.default, targets)
