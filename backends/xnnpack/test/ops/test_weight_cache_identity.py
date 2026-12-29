# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
import torch.nn.functional as F
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    get_symmetric_quantization_config,
    XNNPACKQuantizer,
)
from executorch.exir import to_edge_transform_and_lower
from executorch.runtime import Runtime
from torch.export import export
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e


def _lower(model, inputs):
    return (
        to_edge_transform_and_lower(
            export(model, inputs), partitioner=[XnnpackPartitioner()]
        )
        .to_executorch()
        .buffer
    )


def _run(buffer, inputs, cache):
    method = (
        Runtime.get()
        .load_program(
            buffer, backend_options={"XnnpackBackend": {"weight_cache_enabled": cache}}
        )
        .load_method("forward")
    )
    return method.execute(inputs)


class TestWeightCacheIdentity(unittest.TestCase):
    def _assert_matches(self, model, inputs, cache, atol=1e-4, rtol=1e-4):
        buffer = _lower(model, inputs)
        expected = model(*inputs)
        actual = _run(buffer, inputs, cache)
        if not isinstance(expected, tuple):
            expected = (expected,)
        for actual_value, expected_value in zip(actual, expected):
            torch.testing.assert_close(
                actual_value, expected_value, atol=atol, rtol=rtol
            )

    def test_shared_int8_weight_two_scales(self):
        # pytorch/executorch#27357: one int8 buffer, two dequant scales.
        q = torch.ops.quantized_decomposed

        def int8(x, scale):
            args = (scale, 0, -128, 127, torch.int8)
            return q.dequantize_per_tensor(q.quantize_per_tensor(x, *args), *args)

        class TwoScales(torch.nn.Module):
            def __init__(self):
                super().__init__()
                weight = torch.randint(-127, 128, (8, 8), dtype=torch.int8)
                self.register_buffer("weight", weight)

            def linear(self, x, scale):
                weight = q.dequantize_per_tensor(
                    self.weight, scale, 0, -127, 127, torch.int8
                )
                return int8(F.linear(int8(x, 2**-5), weight), 2**-4)

            def forward(self, x):
                return self.linear(x, 2**-9), self.linear(x, 2**-8)

        torch.manual_seed(0)
        model = TwoScales().eval()
        inputs = (torch.randn(4, 8),)
        for cache in (False, True):
            with self.subTest(weight_cache_enabled=cache):
                self._assert_matches(model, inputs, cache, atol=0.05, rtol=0.05)

    def test_float_linears_swapped_shapes(self):
        # pytorch/executorch#27343: same float bytes, swapped linear shapes.
        model = torch.nn.Sequential(
            torch.nn.Linear(4, 8, bias=False), torch.nn.Linear(8, 4, bias=False)
        ).eval()
        for layer in model:
            torch.nn.init.constant_(layer.weight, 0.25)
        inputs = (torch.randn(2, 4),)
        for cache in (False, True):
            with self.subTest(weight_cache_enabled=cache):
                self._assert_matches(model, inputs, cache)

    def test_int8_linear_used_twice(self):
        # pytorch/executorch#27343: one int8 Linear, two inputs, two output scales.
        class Twice(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(16, 8)

            def forward(self, x, y):
                return self.linear(x), self.linear(y)

        torch.manual_seed(0)
        x = torch.linspace(0, 1, 64).view(4, 16)
        inputs = (x, x**4)
        quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config())
        prepared = prepare_pt2e(export(Twice(), inputs).module(), quantizer)
        prepared(*inputs)
        model = convert_pt2e(prepared)
        for cache in (False, True):
            with self.subTest(weight_cache_enabled=cache):
                self._assert_matches(model, inputs, cache, atol=0.02, rtol=0.02)
