# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.exir import ExecutorchBackendConfig, to_edge_transform_and_lower
from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401
from executorch.runtime import Runtime

_SHAPE = (1, 2, 1, 3)


def _run(model: torch.nn.Module, inputs, config=None):
    program = to_edge_transform_and_lower(
        torch.export.export(model.eval(), inputs)
    ).to_executorch(config or ExecutorchBackendConfig())
    method = Runtime.get().load_program(program.buffer).load_method("forward")
    return method.execute(list(inputs)), program


class CopyWrittenConstantsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.x = torch.full(_SHAPE, 5.0)

    def _assert_close(self, actual, expected) -> None:
        expected_values = expected if isinstance(expected, tuple) else (expected,)
        self.assertEqual(len(actual), len(expected_values))
        for got, want in zip(actual, expected_values):
            torch.testing.assert_close(got, want.detach(), rtol=0, atol=0)

    def test_to_copy_of_buffer_is_not_written_through(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("w", torch.ones(_SHAPE))

            def forward(self, x):
                copied = self.w.to(torch.float32, copy=True)
                torch.ops.llama.update_cache(x, copied, 0)
                return copied - self.w

        model = Model()
        expected = model(self.x)
        actual, _ = _run(model, (self.x,))
        self._assert_close(actual, expected)
        again, _ = _run(model, (self.x,))
        self._assert_close(again, expected)

    def test_slice_copy_of_buffer_is_not_written_through(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("w", torch.ones(_SHAPE))

            def forward(self, x):
                copied = torch.slice_copy(self.w, 1, 0, 2)
                torch.ops.llama.update_cache(x, copied, 0)
                return copied - self.w

        model = Model()
        expected = model(self.x)
        actual, _ = _run(model, (self.x,))
        self._assert_close(actual, expected)

    def test_view_copy_of_buffer_does_not_change_other_constants(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("w", torch.ones(_SHAPE))
                self.register_buffer("p", torch.ones(_SHAPE))

            def forward(self, x):
                viewed = torch.view_copy(self.p, _SHAPE)
                torch.ops.llama.update_cache(x, viewed, 0)
                return self.w + x, viewed + 1

        model = Model()
        expected = model(self.x)
        actual, _ = _run(model, (self.x,))
        self._assert_close(actual, expected)

    def test_folded_clone_is_not_written_through(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("w", torch.ones(_SHAPE))

            def forward(self, x):
                copied = self.w.clone()
                torch.ops.llama.update_cache(x, copied, 0)
                return copied - self.w

        model = Model()
        expected = model(self.x)
        actual, _ = _run(
            model,
            (self.x,),
            ExecutorchBackendConfig(do_quant_fusion_and_const_prop=True),
        )
        self._assert_close(actual, expected)

    def test_writing_one_parameter_leaves_an_equal_parameter_unchanged(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p = torch.nn.Parameter(torch.ones(_SHAPE), requires_grad=False)
                self.p2 = torch.nn.Parameter(torch.ones(_SHAPE), requires_grad=False)

            def forward(self, x):
                torch.ops.llama.update_cache(x, self.p, 0)
                return self.p2 + x, self.p + 1

        model = Model()
        expected = model(self.x)
        actual, program = _run(model, (self.x,))
        # The mutated parameter is returned as a user output after lowering.
        self._assert_close(actual[-2:], expected)
        second = (
            Runtime.get()
            .load_program(program.buffer)
            .load_method("forward")
            .execute([self.x])
        )
        self._assert_close(second[-2:], expected)

    def test_equal_empty_buffers_keep_independent_writes(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, x):
                first = torch.empty_like(x)
                second = torch.empty_like(x)
                torch.ops.llama.update_cache(x, first, 0)
                torch.ops.llama.update_cache(x + 1, second, 0)
                return first - second

        model = Model()
        expected = model(self.x)
        actual, _ = _run(
            model,
            (self.x,),
            ExecutorchBackendConfig(do_quant_fusion_and_const_prop=True),
        )
        self._assert_close(actual, expected)

    def test_mutable_buffer_write_still_updates_the_buffer(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("cache", torch.zeros(_SHAPE))

            def forward(self, x):
                self.cache.add_(x)
                return self.cache + 0

        model = Model()
        first_expected = model(self.x)
        program = to_edge_transform_and_lower(
            torch.export.export(Model().eval(), (self.x,))
        ).to_executorch()
        method = Runtime.get().load_program(program.buffer).load_method("forward")
        torch.testing.assert_close(
            method.execute([self.x])[0], first_expected, rtol=0, atol=0
        )
        second_expected = model(self.x)
        torch.testing.assert_close(
            method.execute([self.x])[0], second_expected, rtol=0, atol=0
        )
