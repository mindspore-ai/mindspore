# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Ascend TensorMove must copy complex128 without CPU kernel fallback."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, nn, ops
from tests.mark_utils import arg_mark


class TensorMoveNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.move = ops.Primitive("TensorMove")

    def construct(self, x):
        return self.move(x)


class InplaceMulNet(nn.Cell):
    def construct(self, x, other):
        out = x * 1
        return out.mul_(other)


class InplaceMulGrad(nn.Cell):
    def __init__(self):
        super().__init__()
        self.net = InplaceMulNet()
        self.grad = ops.GradOperation(get_all=True, sens_param=True)

    def construct(self, x, other, sens):
        return self.grad(self.net)(x, other, sens)


def _check_copy(net, shape, case_id):
    # Preserve every bit, including NaN payloads, infinities and signed zero.
    patterns = np.array([0, 0x8000000000000000, 0x7FF0000000000000,
                         0xFFF0000000000000, 0x7FF8000000000042,
                         0x3FF0000000000000, 1, 0xBFF0000000000000], dtype=np.uint64)
    count = int(np.prod(shape, dtype=np.int64))
    for repeat in range(2):
        # Change every invocation, including revisiting a dynamic shape. Keep a
        # unique finite word so rotation cannot repeat an earlier input pattern.
        invocation = case_id * 2 + repeat
        words = np.resize(np.roll(patterns, invocation % patterns.size), count * 2)
        if words.size:
            words[-1] = np.uint64(0x3FF0000000000000 + invocation)
        data = words.view(np.complex128).reshape(shape)
        copied = net(Tensor(data))
        assert copied.dtype == ms.complex128
        assert copied.shape == shape
        np.testing.assert_array_equal(copied.asnumpy().reshape(-1).view(np.uint64), words)


def _run_strict_checks(jit_level):
    ms.set_context(mode=ms.GRAPH_MODE, device_target="Ascend", jit_config={"jit_level": jit_level})
    for case_id, shape in enumerate([(), (17,), (2, 3), (0, 3), (1,) * 8]):
        _check_copy(TensorMoveNet(), shape, case_id)

    dynamic_net = TensorMoveNet()
    dynamic_net.set_inputs(Tensor(shape=[None, None], dtype=ms.complex128))
    for case_id, shape in enumerate([(2, 3), (5, 7), (0, 3), (1, 1), (2, 3)]):
        _check_copy(dynamic_net, shape, case_id)

    original = np.array([1 + 2j, -3 + 4j], dtype=np.complex128)
    x = Tensor(original.copy())
    copied = TensorMoveNet()(x)
    x.mul_(2)
    np.testing.assert_array_equal(x.asnumpy(), original * 2)
    np.testing.assert_array_equal(copied.asnumpy(), original)

    for dtype in [np.complex128, np.complex64, np.float32]:
        for x_shape, y_shape in [((), ()), ((3, 3), (3, 3)), ((3, 3), (1, 3))]:
            x = np.arange(int(np.prod(x_shape))).reshape(x_shape) + 1
            y = np.arange(int(np.prod(y_shape))).reshape(y_shape) + 2
            sens = np.ones(x_shape) * 3
            if np.issubdtype(dtype, np.complexfloating):
                x = x + 2j
                y = y - 3j
                sens = sens + 4j
            x, y, sens = (a.astype(dtype) for a in (x, y, sens))
            grad = InplaceMulGrad()
            for _ in range(2):
                dx, dy = grad(Tensor(x.copy()), Tensor(y.copy()), Tensor(sens.copy()))
                expected_dy = sens * np.conj(x)
                if y_shape != x_shape:
                    expected_dy = expected_dy.sum(axis=0, keepdims=True)
                np.testing.assert_allclose(dx.asnumpy(), sens * np.conj(y), rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(dy.asnumpy(), expected_dy, rtol=1e-6, atol=1e-6)
    print(f"STRICT_COMPLEX128_PASS {jit_level}", flush=True)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.00)
@pytest.mark.parametrize("jit_level", ["O0", "O1"])
def test_tensor_move_complex128_without_backoff(jit_level):
    """
    Feature: Ascend complex128 TensorMove and inplace multiplication gradients.
    Description: Check bitwise copies, scalar/empty/dynamic shapes, repeated launches,
                 independent storage and complex gradients with kernel fallback disabled.
    Expectation: Copies and gradients are correct in both O0 and O1.
    """
    # Kernel selection caches this variable on first use. A fresh process prevents
    # another test's earlier kernel selection from silently enabling CPU fallback.
    env = dict(os.environ, MS_DISABLE_KERNEL_BACKOFF="1")
    root = str(Path(__file__).resolve().parents[4])
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run([sys.executable, str(Path(__file__).resolve()), jit_level],
                   env=env, check=True, timeout=300)


if __name__ == "__main__":
    _run_strict_checks(sys.argv[1])
