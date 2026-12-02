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
"""PyNative graph recording must preserve internal double scalar constants."""
import numpy as np
import pytest
import torch

import mindspore as ms
from tests.mark_utils import arg_mark


class CosineLossNet(ms.nn.Cell):
    def construct(self, x, y, target):
        return ms.mint.nn.functional.cosine_embedding_loss(x, y, target, 0.0, 'mean')


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.float64])
def test_save_graphs_internal_float64_scalar(dtype, tmp_path):
    """
    Feature: PyNative forward graph IDs for Float64 scalar values.
    Description: Record a Cell gradient whose internal AddScalar uses the double EPS constant.
    Expectation: Forward/grad retain dtype and match torch while the IR is saved without a crash.
    """
    old_save = ms.get_context('save_graphs')
    old_path = ms.get_context('save_graphs_path')
    numpy_dtype = np.float64 if dtype == ms.float64 else np.float32
    x_np = np.array([1, 2, 3], numpy_dtype)
    y_np = np.array([3, 2, 1], numpy_dtype)
    tx = torch.tensor(x_np, requires_grad=True)
    ty = torch.tensor(y_np, requires_grad=True)
    expected = torch.nn.functional.cosine_embedding_loss(tx, ty, torch.tensor(-1), margin=0.0, reduction='mean')
    expected.backward()
    try:
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend', save_graphs=2, save_graphs_path=str(tmp_path))
        out, (dx, dy) = ms.value_and_grad(CosineLossNet(), (0, 1))(
            ms.Tensor(x_np, dtype), ms.Tensor(y_np, dtype), ms.Tensor(-1, ms.int64))
        assert out.dtype == dtype and dx.dtype == dtype and dy.dtype == dtype
        tolerance = 1e-3 if dtype == ms.float16 else 1e-5
        np.testing.assert_allclose(out.asnumpy(), expected.detach().numpy(), rtol=tolerance, atol=tolerance)
        np.testing.assert_allclose(dx.asnumpy(), tx.grad.numpy(), rtol=tolerance, atol=tolerance)
        np.testing.assert_allclose(dy.asnumpy(), ty.grad.numpy(), rtol=tolerance, atol=tolerance)
        ms.runtime.synchronize()
        assert list(tmp_path.rglob('*.ir'))
    finally:
        ms.set_context(save_graphs=old_save, save_graphs_path=old_path)
