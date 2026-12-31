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
"""Check the explicit Omni mHC pre derivative against a closed-form example."""

import importlib

import numpy as np
import pytest

from tests.mark_utils import arg_mark


def _entry():
    import msadapter as torch

    importlib.import_module("omni_training_custom_ops")
    return torch.ops.custom.npu_manifold_constrained_hyper_connection_pre_grad


def _full(shape, value, dtype=None):
    import msadapter as torch

    return torch.full(shape, value, dtype=dtype or torch.float32, device="npu")


def _check(tensor, shape, dtype, expected):
    assert tuple(tensor.shape) == shape
    assert tensor.dtype == dtype
    np.testing.assert_allclose(tensor.float().asnumpy(), np.broadcast_to(expected, shape), rtol=1e-3, atol=1e-6)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=512.0)
@pytest.mark.parametrize("prefix,add_post,with_gamma", [
    ((1024,), False, True), ((1, 1024), True, True), ((1024,), False, False),
])
def test_mhc_pre_grad(prefix, add_post, with_gamma):
    """
    Feature: Omni mHC pre gradients.
    Description: Use uniform projections with centered logits, optional gamma and a residual gradient.
    Expectation: All defined gradients match the analytic derivatives for both TND and BSND.
    """
    import msadapter as torch

    op = _entry()
    n, d = 4, 512
    x = _full((*prefix, n, d), 1, torch.bfloat16)
    inv = 1 / np.sqrt(1 + 1e-6)
    dx_post = _full(x.shape, 1 / 128, x.dtype) if add_post else None
    grads = op.default(
        x, _full((24, n * d), 1 / (n * d)), _full((3,), 1), _full((*prefix, d), 1 / d, x.dtype),
        _full((*prefix, n), 1), _full((*prefix, n, n), 1), _full(prefix, float(inv)),
        _full((*prefix, 24), 1), _full((*prefix, n), 0.500001), _full((*prefix, n), 1),
        gamma=_full((n, d), 1) if with_gamma else None, grad_x_post=dx_post
    )
    # At zero logits the pre/post sigmoid derivatives are 1/4 and 1/2.
    # Each residual logit has unit gradient, giving 4/4 + 4/2 + 16 = 19.
    rows = np.repeat([0.25, 0.5, 1.0], [4, 4, 16])
    tokens = np.prod(prefix)
    assert len(grads) == 5
    dx = 0.500001 / d + 19 * (inv - inv ** 3) / (n * d) + (1 / 128 if add_post else 0.0)
    _check(grads[0], (*prefix, n, d), x.dtype, dx)
    _check(grads[1], (24, n * d), torch.float32, (tokens * inv * rows)[:, None])
    _check(grads[2], (3,), torch.float32, tokens * inv * np.array([1, 2, 16]))
    _check(grads[3], (24,), torch.float32, tokens * rows)
    if with_gamma:
        _check(grads[4], (n, d), torch.float32, tokens * inv * 19 / (n * d))
    else:
        # Omni 1.5 still allocates the fifth tensor but does not write a gradient without gamma.
        assert tuple(grads[4].shape) == (n, d)
        assert grads[4].dtype == torch.float32


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=256.0)
def test_mhc_pre_grad_keyword_only():
    """
    Feature: Omni pre backward schema.
    Description: Pass gamma by position after the ten required tensor arguments.
    Expectation: The dispatcher rejects this call before entering the kernel.
    """
    op = _entry()
    tensor = _full((1,), 1)
    with pytest.raises(TypeError):
        op(*([tensor] * 11))
