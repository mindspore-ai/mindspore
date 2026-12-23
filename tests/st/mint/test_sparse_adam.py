# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""SparseAdam uses the unified Tensor COO representation and native layout kernels."""
# pylint: disable=protected-access
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import _op_plugin, mint
from tests.mark_utils import arg_mark

mark = arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)


@pytest.fixture(autouse=True)
def cpu_pynative():
    """Run CPU PyNative with the sparse plugin bundled in the 910B wheel."""
    if not _op_plugin.initialize():
        raise RuntimeError("SparseAdam tests require the CPU operator plugin from the unified wheel.")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")


def gradient_pair(indices, values, shape, dtype):
    """Use the same column-oriented COO data in both frameworks."""
    return (ms.sparse_coo_tensor(ms.Tensor(indices), ms.Tensor(values), shape),
            torch.sparse_coo_tensor(torch.from_numpy(indices), torch.from_numpy(values), shape, dtype=dtype))


def check_state(opt, parameter, ref, reference):
    """Compare parameters, both dense moments and per-parameter steps."""
    np.testing.assert_allclose(parameter.asnumpy(), reference.detach().numpy(), rtol=3e-5, atol=3e-6)
    actual, expected = opt.state[parameter], ref.state[reference]
    assert actual['step'] == expected['step']
    for key in ('exp_avg', 'exp_avg_sq'):
        np.testing.assert_allclose(actual[key].asnumpy(), expected[key].numpy(), rtol=3e-5, atol=3e-6)


@mark
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('maximize', [False, True])
@pytest.mark.parametrize('shape,sparse_dim', [((), 0), ((4,), 1), ((4, 2), 1),
                                               ((3, 4), 2), ((3, 4, 2), 2), ((2, 3), 0)])
def test_sparse_adam_torch_sequence(shape, sparse_dim, maximize, dtype):
    """
    Feature: SparseAdam on unified COO and hybrid COO.
    Description: Compare duplicate/zero/empty/None gradients over several steps.
    Expectation: Parameters and moments match PyTorch without changing input gradients.
    """
    initial = np.asarray(np.arange(max(1, int(np.prod(shape))), dtype=dtype).reshape(shape) / 10, dtype=dtype)
    parameter = ms.Parameter(ms.Tensor(initial))
    reference = torch.nn.Parameter(torch.from_numpy(initial.copy()))
    opt = mint.optim.SparseAdam([parameter], lr=0.03, betas=(0.5, 0.75), eps=1e-4, maximize=maximize)
    ref = torch.optim.SparseAdam([reference], lr=0.03, betas=(0.5, 0.75), eps=1e-4, maximize=maximize)
    tdtype = reference.dtype
    for step, nnz in enumerate((3, 2, 0, None, 2)):
        if nnz is None:
            opt((None,))
            reference.grad = None
            ref.step()
        else:
            indices = np.zeros((sparse_dim, nnz), dtype=np.int64)
            if nnz and sparse_dim:
                indices[:, -1] = 1
            values = np.arange(nnz * max(1, int(np.prod(shape[sparse_dim:]))), dtype=dtype)
            values = values.reshape((nnz,) + shape[sparse_dim:]) / 7 - 0.25
            if step == 1:
                values.fill(0)
            gradient, tgradient = gradient_pair(indices, values, shape, tdtype)
            assert type(gradient) is ms.Tensor  # pylint: disable=unidiomatic-typecheck
            before_indices = gradient._indices().asnumpy().copy()
            before_values = gradient._values().asnumpy().copy()
            opt((gradient,))
            reference.grad = tgradient
            ref.step()
            np.testing.assert_array_equal(gradient._indices().asnumpy(), before_indices)
            np.testing.assert_array_equal(gradient._values().asnumpy(), before_values)
        check_state(opt, parameter, ref, reference)


@mark
def test_sparse_adam_groups_reload_and_retained_grad():
    """
    Feature: Parameter groups and checkpoint continuation.
    Description: Reload moments and Tensor lr; exercise step/closure/zero_grad.
    Expectation: Resumed updates agree and zero_grad clears the shared gradient storage.
    """
    first = ms.Parameter(ms.Tensor(np.ones((4, 2), np.float32)))
    second = ms.Parameter(ms.Tensor(np.ones((4, 2), np.float32)))
    rate = ms.Tensor([0.02], ms.float32)
    opt = mint.optim.SparseAdam([{'params': [first], 'lr': rate}, {'params': [second], 'maximize': True}])
    g = ms.sparse_coo_tensor(ms.Tensor([[1, 1]], ms.int64), ms.Tensor([[1., 2.], [-0.5, 1.]]), first.shape)
    opt((g, None))
    assert second not in opt.state
    opt((None, g))
    new_first = ms.Parameter(first.copy())
    new_second = ms.Parameter(second.copy())
    resumed = mint.optim.SparseAdam([{'params': [new_first]}, {'params': [new_second]}])
    resumed.load_state_dict(opt.state_dict())
    opt((g, g))
    resumed((g, g))
    for left, right in zip(opt.parameters, resumed.parameters):
        np.testing.assert_array_equal(left.asnumpy(), right.asnumpy())
        for key in ('exp_avg', 'exp_avg_sq'):
            np.testing.assert_array_equal(opt.state[left][key].asnumpy(), resumed.state[right][key].asnumpy())
    new_first._grad = g
    loss = ms.Tensor(3.)
    assert resumed.step(lambda: loss) is loss
    resumed.zero_grad(False)
    assert new_first._grad._nnz() == 0
    assert g._nnz() == 0
    before = new_first.asnumpy().copy()
    step = resumed.state[new_first]['step']
    resumed.step()
    assert resumed.state[new_first]['step'] == step + 1
    np.testing.assert_array_equal(new_first.asnumpy(), before)
    resumed.zero_grad()
    assert new_first._grad is None


@mark
@pytest.mark.parametrize('kind', ['dense', 'csr', 'shape', 'dtype'])
def test_sparse_adam_reject_invalid_gradients(kind):
    """
    Feature: Gradient contract.
    Description: Reject unsupported layouts and mismatched metadata before state creation.
    Expectation: Clear errors and untouched parameters.
    """
    parameter = ms.Parameter(ms.Tensor(np.ones((3, 2), np.float32)))
    opt = mint.optim.SparseAdam([parameter])
    if kind == 'dense':
        gradient = ms.Tensor(np.zeros((3, 2), np.float32))
    elif kind == 'csr':
        gradient = ms.sparse_csr_tensor(ms.Tensor([0, 1, 1, 1], ms.int64), ms.Tensor([1], ms.int64),
                                        ms.Tensor([1.]), (3, 2))
    else:
        gradient = ms.sparse_coo_tensor(ms.Tensor([[1]], ms.int64),
                                        ms.Tensor([[1., 2.]], ms.float64 if kind == 'dtype' else ms.float32),
                                        (4, 2) if kind == 'shape' else (3, 2))
    with pytest.raises((RuntimeError, ValueError)):
        opt((gradient,))
    assert parameter not in opt.state
    np.testing.assert_array_equal(parameter.asnumpy(), np.ones((3, 2), np.float32))


@mark
@pytest.mark.parametrize('dtype,tdtype', [(ms.float16, torch.float16), (ms.bfloat16, torch.bfloat16)])
@pytest.mark.parametrize('eps', [1e-8, 1e-4])
def test_sparse_adam_low_precision(dtype, tdtype, eps):
    """
    Feature: Low precision masked updates.
    Description: Compare seeded and zero moments, stored zero and duplicate coordinates.
    Expectation: Parameters and moments retain dtype and match the fixed CPU reference.
    """
    parameter = ms.Parameter(ms.Tensor(np.ones((4, 2), np.float32), dtype))
    reference = torch.nn.Parameter(torch.ones((4, 2), dtype=tdtype))
    opt = mint.optim.SparseAdam([parameter], lr=0.01, eps=eps)
    ref = torch.optim.SparseAdam([reference], lr=0.01, eps=eps)
    for value in (1., 0., -0.5):
        indices = np.array([[1, 1, 3]], np.int64)
        values = np.full((3, 2), value, np.float32)
        gradient = ms.sparse_coo_tensor(ms.Tensor(indices), ms.Tensor(values, dtype), parameter.shape)
        reference.grad = torch.sparse_coo_tensor(torch.from_numpy(indices),
                                                  torch.from_numpy(values).to(tdtype), reference.shape)
        opt((gradient,))
        ref.step()
        assert parameter.dtype == dtype
        np.testing.assert_allclose(parameter.float().asnumpy(), torch.detach(reference).float().numpy(),
                                   rtol=0, atol=0.008 if dtype == ms.bfloat16 else 0.001)
        for key in ('exp_avg', 'exp_avg_sq'):
            assert opt.state[parameter][key].dtype == dtype
            np.testing.assert_allclose(opt.state[parameter][key].float().asnumpy(),
                                       ref.state[reference][key].float().numpy(), rtol=0.02, atol=0.001)
