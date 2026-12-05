"""Exercise the optional C ABI with borrowed CPU storage and owned result buffers."""
import ctypes as C
import os
from pathlib import Path

import pytest
import torch


class Desc(C.Structure):
    pass


Desc._fields_ = [
    ('version', C.c_uint32), ('struct_size', C.c_uint32),
    ('layout', C.c_uint32), ('coalesced', C.c_uint32),
    ('dtype', C.c_char_p), ('shape', C.POINTER(C.c_int64)), ('ndim', C.c_uint64),
    ('data', C.c_void_p), ('capacity_bytes', C.c_uint64),
    ('strides', C.POINTER(C.c_int64)), ('storage_offset', C.c_uint64),
    ('components', C.POINTER(Desc)), ('component_count', C.c_uint64),
]


class Arg(C.Structure):
    _fields_ = [('kind', C.c_uint32), ('reserved', C.c_uint32),
                ('tensor', C.POINTER(Desc)), ('integer', C.c_int64), ('real', C.c_double),
                ('integers', C.POINTER(C.c_int64)), ('count', C.c_uint64), ('text', C.c_char_p)]


class Bridge(C.Structure):
    _fields_ = [
        ('version', C.c_uint32), ('struct_size', C.c_uint32),
        ('supports', C.CFUNCTYPE(C.c_int, C.c_char_p)),
        ('execute', C.CFUNCTYPE(C.c_int, C.c_char_p, C.POINTER(Arg), C.c_uint64,
                                C.POINTER(C.c_void_p), C.c_char_p, C.c_uint64)),
        ('describe', C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(Desc), C.c_char_p, C.c_uint64)),
        ('copy_result', C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(Desc), C.c_char_p, C.c_uint64)),
        ('release', C.CFUNCTYPE(None, C.c_void_p)),
        ('execute_out', C.CFUNCTYPE(C.c_int, C.c_char_p, C.POINTER(Arg), C.c_uint64,
                                    C.POINTER(Desc), C.c_char_p, C.c_uint64)),
        ('execute_dynamic_out', C.CFUNCTYPE(C.c_int, C.c_char_p, C.POINTER(Arg), C.c_uint64,
                                            C.POINTER(Desc), C.POINTER(C.c_void_p), C.c_char_p, C.c_uint64)),
    ]


class TensorDesc:
    def __init__(self, value):
        self.value = value
        self.shape = (C.c_int64 * value.dim())(*value.shape)
        self.desc = Desc(version=1, struct_size=C.sizeof(Desc),
                         dtype=str(value.dtype).removeprefix('torch.').encode(),
                         shape=self.shape, ndim=value.dim())
        if value.layout == torch.strided:
            self.strides = (C.c_int64 * value.dim())(*value.stride())
            self.desc.strides = self.strides
            self.desc.data = value.untyped_storage().data_ptr()
            self.desc.capacity_bytes = value.untyped_storage().nbytes()
            self.desc.storage_offset = value.storage_offset()
        else:
            coo = value.layout == torch.sparse_coo
            self.desc.layout = 1 if coo else 2
            self.desc.coalesced = coo and value.is_coalesced()
            components = [value._indices(), value._values()] if coo else [
                value.crow_indices(), value.col_indices(), value.values()]
            self.owners = [TensorDesc(v) for v in components]
            self.components = (Desc * len(components))(*(o.desc for o in self.owners))
            self.desc.components = self.components
            self.desc.component_count = len(components)


def allocate(desc):
    shape = tuple(desc.shape[i] for i in range(desc.ndim))
    if desc.layout == 0:
        return torch.empty(shape, dtype=getattr(torch, desc.dtype.decode()))
    components = [allocate(desc.components[i]) for i in range(desc.component_count)]
    if desc.layout == 1:
        return torch.sparse_coo_tensor(*components, size=shape, is_coalesced=bool(desc.coalesced),
                                       check_invariants=False)
    return torch.sparse_csr_tensor(*components, size=shape, check_invariants=False)


def actual_view(desc, capacity):
    """Publish actual shapes without replacing caller-owned storage."""
    shape = tuple(desc.shape[i] for i in range(desc.ndim))
    if desc.layout == 0:
        stride, strides = 1, []
        for size in reversed(shape):
            strides.insert(0, stride)
            stride *= size
        return capacity.as_strided(shape, strides)
    coo = desc.layout == 1
    buffers = [capacity._indices(), capacity._values()] if coo else [
        capacity.crow_indices(), capacity.col_indices(), capacity.values()]
    buffers = [actual_view(desc.components[i], value) for i, value in enumerate(buffers)]
    if coo:
        return torch.sparse_coo_tensor(*buffers, size=shape, is_coalesced=bool(desc.coalesced),
                                       check_invariants=False)
    return torch.sparse_csr_tensor(*buffers, size=shape, check_invariants=False)


@pytest.fixture(scope='module')
def bridge():
    path = os.getenv('MS_SPARSE_PLUGIN_TEST_PATH', str(Path(__file__).resolve().parents[1] / 'build/libms_op_plugin.so'))
    library = C.CDLL(path)
    library.OpPluginGetSparseBridgeV1.restype = C.POINTER(Bridge)
    api = library.OpPluginGetSparseBridgeV1().contents
    assert api.version == 1 and api.struct_size == C.sizeof(Bridge)

    def call(name, *values, out=None, dynamic=False):
        owners = []
        args = (Arg * len(values))()
        for i, value in enumerate(values):
            if isinstance(value, torch.Tensor):
                owner = TensorDesc(value)
                owners.append(owner)
                args[i] = Arg(kind=1, tensor=C.pointer(owner.desc))
            elif isinstance(value, (bool, int)):
                args[i] = Arg(kind=2, integer=value)
            elif isinstance(value, float):
                args[i] = Arg(kind=3, real=value)
            elif isinstance(value, (tuple, list)):
                owner = (C.c_int64 * len(value))(*value)
                owners.append(owner)
                args[i] = Arg(kind=4, integers=owner, count=len(value))
            elif isinstance(value, str):
                args[i] = Arg(kind=5, text=value.encode())
            elif value is not None:
                raise TypeError(type(value))
        if out is not None:
            target = TensorDesc(out)
            error = C.create_string_buffer(4096)
            if dynamic:
                result = C.c_void_p()
                try:
                    status = api.execute_dynamic_out(name.encode(), args, len(args), C.byref(target.desc),
                                                       C.byref(result), error, len(error))
                    if status:
                        raise RuntimeError(error.value.decode())
                    desc = Desc(version=1, struct_size=C.sizeof(Desc))
                    assert api.describe(result, C.byref(desc), error, len(error)) == 0, error.value
                    return actual_view(desc, out)
                finally:
                    api.release(result)
            status = api.execute_out(name.encode(), args, len(args), C.byref(target.desc), error, len(error))
            if status:
                raise RuntimeError(error.value.decode())
            return out
        result = C.c_void_p()
        error = C.create_string_buffer(4096)
        status = api.execute(name.encode(), args, len(args), C.byref(result), error, len(error))
        try:
            if status:
                raise RuntimeError(error.value.decode())
            desc = Desc(version=1, struct_size=C.sizeof(Desc))
            assert api.describe(result, C.byref(desc), error, len(error)) == 0, error.value
            output = allocate(desc)
            target = TensorDesc(output)
            assert api.copy_result(result, C.byref(target.desc), error, len(error)) == 0, error.value
            return output
        finally:
            api.release(result)
    return call


def sample(hybrid=False):
    indices = torch.tensor([[1, 0, 1], [2, 1, 2]])
    values = torch.arange(1., 13.).reshape(3, 2, 2) if hybrid else torch.tensor([2., 3., 4.])
    return torch.sparse_coo_tensor(indices, values, (2, 3, 2, 2) if hybrid else (2, 3))


@pytest.mark.parametrize('hybrid', [False, True])
def test_coalesce_and_constructor_gradient(bridge, hybrid):
    x = sample(hybrid)
    y = bridge('SparseCoalesce', x)
    assert y.is_coalesced()
    torch.testing.assert_close(y, x.coalesce())
    grad = torch.arange(x.numel(), dtype=torch.float32).reshape(x.shape)
    actual = bridge('SparseGatherValues', grad, x)
    expected = grad[tuple(x._indices())]
    torch.testing.assert_close(actual, expected)
    logical_grad = bridge('SparseValuesGrad', y.values().clone(), y)
    torch.testing.assert_close(logical_grad, y)
    torch.testing.assert_close(bridge('SparseToDenseGrad', grad, x, True),
                               torch.ops.aten.to_dense_backward(grad, x, True))


@pytest.mark.parametrize('hybrid', [False, True])
def test_add_mask_mutation_and_resize(bridge, hybrid):
    x = sample(hybrid)
    dense = torch.ones(x.shape)
    ptr = dense.data_ptr()
    result = bridge('InplaceAddExt', dense, x, 2)
    assert dense.data_ptr() == ptr
    torch.testing.assert_close(dense, 1 + 2 * x.to_dense())
    torch.testing.assert_close(result, dense)
    torch.testing.assert_close(bridge('SparseMask', dense, x), dense.sparse_mask(x))
    torch.testing.assert_close(bridge('Add', x, x), x + x)
    empty = bridge('SparseResize', x, (4, 5) + tuple(x.shape[2:]), 2, x.dense_dim(), True)
    assert empty._nnz() == 0
    torch.testing.assert_close(x.to_dense(), sample(hybrid).to_dense())


def test_csr_conversion_and_components(bridge):
    dense = torch.tensor([[0., 2., 0.], [3., 0., 4.]])
    csr = bridge('SparseToCsr', dense)
    torch.testing.assert_close(csr, dense.to_sparse_csr())
    torch.testing.assert_close(bridge('SparseToDense', csr, True), dense)
    torch.testing.assert_close(bridge('Neg', csr), -csr)
    torch.testing.assert_close(bridge('Cast', csr, 'float64'), csr.double())


def test_empty_noncontiguous_and_error(bridge):
    dense = torch.arange(24.).reshape(4, 6)[1:, ::2]
    coo = bridge('SparseToCoo', dense, 2)
    torch.testing.assert_close(coo.to_dense(), dense)
    empty = torch.sparse_coo_tensor(torch.empty((2, 0), dtype=torch.int64), torch.empty(0), (0, 3))
    torch.testing.assert_close(bridge('Neg', empty), empty)
    with pytest.raises(RuntimeError, match='broadcasting'):
        bridge('Add', sample(), torch.ones((1, 3)))


@pytest.mark.parametrize('hybrid', [False, True])
def test_mask_backward_duplicate_coordinates(bridge, hybrid):
    mask = sample(hybrid)
    value = torch.ones(mask.shape, requires_grad=True)
    output = value.sparse_mask(mask)
    gradient, = torch.autograd.grad(output.to_dense().sum(), output, retain_graph=True)
    output.to_dense().sum().backward()
    actual = bridge('SparseMaskGrad', gradient, value.detach(), mask)
    torch.testing.assert_close(actual, value.grad)


def test_csr_and_mixed_gradient_addition(bridge):
    csr = sample().coalesce().to_sparse_csr()
    torch.testing.assert_close(bridge('Add', csr, csr), (csr.to_sparse() + csr.to_sparse()).to_sparse_csr())
    for sparse in [csr, sample()]:
        dense = torch.ones(sparse.shape)
        torch.testing.assert_close(bridge('Add', sparse, dense), dense + sparse)
        torch.testing.assert_close(bridge('Add', dense, sparse), dense + sparse)
        zero = bridge('ZerosLikeExt', sparse, 'float64')
        assert zero.dtype == torch.float64 and zero._nnz() == 0


def test_update_overlap_rejected_before_write(bridge):
    dense = torch.arange(6.).reshape(2, 3)
    sparse = torch.sparse_coo_tensor(torch.tensor([[0, 1], [1, 2]]), dense.reshape(-1)[:2], (2, 3),
                                     check_invariants=True)
    before = dense.clone()
    with pytest.raises(RuntimeError, match='overlapping'):
        bridge('InplaceAddExt', dense, sparse, 1)
    torch.testing.assert_close(dense, before)


@pytest.mark.parametrize('layout', ['coo', 'hybrid', 'csr'])
@pytest.mark.parametrize('name', ['Neg', 'Clone', 'Cast', 'Muls', 'ZerosLikeExt', 'Add', 'SparseToDense'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64, torch.int64])
def test_preallocated_outputs(bridge, layout, name, dtype):
    """Borrowed output buffers contain the result without rebinding storage."""
    x = sample(hybrid=layout == 'hybrid').to(dtype)
    if layout == 'csr':
        x = x.coalesce().to_sparse_csr()
    if name == 'Neg':
        args, expected = (x,), -x
    elif name == 'Clone':
        args, expected = (x,), x.clone()
    elif name == 'Cast':
        args, expected = (x, 'float64'), x.to(torch.float64)
    elif name == 'Muls':
        args, expected = (x, 0.5), x * 0.5
    elif name == 'ZerosLikeExt':
        args, expected = (x, 'float64'), torch.zeros_like(x, dtype=torch.float64)
    elif name == 'Add':
        dense = torch.ones(x.shape)
        args, expected = (dense, x), dense + x
    else:
        args, expected = (x, True), x.to_dense()
    output = allocate(TensorDesc(expected).desc)
    owner = TensorDesc(output)
    addresses = [d.desc.data for d in getattr(owner, 'owners', [owner])]
    assert bridge(name, *args, out=output) is output
    torch.testing.assert_close(output, expected)
    after = TensorDesc(output)
    assert addresses == [d.desc.data for d in getattr(after, 'owners', [after])]


def test_csr_preallocated_copy_preserves_component_alias(bridge):
    """CSR copy_ writes the existing component buffers."""
    x = sample().coalesce().to_sparse_csr()
    source = x * 3
    alias = x.values()
    bridge('SparseCopy', x, source, out=x)
    torch.testing.assert_close(alias, source.values())
    torch.testing.assert_close(x, source)


@pytest.mark.parametrize('name', ['SparseCoalesce', 'SparseToCoo', 'SparseToCsr', 'SparseMask', 'Add', 'Mul'])
def test_dynamic_caller_capacity_and_actual_shape(bridge, name):
    """Data-dependent results use caller buffers and report exact nnz."""
    x = sample()
    dense = x.to_dense()
    if name == 'SparseCoalesce':
        args, expected = (x,), x.coalesce()
    elif name == 'SparseToCoo':
        args, expected = (dense, 2), dense.to_sparse()
    elif name == 'SparseToCsr':
        args, expected = (dense,), dense.to_sparse_csr()
    elif name == 'SparseMask':
        args, expected = (dense, x), dense.sparse_mask(x)
    elif name == 'Add':
        args, expected = (x, x), x + x
    else:
        args, expected = (x, dense), x * dense
    capacity = 12
    values = torch.empty(capacity, dtype=expected.dtype)
    if expected.layout == torch.sparse_coo:
        output = torch.sparse_coo_tensor(torch.empty((2, capacity), dtype=torch.int64), values,
                                         expected.shape, check_invariants=False)
    else:
        output = torch.sparse_csr_tensor(torch.empty(3, dtype=torch.int64),
                                         torch.empty(capacity, dtype=torch.int64), values,
                                         expected.shape, check_invariants=False)
    pointers = [v.desc.data for v in TensorDesc(output).owners]
    actual = bridge(name, *args, out=output, dynamic=True)
    torch.testing.assert_close(actual, expected)
    assert pointers == [v.desc.data for v in TensorDesc(actual).owners]


def test_dynamic_capacity_overflow_is_rejected(bridge):
    """The plugin must never resize or replace a caller's insufficient allocation."""
    x = sample().to_dense()
    output = torch.sparse_coo_tensor(torch.empty((2, 0), dtype=torch.int64), torch.empty(0), x.shape)
    with pytest.raises(RuntimeError, match='capacity'):
        bridge('SparseToCoo', x, 2, out=output, dynamic=True)


def test_preallocated_generic_fallback(bridge):
    """A known output can use ATen temporary/copy without an out-specific kernel."""
    x = sample()
    expected = x.coalesce()
    output = allocate(TensorDesc(expected).desc)
    assert bridge('SparseCoalesce', x, out=output) is output
    torch.testing.assert_close(output, expected)


def test_preallocated_fallback_rejects_missing_components():
    """Malformed caller descriptors must return an error instead of dereferencing null."""
    path = os.getenv('MS_SPARSE_PLUGIN_TEST_PATH', str(Path(__file__).resolve().parents[1] / 'build/libms_op_plugin.so'))
    library = C.CDLL(path)
    library.OpPluginGetSparseBridgeV1.restype = C.POINTER(Bridge)
    api = library.OpPluginGetSparseBridgeV1().contents
    source = TensorDesc(sample())
    target = TensorDesc(sample().coalesce())
    target.desc.components = C.POINTER(Desc)()
    args = (Arg * 1)(Arg(kind=1, tensor=C.pointer(source.desc)))
    error = C.create_string_buffer(4096)
    status = api.execute_out(b'SparseCoalesce', args, 1, C.byref(target.desc), error, len(error))
    assert status != 0 and b'Missing result components' in error.value
