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
""" test tensor meta device """

import pytest
import numpy as np

import mindspore as ms
from mindspore import mint, nn, ops, Tensor, Parameter
from mindspore.common.initializer import initializer, One
from mindspore._c_expression import DeviceManagerConf
from tests.mark_utils import arg_mark


class MyNet(nn.Cell):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 2)

    def construct(self, x):
        return self.fc(x)


def test_tensor_init_on_meta_device(mode):
    """
    Feature: Meta device
    Description: Init tensor with meta device
    Expectation: success
    """
    ms.context.set_context(mode=mode)

    # Tensor()
    t = Tensor([[1,2,3], [4,5,6]], dtype=ms.int32, device='meta')
    assert t.device == 'meta'
    assert t.shape == (2,3)
    assert t.dtype == ms.int32
    assert t.data_ptr() == 0

    t = Tensor(shape=(2,3), dtype=ms.int32, init=One(), device='meta')
    assert t.device == 'meta'
    assert t.shape == (2,3)
    assert t.dtype == ms.int32
    assert t.data_ptr() == 0

    nd = np.array([[1,2,3],[4,5,6]])
    t = Tensor(nd, dtype=ms.float64, device='meta')
    assert t.device == 'meta'
    assert t.shape == (2,3)
    assert t.dtype == ms.float64
    assert t.data_ptr() == 0

    # ms.tensor()
    t = ms.tensor([[1,2,3], [4,5,6]], dtype=ms.int32, device='meta')
    assert t.device == 'meta'
    assert t.shape == (2,3)
    assert t.dtype == ms.int32
    assert t.data_ptr() == 0


def test_empty_on_meta_device(mode):
    """
    Feature: Meta device
    Description: Create tensor by mint.empty with meta device
    Expectation: success
    """
    ms.context.set_context(mode=mode)

    t = mint.empty((2,3), dtype=ms.int32, device='meta')
    assert t.device == 'meta'
    assert t.shape == (2,3)
    assert t.dtype == ms.int32
    assert t.data_ptr() == 0


def test_empty_like_on_meta_device(mode):
    """
    Feature: Meta device
    Description: Create tensor by mint.empty_like with meta device
    Expectation: success
    """
    ms.context.set_context(mode=mode)

    x = Tensor([[1,2,3], [4,5,6]], dtype=ms.int32)
    t = mint.empty_like(x, device='meta')
    assert t.device == 'meta'
    assert t.shape == (2,3)
    assert t.dtype == ms.int32
    assert t.data_ptr() == 0


def test_with_device_context_on_meta_device(mode):
    """
    Feature: Meta device
    Description: Test meta device by device context
    Expectation: success
    """
    ms.context.set_context(mode=mode)

    orig_device_target = DeviceManagerConf.get_instance().get_device_target()

    with ms.DeviceCtx('meta'):
        assert DeviceManagerConf.get_instance().get_device_target() == "meta"

        t = Tensor([[1,2,3], [4,5,6]], dtype=ms.int32)
        assert t.device == 'meta'
        assert t.shape == (2,3)
        assert t.dtype == ms.int32
        assert t.data_ptr() == 0

        t = mint.empty((2,3), dtype=ms.int32)
        assert t.device == 'meta'
        assert t.shape == (2,3)
        assert t.dtype == ms.int32
        assert t.data_ptr() == 0

        x = Tensor([[1,2,3], [4,5,6]], dtype=ms.int32)
        t = mint.empty_like(x)
        assert t.device == 'meta'
        assert t.shape == (2,3)
        assert t.dtype == ms.int32
        assert t.data_ptr() == 0

        p = Parameter(initializer(One(), (2,3), ms.int32))
        assert p.device == 'meta'
        assert p.shape == (2,3)
        assert p.dtype == ms.int32
        assert p.data_ptr() == 0

        x = mint.empty((2,3), dtype=ms.int32)
        p = Parameter(x)
        assert p.device == 'meta'
        assert p.shape == (2,3)
        assert p.dtype == ms.int32
        assert p.data_ptr() == 0

        p = Parameter(10)
        assert p.device == 'meta'
        assert p.shape == ()
        assert p.dtype == ms.int32
        assert p.data_ptr() == 0

        net = MyNet()
        for p in net.get_parameters():
            assert p.device == 'meta'
            assert p.data_ptr() == 0

        # test forward
        net = MyNet()
        x = mint.rand((3,2), dtype=ms.float32)
        output = net(x)
        assert output.device == 'meta'
        assert output.shape == (3,2)
        assert output.dtype == ms.float32
        assert output.data_ptr() == 0

    assert DeviceManagerConf.get_instance().get_device_target() == orig_device_target


def test_is_meta(mode):
    """
    Feature: Tensor.is_meta
    Description: Test tensor.is_meta
    Expectation: success
    """
    ms.context.set_context(mode=mode)

    x = Tensor([[1,2,3], [4,5,6]], dtype=ms.int32)
    assert not x.is_meta

    x = Tensor([[1,2,3], [4,5,6]], dtype=ms.int32, device='meta')
    assert x.is_meta


def test_meta_tensor_compute(mode):
    """
    Feature: Meta device
    Description: Test compute operator on meta device
    Expectation: success
    """
    ms.context.set_context(mode=mode)

    with ms.DeviceCtx('meta'):
        t = Tensor([[1,1], [1,1], [1,1]], dtype=ms.float32)
        x = mint.rand((2,3), dtype=ms.float32)
        y = mint.rand_like(t, dtype=ms.float32)
        z = mint.matmul(x,y)
        assert z.device == 'meta'
        assert z.shape == (2,2)
        assert z.dtype == ms.float32
        assert z.data_ptr() == 0

        z = x.matmul(y)
        assert z.device == 'meta'
        assert z.shape == (2,2)
        assert z.dtype == ms.float32
        assert z.data_ptr() == 0

        x = mint.rand((2,3), dtype=ms.float32)
        y = mint.rand((2,3), dtype=ms.float32)
        z = x + y
        assert z.device == 'meta'
        assert z.shape == (2,3)
        assert z.dtype == ms.float32
        assert z.data_ptr() == 0


def test_meta_tensor_transpose(mode):
    """
    Feature: Meta device
    Description: Test view operator on meta device
    Expectation: success
    """
    ms.context.set_context(mode=mode)

    with ms.DeviceCtx('meta'):
        x = mint.rand((2,3), dtype=ms.float32)
        y = mint.transpose(x, 0, 1)
        assert y.device == 'meta'
        assert y.shape == (3,2)
        assert y.dtype == ms.float32
        assert y.data_ptr() == 0

        y = x.t()
        assert y.device == 'meta'
        assert y.shape == (3,2)
        assert y.dtype == ms.float32
        assert y.data_ptr() == 0


def test_meta_tensor_reshape(mode):
    """
    Feature: Meta device
    Description: Test view operator on meta device
    Expectation: success
    """
    ms.context.set_context(mode=mode)

    with ms.DeviceCtx('meta'):
        x = mint.rand((2,3), dtype=ms.float32)

        y = x.reshape(1,6)
        assert y.device == 'meta'
        assert y.shape == (1,6)
        assert y.dtype == ms.float32
        assert y.data_ptr() == 0


def test_meta_tensor_view(mode):
    """
    Feature: Meta device
    Description: Test view operator on meta device
    Expectation: success
    """
    ms.context.set_context(mode=mode)

    with ms.DeviceCtx('meta'):
        x = mint.rand((2,3), dtype=ms.float32)

        y = x.view(6,1)
        assert y.device == 'meta'
        assert y.shape == (6,1)
        assert y.dtype == ms.float32
        assert y.data_ptr() == 0

        y = x.view(ms.float16)
        assert y.device == 'meta'
        assert y.shape == (2,6)  # ms.float32 view to ms.float16, bytes amount is same
        assert y.dtype == ms.float16
        assert y.data_ptr() == 0

        y = x.view(ms.int32)
        assert y.device == 'meta'
        assert y.shape == (2,3)  # ms.float32 view to ms.int32, bytes amount is same
        assert y.dtype == ms.int32
        assert y.data_ptr() == 0


def test_meta_tensor_to(mode):
    """
    Feature: Meta device
    Description: Test tensor.to() operator on meta device
    Expectation: success
    """
    ms.context.set_context(mode=mode)

    original_tensor = Tensor([[1,2,3],[4,5,6]], dtype=ms.float32)

    with ms.DeviceCtx('meta'):
        x = mint.rand((2,3), dtype=ms.float32)
        y = x.to(ms.int32)
        assert y.device == 'meta'
        assert y.shape == (2,3)
        assert y.dtype == ms.int32
        assert y.data_ptr() == 0

        y = x.to('meta')
        assert y.device == 'meta'
        assert y.shape == (2,3)
        assert y.dtype == ms.float32
        assert y.data_ptr() == 0

        with pytest.raises(RuntimeError):
            y = x.to('cpu')
            assert y.device == 'meta'

        y = original_tensor.to('meta')
        assert y.device == 'meta'
        assert y.shape == (2,3)
        assert y.dtype == ms.float32
        assert y.data_ptr() == 0


def test_meta_tensor_value_dependency_op(mode):
    """
    Feature: Meta device
    Description: Test value dependency operator on meta device
    Expectation: throw exception
    """
    ms.context.set_context(mode=mode)

    mask = Tensor([1,0,1,0])
    with ms.DeviceCtx('meta'):
        x = mint.rand((3,4), dtype=ms.float32)

        with pytest.raises(RuntimeError):
            y = mint.nonzero(x)
            assert y.device == 'meta'

        with pytest.raises(RuntimeError):
            y = mint.unique(x)
            assert y.device == 'meta'

        with pytest.raises(RuntimeError):
            y = mint.masked_select(x, mask)
            assert y.device == 'meta'

        with pytest.raises(RuntimeError):
            y = mint.bincount(x)
            assert y.device == 'meta'


def test_meta_tensor_onehot(mode):
    """
    Feature: Meta device
    Description: Test value dependency operator on meta device
    Expectation: throw exception
    """
    ms.context.set_context(mode=mode)

    with ms.DeviceCtx('meta'):
        x = Tensor([1,2,3], dtype=ms.int32)

        y = mint.nn.functional.one_hot(x, 6)
        assert y.device == 'meta'
        assert y.shape == (3, 6)
        assert y.dtype == ms.int32
        assert y.data_ptr() == 0

        with pytest.raises(RuntimeError):
            y = mint.nn.functional.one_hot(x) # num_classes default -1, infer shape is dynamic
            assert y.device == 'meta'


def test_meta_tensor_random_ops(mode):
    """
    Feature: Meta device
    Description: Test random tensor creation operators on meta device
    Expectation: success
    """
    ms.context.set_context(mode=mode)

    with ms.DeviceCtx('meta'):
        x = mint.randn((2, 3), dtype=ms.float32)
        assert x.device == 'meta'
        assert x.shape == (2, 3)
        assert x.dtype == ms.float32
        assert x.data_ptr() == 0

        t = Tensor([[1.0, 2.0], [3.0, 4.0]], dtype=ms.float32)
        y = mint.randn_like(t)
        assert y.device == 'meta'
        assert y.shape == (2, 2)
        assert y.dtype == ms.float32
        assert y.data_ptr() == 0

        z = mint.randint(0, 10, (3, 4), dtype=ms.int32)
        assert z.device == 'meta'
        assert z.shape == (3, 4)
        assert z.dtype == ms.int32
        assert z.data_ptr() == 0

        w = mint.randint_like(t, 0, 10, dtype=ms.int32)
        assert w.device == 'meta'
        assert w.shape == (2, 2)
        assert w.dtype == ms.int32
        assert w.data_ptr() == 0


def test_meta_tensor_nn_conv2d(mode):
    """
    Feature: Meta device
    Description: Test nn.Conv2d on meta device via RunOpStub path
    Expectation: success
    """
    ms.context.set_context(mode=mode)

    with ms.DeviceCtx('meta'):
        conv = nn.Conv2d(3, 16, kernel_size=3, pad_mode='pad', padding=1)
        x = Tensor(np.zeros((1, 3, 8, 8), dtype=np.float32))
        out = conv(x)
        assert out.device == 'meta'
        assert out.shape == (1, 16, 8, 8)
        assert out.dtype == ms.float32
        assert out.data_ptr() == 0


def test_meta_tensor_parameter(mode):
    """
    Feature: Meta device
    Description: Test Parameter creation from a meta tensor (issue #42223)
    Expectation: success, parameter is meta
    """
    import mindspore.ops.operations as P

    ms.context.set_context(mode=mode)

    weight = mint.empty((32, 32), device='meta')
    assert weight.is_meta

    param = Parameter(weight, name="weight")
    assert param.is_meta
    assert param.shape == (32, 32)
    assert param.dtype == ms.float32
    assert param.data_ptr() == 0

    # Test the full scenario from issue #42223
    class MatMulNet(nn.Cell):
        def __init__(self, matmul_shape):
            super().__init__()
            self.matmul1 = P.MatMul()
            self.matmul2 = P.MatMul()
            self.weight_1 = mint.empty(matmul_shape, device="meta")
            self.weight_2 = mint.empty(matmul_shape, device="meta")
            self.matmul1_weight = Parameter(self.weight_1, name="weight1")
            self.matmul2_weight = Parameter(self.weight_2, name="weight2")

        def construct(self, inputs):
            x = self.matmul1(inputs, self.matmul1_weight)
            x = self.matmul2(x, self.matmul2_weight)
            return x

    net = MatMulNet((32, 32))
    assert net.weight_1.is_meta
    assert net.weight_2.is_meta
    assert net.matmul1_weight.is_meta
    assert net.matmul2_weight.is_meta


def test_meta_tensor_mixed_device_input(mode):
    """
    Feature: Meta device
    Description: Real device tensor and meta tensor can coexist as op inputs on meta device
    Expectation: success, output is meta tensor
    """
    ms.context.set_context(mode=mode)

    real_tensor = Tensor([[1, 2], [3, 4]], dtype=ms.float32)
    assert not real_tensor.is_meta

    with ms.DeviceCtx('meta'):
        meta_tensor = mint.rand((2, 2), dtype=ms.float32)
        assert meta_tensor.is_meta

        result = real_tensor + meta_tensor
        assert result.device == 'meta'
        assert result.shape == (2, 2)
        assert result.dtype == ms.float32
        assert result.data_ptr() == 0

        result2 = mint.matmul(real_tensor, meta_tensor)
        assert result2.device == 'meta'
        assert result2.shape == (2, 2)
        assert result2.dtype == ms.float32
        assert result2.data_ptr() == 0


def test_meta_tensor_data_access_raises(mode):
    """
    Feature: Meta device
    Description: Accessing data of a meta tensor (copy to host) should raise RuntimeError
    Expectation: RuntimeError is raised
    """
    ms.context.set_context(mode=mode)

    meta_tensor = Tensor([[1, 2], [3, 4]], dtype=ms.float32, device='meta')
    assert meta_tensor.is_meta

    with pytest.raises(RuntimeError):
        meta_tensor.asnumpy()

    meta_empty = mint.empty((3, 4), dtype=ms.float32, device='meta')
    assert meta_empty.is_meta

    with pytest.raises(RuntimeError):
        meta_empty.asnumpy()


def test_meta_device_graph_mode_raises(mode):
    """
    Feature: Meta device
    Description: Graph mode compilation under meta device context should raise RuntimeError
    Expectation: RuntimeError is raised
    """
    ms.context.set_context(mode=ms.GRAPH_MODE)

    net = MyNet()
    x = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=ms.float32)

    with ms.DeviceCtx('meta'):
        with pytest.raises(RuntimeError):
            net(x)

    ms.context.set_context(mode=mode)


def test_meta_parameter_init_data(mode):
    """
    Feature: Meta device
    Description: Parameter.init_data() on a meta parameter should return self without initializing data
    Expectation: success, parameter remains meta
    """
    ms.context.set_context(mode=mode)

    with ms.DeviceCtx('meta'):
        p = Parameter(initializer(One(), (4, 4), ms.float32), name="meta_param")
        assert p.is_meta
        assert p.has_init

        result = p.init_data()
        assert result is p
        assert result.is_meta
        assert result.shape == (4, 4)
        assert result.dtype == ms.float32
        assert result.data_ptr() == 0


def test_meta_tensor_contiguous(mode):
    """
    Feature: Meta device
    Description: Operations requiring contiguous tensors on meta device should not crash
    Expectation: success, output is meta tensor
    """
    ms.context.set_context(mode=mode)

    with ms.DeviceCtx('meta'):
        x = mint.rand((3, 4, 5), dtype=ms.float32)
        y = mint.transpose(x, 0, 2)
        assert y.device == 'meta'
        assert y.shape == (5, 4, 3)

        z = y.reshape(60)
        assert z.device == 'meta'
        assert z.shape == (60,)
        assert z.data_ptr() == 0

        w = mint.rand((2, 3), dtype=ms.float32)
        wt = w.t()
        assert wt.device == 'meta'
        assert wt.shape == (3, 2)

        v = wt.reshape(6)
        assert v.device == 'meta'
        assert v.shape == (6,)
        assert v.data_ptr() == 0


def test_meta_strided_slice_grad(mode):
    """
    Feature: Meta device
    Description: Run grad for a sliced tensor on meta device.
    Expectation: success, StridedSliceGrad output is a meta tensor.
    """
    ms.context.set_context(mode=mode)

    def fn(x):
        return mint.sum(x[1:3])

    with ms.DeviceCtx('meta'):
        x = Tensor(shape=(4,), dtype=ms.float32)
        grad = ms.grad(fn)(x)
        assert grad.device == 'meta'
        assert grad.shape == (4,)
        assert grad.dtype == ms.float32
        assert grad.data_ptr() == 0


def test_meta_tensor_repr(mode):
    """
    Feature: Meta device
    Description: Get repr of a tensor initialized with input data on meta device.
    Expectation: success, meta tensor repr does not trigger meta to CPU data copy.
    """
    ms.context.set_context(mode=mode)

    x = Tensor([1], dtype=ms.int32, device='meta')
    assert repr(x) == "Tensor(shape=[1], dtype=Int32, value= <meta>)"


@arg_mark(plat_marks=['cpu_linux', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_creation_ops_in_graph_mode(mode):
    """
    Feature: Creation ops in graph mode
    Description: The Python entry points of creation ops are parsed by the graph parser, so they
                 must not contain statements the parser does not support (e.g. a local import).
    Expectation: The graph compiles and runs.
    """
    ms.context.set_context(mode=ms.GRAPH_MODE, jit_config={"jit_level": "O0"})

    class Net(nn.Cell):
        def construct(self, x):
            eye = ops.eye(x.shape[0], None)
            zeros = mint.zeros((2, 2), dtype=ms.float32)
            ones = mint.ones((2, 2), dtype=ms.float32)
            full = mint.full((2, 2), 1.0, dtype=ms.float32)
            return (eye + zeros + ones + full, mint.zeros_like(x), mint.ones_like(x),
                    mint.full_like(x, 2.0))

    x = Tensor(np.ones((2,), dtype=np.float32))
    result = Net()(x)
    assert result[0].shape == (2, 2)
    for tensor in result[1:]:
        assert tensor.shape == (2,)

    ms.context.set_context(mode=mode)


@arg_mark(plat_marks=['cpu_linux', 'platform_ascend'],
          level_mark='level0',
          card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_meta_tensor_creation_ops(mode):
    """
    Feature: Meta device
    Description: Creation ops honor the explicit meta device through the Python entry points.
    Expectation: All outputs are meta tensors without device memory.
    """
    ms.context.set_context(mode=mode)
    x = Tensor([[1, 2], [3, 4]], dtype=ms.float32)

    creation_cases = {
        'zeros': lambda: mint.zeros((2, 3), dtype=ms.float32, device='meta'),
        'ones': lambda: mint.ones((2, 3), dtype=ms.float32, device='meta'),
        'full': lambda: mint.full((2, 3), 3.0, dtype=ms.float32, device='meta'),
        'arange': lambda: mint.arange(2, device='meta'),
        'linspace': lambda: mint.linspace(0, 1, 5, dtype=ms.float32, device='meta'),
        'eye': lambda: mint.eye(3, dtype=ms.float32, device='meta'),
        'randperm': lambda: mint.randperm(5, device='meta'),
        'zeros_like': lambda: mint.zeros_like(x, device='meta'),
        'ones_like': lambda: mint.ones_like(x, device='meta'),
        'full_like': lambda: mint.full_like(x, 2.0, device='meta'),
    }
    for name, func in creation_cases.items():
        out = func()
        assert out.device == 'meta', f"{name} should be created on meta, but got {out.device}"
        assert out.data_ptr() == 0, f"{name} should not allocate device memory"

    # *_like without an explicit device inherits the device of the meta input.
    meta_x = Tensor([[1, 2], [3, 4]], dtype=ms.float32, device='meta')
    for name, func in {'zeros_like': mint.zeros_like, 'ones_like': mint.ones_like}.items():
        out = func(meta_x)
        assert out.device == 'meta', f"{name} should inherit the meta input device"
        assert out.data_ptr() == 0
    out = mint.full_like(meta_x, 2.0)
    assert out.device == 'meta'
    assert out.data_ptr() == 0

    # Integer arithmetic must be kept exact: converting both endpoints to float first would
    # collapse (2**53, 2**53 + 1) to an empty range.
    for start, end in ((2 ** 53, 2 ** 53 + 1), (-(2 ** 53) - 1, -(2 ** 53)), (253, 254)):
        out = mint.arange(start, end, device='meta')
        assert out.shape == (1,), f"arange({start}, {end}) got shape {out.shape}"
        assert out.dtype == ms.int64
        assert out.data_ptr() == 0


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_meta_creation_matches_real_output(mode):
    """
    Feature: Meta device
    Description: Meta creation must report the same shape and dtype as the real creation op.
                 This guards the Python-side shape/dtype inference from drifting away from the
                 operator infer implementation.
    Expectation: shape and dtype are identical between meta and real tensors.
    """
    ms.context.set_context(mode=mode)
    x = Tensor([[1, 2], [3, 4]], dtype=ms.float32)

    cases = [
        ('zeros', lambda device: mint.zeros((2, 3), dtype=ms.int32, device=device)),
        ('ones', lambda device: mint.ones((2, 3), dtype=ms.float32, device=device)),
        ('full_int', lambda device: mint.full((2, 3), 3, device=device)),
        ('full_float', lambda device: mint.full((2, 3), 3.0, device=device)),
        ('arange_int', lambda device: mint.arange(2, device=device)),
        ('arange_float', lambda device: mint.arange(0, 3, 1.2, device=device)),
        ('arange_negative', lambda device: mint.arange(7, 1, -2, device=device)),
        ('arange_dtype', lambda device: mint.arange(0, 5, 2, dtype=ms.float32, device=device)),
        # The pybind scalar conversion promotes floats to float32, so these two endpoints
        # collapse to the same value and the range is empty.
        ('arange_float32_collapse',
         lambda device: mint.arange(16777216.0, 16777217.0, device=device)),
        ('linspace', lambda device: mint.linspace(0, 1, 5, device=device)),
        ('eye', lambda device: mint.eye(3, device=device)),
        ('randperm', lambda device: mint.randperm(5, device=device)),
        ('zeros_like', lambda device: mint.zeros_like(x, device=device)),
        ('ones_like', lambda device: mint.ones_like(x, device=device)),
        ('full_like', lambda device: mint.full_like(x, 2.0, device=device)),
    ]
    for name, func in cases:
        real = func(None)
        meta = func('meta')
        assert meta.device == 'meta'
        assert meta.data_ptr() == 0
        assert meta.shape == real.shape, f"{name}: shape {meta.shape} != {real.shape}"
        assert meta.dtype == real.dtype, f"{name}: dtype {meta.dtype} != {real.dtype}"


@arg_mark(plat_marks=['cpu_linux', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_creation_device_boundary(mode):
    """
    Feature: Meta device
    Description: Validate the device argument at the Python/C++ boundary of creation ops.
    Expectation: Supported devices work and unsupported devices raise a clear error.
    """
    ms.context.set_context(mode=mode)
    current = ms.get_context('device_target')

    # device=None keeps the previous behavior on every backend.
    assert mint.zeros((2,)).device != 'meta'
    assert mint.ones((2,)).device != 'meta'

    # The meta device is implemented at the Python entry through the native `empty` operator,
    # so it is available on every backend.
    for out in (mint.zeros((2,), device='meta'), mint.ones((2,), device='meta'),
                mint.full((2,), 1.0, device='meta')):
        assert out.device == 'meta'
        assert out.data_ptr() == 0

    if current == 'Ascend':
        # Python entry points reject a cross-device request before it reaches C++.
        with pytest.raises(RuntimeError):
            mint.zeros((2,), device='cpu')
        with pytest.raises(RuntimeError):
            mint.full((2,), 1.0, device='cpu')

    # Unknown device strings are rejected at the Python boundary.
    with pytest.raises(ValueError):
        mint.zeros((2,), device='GPU')

    # The native primitive interface keeps its original inputs, so the C++ graph builders
    # that construct Zeros/Ones directly do not need a trailing device input.
    assert ops.auto_generate.Zeros()((2,), None).shape == (2,)
    assert ops.auto_generate.Ones()((2,), None).shape == (2,)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_msadapter_creation_device_passthrough(mode):
    """
    Feature: Meta device
    Description: MSAdapter creation APIs forward the device argument to the native implementation.
    Expectation: The explicit meta device is not lost by the adapter layer.
    """
    ms.context.set_context(mode=mode)
    if ms.get_context('device_target') != 'Ascend':
        pytest.skip("MSAdapter device passthrough is verified on Ascend.")

    try:
        import mindspore.msadapter  # pylint: disable=unused-import
        import torch  # pylint: disable=import-error
    except (ImportError, RuntimeError) as exc:
        pytest.skip(f"MSAdapter frontend is unavailable: {exc}")

    npu = torch.empty(2)
    meta_tensors = [
        torch.zeros(2, device='meta'),
        torch.ones(2, device='meta'),
        torch.full((2,), 3.0, device='meta'),
        torch.arange(2, device='meta'),
        torch.linspace(0, 1, 5, device='meta'),
        torch.eye(3, device='meta'),
        torch.randperm(2, device='meta'),
        torch.zeros_like(npu, device='meta'),
        torch.ones_like(npu, device='meta'),
        torch.full_like(npu, 3.0, device='meta'),
        torch.tensor([1.0], device='meta'),
    ]
    for tensor in meta_tensors:
        assert tensor.device.type == 'meta', f"expected meta, but got {tensor.device}"
        assert tensor.data_ptr() == 0


@arg_mark(plat_marks=['cpu_linux', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_msadapter_tensor_as_tensor_device(mode):
    """
    Feature: Meta device
    Description: tensor/as_tensor must check the real device of a Tensor input instead of
                 assuming the current device is the requested one.
    Expectation: meta->real raises, real->meta converts, meta->meta stays meta.
    """
    ms.context.set_context(mode=mode)
    try:
        import mindspore.msadapter as msadapter
        from mindspore.msadapter.ops.tensor import as_tensor
    except (ImportError, RuntimeError) as exc:
        pytest.skip(f"MSAdapter frontend is unavailable: {exc}")

    meta = Tensor([[1, 2]], dtype=ms.float32, device='meta')
    real = Tensor([[1, 2]], dtype=ms.float32)

    for func in (msadapter.tensor, as_tensor):
        same = func(meta, device='meta')
        assert same.is_meta
        assert same.data_ptr() == 0

        # A meta tensor cannot be silently kept meta when a real device is requested.
        with pytest.raises(RuntimeError):
            func(meta, device='cpu')

        converted = func(real, device='meta')
        assert converted.is_meta
        assert converted.data_ptr() == 0


@arg_mark(plat_marks=['cpu_linux', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_msadapter_meta_on_fallback_path(mode, monkeypatch):
    """
    Feature: Meta device
    Description: An explicit meta request must bypass the real-device fallback used on CPU
                 without OP_PLUGIN, where the legacy ops do not accept a device argument.
    Expectation: All adapter creation APIs still return meta tensors.
    """
    ms.context.set_context(mode=mode)
    try:
        import mindspore.msadapter  # pylint: disable=unused-import
        from mindspore.msadapter.ops import creation, random as adapter_random, spectral
    except (ImportError, RuntimeError) as exc:
        pytest.skip(f"MSAdapter frontend is unavailable: {exc}")

    # Simulate the CPU/no-OP_PLUGIN build where the mint/pyboost path is not selected.
    monkeypatch.setattr(creation, '_use_mint_creation', lambda: False)
    monkeypatch.setattr(creation, 'use_mint_pynative', lambda: False)
    monkeypatch.setattr(creation, 'use_pyboost', lambda: False)
    monkeypatch.setattr(adapter_random, 'use_pyboost', lambda: False)

    real = Tensor([[1, 2], [3, 4]], dtype=ms.float32)
    meta_tensors = [
        creation.zeros((2, 3), device='meta'),
        creation.ones((2, 3), device='meta'),
        creation.full((2, 3), 3.0, device='meta'),
        creation.arange(5, device='meta'),
        creation.range(0, 3, device='meta'),
        creation.linspace(0, 1, 5, device='meta'),
        creation.logspace(0, 1, 5, device='meta'),
        creation.eye(3, device='meta'),
        creation.empty((2, 3), device='meta'),
        creation.zeros_like(real, device='meta'),
        creation.ones_like(real, device='meta'),
        creation.full_like(real, 2.0, device='meta'),
        creation.empty_like(real, device='meta'),
        adapter_random.rand(2, device='meta'),
        adapter_random.randn(2, device='meta'),
        adapter_random.randint(0, 5, (2,), device='meta'),
        adapter_random.rand_like(real, device='meta'),
        adapter_random.randn_like(real, device='meta'),
        adapter_random.randint_like(real, 0, 5, device='meta'),
        adapter_random.randperm(5, device='meta'),
        adapter_random.normal(0.0, 1.0, (2, 3), device='meta'),
        spectral.hann_window(5, device='meta'),
    ]
    for tensor in meta_tensors:
        assert tensor.is_meta, f"expected meta, got device {tensor.device}"
        assert tensor.data_ptr() == 0

    # Tensor.new_* creation methods route through the same creation APIs.
    base = Tensor([[1.0]])
    for tensor in (base.new_zeros((2,), device='meta'), base.new_ones((2,), device='meta'),
                   base.new_full((2,), 1.0, device='meta'), base.new_empty((2,), device='meta')):
        assert tensor.is_meta
        assert tensor.data_ptr() == 0

    # *_like without an explicit device inherits meta from the input on the fallback path too.
    meta_input = Tensor([[1.0, 2.0]], dtype=ms.float32, device='meta')
    inherited = [
        creation.zeros_like(meta_input),
        creation.ones_like(meta_input),
        creation.full_like(meta_input, 2.0),
        creation.empty_like(meta_input),
        adapter_random.rand_like(meta_input),
        adapter_random.randn_like(meta_input),
        adapter_random.randint_like(meta_input, 0, 5),
    ]
    for tensor in inherited:
        assert tensor.is_meta
        assert tensor.data_ptr() == 0


@arg_mark(plat_marks=['cpu_linux', 'platform_ascend'],
          level_mark='level0',
          card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE])
def test_all(mode):
    """
    Feature: Meta device
    Description: Test all meta device scenarios
    Expectation: success
    """
    test_tensor_init_on_meta_device(mode)
    test_empty_on_meta_device(mode)
    test_empty_like_on_meta_device(mode)
    test_with_device_context_on_meta_device(mode)
    test_is_meta(mode)
    test_meta_tensor_compute(mode)
    test_meta_tensor_transpose(mode)
    test_meta_tensor_reshape(mode)
    test_meta_tensor_view(mode)
    test_meta_tensor_to(mode)
    test_meta_tensor_value_dependency_op(mode)
    test_meta_tensor_onehot(mode)
    test_meta_tensor_random_ops(mode)
    test_meta_tensor_nn_conv2d(mode)
    test_meta_tensor_parameter(mode)
    test_meta_tensor_mixed_device_input(mode)
    test_meta_tensor_data_access_raises(mode)
    test_meta_device_graph_mode_raises(mode)
    test_meta_parameter_init_data(mode)
    test_meta_tensor_contiguous(mode)
    test_meta_strided_slice_grad(mode)
    test_meta_tensor_repr(mode)
    test_creation_device_boundary(mode)
