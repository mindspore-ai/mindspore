"""new Parameter"""
import uuid
import copy
from mindspore import Tensor
from mindspore._c_expression import ParamInfo # pylint: disable=no-name-in-module
from mindspore.common._stub_tensor import StubTensor
from mindspore.common.tensor import _TensorMeta
# Keep MindSpore initialization before its Adapter alias to avoid import cycles.
from msadapter._C import _disabled_torch_function_impl  # pylint: disable=wrong-import-order
import msadapter  # pylint: disable=wrong-import-order

class _ParameterMeta(_TensorMeta):
    """Recognize custom parameters and avoid reinitializing wrapped Parameter subclasses."""

    def __call__(cls, *args, **kwargs):
        data = args[0] if args else kwargs.get("data")
        data_type = type(data)
        if cls is Parameter and data_type is not Parameter and issubclass(data_type, Parameter):
            # __new__ already detaches and initializes the returned Parameter subclass.
            # type.__call__ would invoke its __init__ again with the wrapper's arguments.
            return cls.__new__(cls, *args, **kwargs)
        return super().__call__(*args, **kwargs)

    def __instancecheck__(cls, instance):
        if cls is Parameter:
            if isinstance(instance, Tensor) and getattr(instance, "_is_param", False):
                return True
        return super().__instancecheck__(instance)

class Parameter(Tensor, metaclass=_ParameterMeta):
    """A model parameter, preserving custom Tensor subclasses and their metadata."""

    def __new__(cls, data=None, requires_grad=True, **kwargs):
        if not isinstance(requires_grad, bool):
            raise TypeError("requires_grad must be a bool")
        if isinstance(data, Tensor) and not isinstance(data, StubTensor) and type(data) not in (Tensor, Parameter):
            detached = data.detach()
            if type(detached) is not type(data) or detached is data:
                raise RuntimeError(
                    "Parameter requires detach() to return a new Tensor of the same subclass; "
                    "implement a type-preserving detach() on the custom Tensor subclass.")
            detached.param_info = ParamInfo()
            detached.param_info.name = str(uuid.uuid4())
            detached.param_info.parameter_shape = detached._shape
            detached.param_info.requires_grad = requires_grad
            detached.requires_grad_(requires_grad)
            detached.meta = False
            detached._is_param = True
            return detached
        # Tensor.__new__ is supplied by the native extension; cls is explicitly passed.
        return super().__new__(cls)  # pylint: disable=no-value-for-parameter

    # Keep accepting compatibility keywords without changing the constructor contract.
    def __init__(self, data=None, requires_grad=True, **kwargs):  # pylint: disable=unused-argument
        if data is None:
            data = msadapter.empty(0)
        # Share storage without sharing the source tensor's autograd metadata.
        if type(data) in (Tensor, Parameter):
            data = data.detach()
        super().__init__(data)
        self.meta = False
        self.param_info = ParamInfo()
        self.param_info.name = str(uuid.uuid4())
        self.param_info.parameter_shape = self._shape
        self.param_info.requires_grad = requires_grad
        self._requires_grad = requires_grad
        self._is_meta = False


    def __deepcopy__(self, memodict):
        new_obj = Parameter(self)
        return new_obj

    def clone(self):
        return copy.deepcopy(self)

    def __parameter__(self): # only for O2
        """For parse check."""

    @property
    def name(self): # only for O2
        """
        Get the name of the parameter.

        Examples:
            >>> from mindspore import Tensor, Parameter
            >>> import numpy as np
            >>> x = Parameter(Tensor(np.array([1, 2], dtype=np.float32)), name="param")
            >>> x.name = "param1"
            >>> x.name
            'param1'
        """
        return self.param_info.name

    @property
    def is_meta(self):
        return self._is_meta


class UninitializedTensorMixin:
    """Common operations and access guards for uninitialized tensors."""

    _allowed_methods = [
        Tensor.__hash__,
        Tensor.size,
        Tensor.copy_,
        Tensor.is_complex,
        Tensor.is_floating_point,
        Tensor.half,
        Tensor.float,
        Tensor.double,
        # Tensor.char, mindspore.Tensor does not have char dtype
        Tensor.short,
        Tensor.int,
        Tensor.long,
        Tensor.cuda,
        Tensor.cpu,
        Tensor.to,
        Tensor.get_device,
        # msadapter._has_compatible_shallow_copy_type, msadapter Tensor does not have this method
    ]

    def materialize(self, shape, device=None, dtype=None):
        r"""Create a Parameter or Tensor with the same properties of the uninitialized one.

        Given a shape, it materializes a parameter in the same device
        and with the same `dtype` as the current one or the specified ones in the
        arguments.

        Args:
            shape : (tuple): the shape for the materialized tensor.
            device (:class:`torch.device`): the desired device of the parameters
                and buffers in this module. Optional.
            dtype (:class:`torch.dtype`): the desired floating point type of
                the floating point parameters and buffers in this module. Optional.
        """
        if device is None:
            device = self.data.device
        if dtype is None:
            dtype = self.data.dtype
        self.data = msadapter.empty(shape, device=device, dtype=dtype)
        self.__class__ = self.cls_to_become

    @property
    def shape(self):
        raise RuntimeError(
            'Can\'t access the shape of an uninitialized parameter or buffer. '
            'This error usually happens in `load_state_dict` when trying to load '
            'an uninitialized parameter into an initialized one. '
            'Call `forward` to initialize the parameters before accessing their attributes.')

    def share_memory_(self):
        raise RuntimeError(
            'Can\'t share memory on an uninitialized parameter or buffer. '
            'Call `forward` to initialize the parameters before calling '
            '`module.share_memory()`.')

    def __repr__(self):
        return f'<{self.__class__.__name__}>'

    def __reduce_ex__(self, proto):
        # See Note [Don't serialize hooks]
        return (
            self.__class__,
            (self.requires_grad,)
        )

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        # method-wrapper is to detect access to Tensor properties that are
        # wrapped in descriptors
        if func in cls._allowed_methods or func.__class__.__name__ == 'method-wrapper':
            if kwargs is None:
                kwargs = {}
            return super().__torch_function__(func, types, args, kwargs)
        raise ValueError(
            f'Attempted to use an uninitialized parameter in {func}. '
            'This error happens when you are using a `LazyModule` or '
            f'explicitly manipulating `torch.nn.parameter.{cls.__name__}` '
            'objects. When using LazyModules Call `forward` with a dummy batch '
            'to initialize the parameters before calling torch functions')

class UninitializedBuffer(UninitializedTensorMixin, Tensor):
    r"""A buffer that is not initialized.

    Uninitialized Buffer is a special case of :class:`torch.Tensor`
    where the shape of the data is still unknown.

    Unlike a :class:`torch.Tensor`, uninitialized parameters
    hold no data and attempting to access some properties, like their shape,
    will throw a runtime error. The only operations that can be performed on an uninitialized
    parameter are changing its datatype, moving it to a different device and
    converting it to a regular :class:`torch.Tensor`.

    The default device or dtype to use when the buffer is materialized can be set
    during construction using e.g. ``device='cuda'``.
    """

    cls_to_become = Tensor

    def __new__(cls, device=None, dtype=None) -> None:
        factory_kwargs = {'device': device, 'dtype': dtype}
        data = msadapter.empty(0, **factory_kwargs)
        return Tensor._make_subclass(cls, data)

# Metaclass to combine _TensorMeta and the instance check override for Buffer.
class _BufferMeta(_TensorMeta):
    # Make `isinstance(t, Buffer)` return True for custom tensor instances that have the _is_buffer flag.
    def __instancecheck__(cls, instance) -> bool:
        if cls is Buffer:
            if isinstance(instance, Tensor) and getattr(
                instance, "_is_buffer", False
            ):
                return True
        return super().__instancecheck__(instance)

class Buffer(Tensor, metaclass=_BufferMeta):
    r"""A kind of Tensor that should not be considered a model
    parameter. For example, BatchNorm's ``running_mean`` is not a parameter, but is part of the module's state.

    Buffers are :class:`~torch.Tensor` subclasses, that have a
    very special property when used with :class:`Module` s -- when they're
    assigned as Module attributes they are automatically added to the list of
    its buffers, and will appear e.g. in :meth:`~torch.nn.Module.buffers` iterator.
    Assigning a Tensor doesn't have such effect. One can still assign a Tensor as explicitly by using
    the :meth:`~torch.nn.Module.register_buffer` function.

    Args:
        data (Tensor): buffer tensor.
        persistent (bool, optional): whether the buffer is part of the module's
            :attr:`state_dict`. Default: ``True``
    """

    def __new__(cls, data=None, *, persistent=True):
        if data is None:
            data = msadapter.empty(0)

        t = data.detach().requires_grad_(data.requires_grad)
        # pyrefly: ignore [missing-attribute]
        t.persistent = persistent
        # pyrefly: ignore [missing-attribute]
        t._is_buffer = True
        return t

    __torch_function__ = _disabled_torch_function_impl

class UninitializedParameter(Parameter):
    def __init__(self, input_data=None, requires_grad=True):
        super().__init__(input_data, requires_grad)
