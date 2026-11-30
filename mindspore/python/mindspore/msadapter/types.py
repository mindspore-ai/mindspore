from builtins import (  # noqa: F401
    bool as _bool,
    bytes as _bytes,
    complex as _complex,
    float as _float,
    int as _int,
    str as _str,
)
from typing import Any, List, Tuple, IO, TYPE_CHECKING, Union, Dict, Sequence
from typing_extensions import Self, TypeAlias
from mindspore._c_expression.typing import Type as dtype
import mindspore
import msadapter

_TensorOrTensors = Union[msadapter.Tensor, Sequence[msadapter.Tensor]]
Device: TypeAlias = Union[str, int, None]

class device:
    """Describe a device and temporarily select it as a PyNative context.

    Args:
        name (str, int or device): A device string such as ``"cpu"`` or
            ``"npu:0"``, an NPU index, or an existing device descriptor.
            ``"cuda"`` and ``"Ascend"`` also select the Ascend backend;
            ``"meta"`` selects MindSpore's Meta device.
        index (int, optional): Device index when ``name`` is a device type
            string. An explicit index, including zero, takes priority. If
            omitted, use the current index for the same device type, or zero
            when selecting a different device type.

    Used in a ``with`` statement, this object selects MindSpore's process-wide
    PyNative device for tensor creation and operator execution. Exiting the
    scope restores the previous device, including on exceptions and in nested
    scopes. Requires MindSpore 2.10 or newer.

    Examples:
        >>> import msadapter as torch
        >>> with torch.device("cpu") as selected:
        ...     value = torch.empty(2)
    """

    def __init__(self, name, index = None):
        if isinstance(name, device):
            if hasattr(name, "type"):
                self.type = name.type

            if hasattr(name, "index"):
                self.index = name.index

            return

        if isinstance(name, _int) and not isinstance(name, _bool):
            if index is not None:
                raise TypeError("device index must not be specified twice")
            self.type = "npu"
            self.index = name
            return

        if index is not None:
            self.type = name
            self.index = index
            return

        names = name.split(":")
        if len(names) == 1:
            self.type = names[0]
            self.index = None
        elif len(names) == 2:
            self.type = names[0]
            self.index = int(names[1])
        else:
            raise ValueError("Invalid device arguments: %s!" % str(name))

    def __eq__(self, other):
        return str(self) == str(other)

    def __hash__(self):
        return hash(str(self))

    def __str__(self):
        if self.index is not None:
            return f"{self.type}:{self.index}"
        return self.type

    def __repr__(self):
        if self.index is not None:
            return f"device(type='{self.type}', index='{self.index}')"
        return f"device(type='{self.type}')"

    def __enter__(self):
        from ._device import _device_target_and_index
        target, index = _device_target_and_index(self)
        self._context = mindspore.DeviceCtx(target, index)
        self._context.__enter__()
        return self

    def __exit__(self, type, value, traceback):
        return self._context.__exit__(type, value, traceback)



# Meta-type for "numeric" things; matches our docs
Number: TypeAlias = Union[int, float, bool]
# tuple for isinstance(x, Number) checks.
# FIXME: refactor once python 3.9 support is dropped.
_Number = (int, float, bool)

# Storage protocol implemented by ${Type}StorageBase classes
class Storage:
    _cdata: int
    device: device
    dtype: dtype
    _torch_load_uninitialized: bool

    def __deepcopy__(self, memo: Dict[int, Any]) -> "Storage":
        raise NotImplementedError

    def _new_shared(self, size: int) -> "Storage":
        raise NotImplementedError

    def _write_file(
        self,
        f: Any,
        is_real_file: bool,
        save_size: bool,
        element_size: int,
    ) -> None:
        raise NotImplementedError

    def element_size(self) -> int:
        raise NotImplementedError

    def is_shared(self) -> bool:
        raise NotImplementedError

    def share_memory_(self) -> "Storage":
        raise NotImplementedError

    def nbytes(self) -> int:
        raise NotImplementedError

    def cpu(self) -> "Storage":
        raise NotImplementedError

    def data_ptr(self) -> int:
        raise NotImplementedError

    def from_file(
        self,
        filename: str,
        shared: bool = False,
        nbytes: int = 0,
    ) -> "Storage":
        raise NotImplementedError

    def _new_with_file(
        self,
        f: Any,
        element_size: int,
    ) -> "Storage":
        raise NotImplementedError

_device = device
_dtype = dtype
_size = Union[msadapter.Size, List[_int], Tuple[_int, ...]]
