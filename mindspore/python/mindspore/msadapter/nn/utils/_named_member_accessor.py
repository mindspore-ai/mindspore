import msadapter
from mindspore import Tensor

_MISSING: Tensor = object()  # type: ignore[assignment]

def swap_tensor(
    module: "msadapter.nn.Module",
    name: str,
    tensor: Tensor,
    allow_missing: bool = False,
) -> Tensor:
    if not isinstance(module, msadapter.nn.Module):
        raise TypeError(f"{module} is not an instance of msadapter.nn.Module")
    if (
        tensor is not _MISSING
        and not isinstance(tensor, Tensor)
        and tensor is not None
    ):
        raise TypeError(f"{tensor} is not an instance of Tensor")
    if "." in name:
        raise KeyError('tensor name can\'t contain "."')
    if name == "":
        raise KeyError('tensor name can\'t be empty string ""')

    orig_tensor: Tensor
    if name in module._parameters:
        orig_tensor = module._parameters[name]  # type: ignore[assignment]
        if tensor is not _MISSING:
            module._parameters[name] = tensor  # type: ignore[assignment]
        else:
            del module._parameters[name]
    elif name in module._buffers:
        orig_tensor = module._buffers[name]  # type: ignore[assignment]
        if tensor is not _MISSING:
            module._buffers[name] = tensor
        else:
            del module._buffers[name]
    else:
        try:
            orig_tensor = getattr(module, name)
        except AttributeError as ex:
            if not allow_missing:
                raise AttributeError(
                    f"{module._get_name()} has no attribute `{name}`"
                ) from ex
            orig_tensor = _MISSING
        if (
            orig_tensor is not _MISSING
            and not isinstance(orig_tensor, Tensor)
            and orig_tensor is not None
        ):
            raise TypeError(
                f"attribute `{name}`: {orig_tensor} is not an instance of Tensor"
            )
        if tensor is not _MISSING:
            setattr(module, name, tensor)
        elif hasattr(module, name):
            delattr(module, name)
    return orig_tensor
