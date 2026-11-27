from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, Callable
import msadapter
import msadapter.nn as nn
from msadapter import Tensor
from mindspore import value_and_grad


def functional_call(
    module: "msadapter.nn.Module",
    parameter_and_buffer_dicts: Union[Dict[str, Tensor], Sequence[Dict[str, Tensor]]],
    args: Union[Any, Tuple],
    kwargs: Optional[Dict[str, Any]] = None,
    *,
    tie_weights: bool = True,
    strict: bool = False
):
    return module(*args, **kwargs)

def grad_and_value(
    func: Callable,
    argnums: int = 0,
    has_aux: bool = False,
    weights: Union[Tensor, list[Tensor], Tuple[Tensor]] = None,
) -> Callable:
    return value_and_grad(func, grad_position=argnums, weights=weights, has_aux=has_aux)
