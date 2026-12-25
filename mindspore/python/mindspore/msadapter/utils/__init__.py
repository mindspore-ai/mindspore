"""utils"""

# MindSpore keeps the Python-level swap in mindspore/common/tensor.py; re-export it here.
from mindspore.common.tensor import swap_tensors  # pylint: disable=unused-import

from . import data, _pytree, checkpoint, deterministic
