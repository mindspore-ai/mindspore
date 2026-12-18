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
"""Device and dtype grouping for the torch foreach compatibility APIs."""

from mindspore import mint
from msadapter import Tensor

_foreach_supported_types = [Tensor]


def _device_has_foreach_support(device):
    """Only advertise clipping when both the norm and the in-place scale are available."""
    return (device.type in ("cpu", "npu") and hasattr(mint, "_foreach_norm")
            and hasattr(mint, "_foreach_mul_"))


def _has_foreach_support(tensors, device):
    """Respect the mutable registry, including explicitly registered tensor subclasses."""
    return _device_has_foreach_support(device) and all(
        tensor is None or type(tensor) in _foreach_supported_types for tensor in tensors
    )


def _group_tensors_by_device_and_dtype(tensorlistlist, with_indices=False):
    """Group aligned lists by the first list while preserving tensor references and indices."""
    if not tensorlistlist or not tensorlistlist[0]:
        raise RuntimeError("Expected a non-empty first tensor list.")
    primary = tensorlistlist[0]
    if any(items and len(items) != len(primary) for items in tensorlistlist):
        raise RuntimeError("Tensor lists must have the same length or be empty.")

    groups = {}
    for index, tensor in enumerate(primary):
        if tensor is None:
            raise RuntimeError("The first tensor list must not contain None.")
        key = (tensor.device, tensor.dtype)
        if key not in groups:
            groups[key] = ([[] for _ in tensorlistlist], [])
        buckets, indices = groups[key]
        for items, bucket in zip(tensorlistlist, buckets):
            if items:
                bucket.append(items[index])
        if with_indices:
            indices.append(index)
    return groups
