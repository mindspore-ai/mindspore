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

"""Backend selection for differentiable all-gather."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mindspore import msadapter as msa
from msadapter.distributed.nn import functional as dist_nn  # pylint: disable=wrong-import-order
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend910b"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("backend", ["hccl", "nccl", "gloo"])
def test_all_gather_backward_backend(backend, monkeypatch):
    """
    Feature: Differentiable all-gather.
    Description: Check the collective selected for two ranks and the gradient returned to rank one.
    Expectation: HCCL and NCCL use native sum reduce-scatter. Gloo retains the all-to-all fallback.
    """
    # pylint: disable=protected-access
    ctx = SimpleNamespace(group=object())
    grads = (msa.tensor([1.]), msa.tensor([3.]))
    reduced = msa.tensor([4.])
    native = Mock(return_value=reduced)
    fallback = Mock(return_value=grads)
    monkeypatch.setattr(dist_nn.dist, "get_backend", lambda group: backend)
    monkeypatch.setattr(dist_nn.dist, "get_rank", lambda group: 1)
    monkeypatch.setattr(dist_nn._Reduce_Scatter, "apply", native)
    monkeypatch.setattr(dist_nn._AlltoAll, "apply", fallback)

    group_grad, tensor_grad = dist_nn._AllGather.backward(ctx, *grads)
    assert group_grad is None
    if backend == "gloo":
        native.assert_not_called()
        fallback.assert_called_once()
        assert tensor_grad.item() == 4.
    else:
        fallback.assert_not_called()
        native.assert_called_once()
        op, group, dest, first, second = native.call_args.args
        assert op == dist_nn.ReduceOp.SUM and group is ctx.group
        assert dest.shape == grads[1].shape and dest.dtype == grads[1].dtype
        assert first is grads[0] and second is grads[1]
        assert tensor_grad is reduced
