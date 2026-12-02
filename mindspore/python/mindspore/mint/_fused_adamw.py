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
"""Native tensor-list fused AdamW interface."""
from mindspore.common import Tensor
from mindspore.ops.auto_generate import FusedAdamWInplace


def _fused_adamw_(self, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, *,
                  lr, beta1, beta2, weight_decay, eps, amsgrad, maximize, grad_scale=None, found_inf=None):
    r"""
    Update every parameter and its optimizer states in place with fused AdamW.

    Each tensor in `state_steps` is the current, one-based step. This function
    does not increment the steps or modify `grads`. It returns ``None``.
    All tensors in the six lists must be on the same device.

    Note:
        Only PyNative mode is supported. The scalar-learning-rate Ascend path
        follows torch_npu 2.13.0: `grad_scale` and `found_inf` are accepted but
        ignored. In particular, `found_inf` does not suppress an update.
        Tensor learning rates, which use CPU fallback in that version, are not supported.

    Args:
        self (Union[tuple[Tensor], list[Tensor]]): Parameters to update, with float16,
            float32 or bfloat16 dtype and arbitrary shapes.
        grads (Union[tuple[Tensor], list[Tensor]]): Corresponding gradients.
        exp_avgs (Union[tuple[Tensor], list[Tensor]]): First moment states.
        exp_avg_sqs (Union[tuple[Tensor], list[Tensor]]): Second moment states.
        max_exp_avg_sqs (Union[tuple[Tensor], list[Tensor]]): Maximum second moment
            states for AMSGrad. Can be empty when `amsgrad` is ``False``.
        state_steps (Union[tuple[Tensor], list[Tensor]]): Current step for each parameter,
            with float32 or int64 dtype. Each tensor contains one element.

    Keyword Args:
        lr (float): Learning rate.
        beta1 (float): First moment exponential decay rate.
        beta2 (float): Second moment exponential decay rate.
        weight_decay (float): Decoupled weight decay coefficient.
        eps (float): Denominator epsilon.
        amsgrad (bool): Whether to update maximum second moment states.
        maximize (bool): Whether to maximize the objective.
        grad_scale (Tensor, optional): Accepted for compatibility. Default: ``None``.
        found_inf (Tensor, optional): Accepted for compatibility. Default: ``None``.

    Returns:
        None.

    Raises:
        RuntimeError: If the tensor list lengths differ, except an empty `max_exp_avg_sqs`,
            or their devices differ.
        TypeError: If `lr` is a Tensor.
        NotImplementedError: If all six lists are empty and both AMP arguments are ``None``.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> from mindspore import mint
        >>> params = [ms.Tensor([1., 2.], ms.float32)]
        >>> grads = [ms.Tensor([0.1, 0.2], ms.float32)]
        >>> exp_avgs = [ms.Tensor([0., 0.], ms.float32)]
        >>> exp_avg_sqs = [ms.Tensor([0., 0.], ms.float32)]
        >>> steps = [ms.Tensor(1., ms.float32)]
        >>> result = mint._fused_adamw_(params, grads, exp_avgs, exp_avg_sqs, [], steps,
        ...                   lr=0.01, beta1=0.9, beta2=0.999, weight_decay=0.01,
        ...                   eps=1e-8, amsgrad=False, maximize=False)
        >>> print(result)
        None
    """
    if isinstance(lr, Tensor):
        raise TypeError("For '_fused_adamw_', Tensor learning rates are not supported on Ascend.")
    sequences = (self, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps)
    if all(isinstance(value, (list, tuple)) and not value for value in sequences) and (
            grad_scale is None and found_inf is None):
        raise NotImplementedError("For '_fused_adamw_', there were no tensor arguments to this function.")
    FusedAdamWInplace()(self, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps,
                       lr, beta1, beta2, weight_decay, eps, amsgrad, maximize, grad_scale, found_inf)
