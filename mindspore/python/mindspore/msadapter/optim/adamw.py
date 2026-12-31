"""adamw optimizer"""
# pylint: disable=unneeded-not, use-dict-literal
# mypy: allow-untyped-defs
from typing import Optional, Tuple, Union

import mindspore
from mindspore import Tensor, msadapter
from .. import ops
from .optimizer import (
    _get_scalar_dtype,
    Optimizer,
    ParamsT,
)

__all__ = ["AdamW"]


def _validate_options(fused, foreach, differentiable):
    """Check constructor options independently of per-group overrides."""
    if fused and differentiable:
        raise RuntimeError("`fused` does not support `differentiable`")
    if fused and foreach:
        raise RuntimeError("`fused` and `foreach` cannot be `True` together.")
    if differentiable or foreach:
        raise NotImplementedError("AdamW does not support differentiable=True or foreach=True")


def _cpu_update(param, grad, state, group):
    """CPU has no AdamW primitive. Keep epsilon outside the bias correction."""
    beta1, beta2 = group["betas"]
    step = state["step"].item()
    if group["maximize"]:
        grad = -grad
    # Do not round small gradients or epsilon to zero in half precision.
    dtype = mindspore.float32 if param.dtype in (mindspore.float16, mindspore.bfloat16) else param.dtype
    grad = grad.to(dtype=dtype)
    mean = state["exp_avg"].to(dtype=dtype) * beta1 + grad * (1 - beta1)
    variance = state["exp_avg_sq"].to(dtype=dtype) * beta2 + (1 - beta2) * grad * grad
    state["exp_avg"].copy_(mean)
    state["exp_avg_sq"].copy_(variance)
    if group["amsgrad"]:
        maximum = state["max_exp_avg_sq"]
        variance = mindspore.mint.maximum(maximum.to(dtype=dtype), variance)
        maximum.copy_(variance)
    denom = variance.sqrt() / (1 - beta2 ** step) ** 0.5 + group["eps"]
    lr = group["lr"]
    decayed = param.to(dtype=dtype) * (1 - lr * group["weight_decay"])
    param.copy_(decayed - (lr / (1 - beta1 ** step)) * mean / denom)


def _active_fused_params(group):
    """Validate the whole group before any parameter or counter advances."""
    active = []
    for param in group["params"]:
        grad = param.grad
        if grad is None:
            continue
        if grad.is_sparse:
            raise RuntimeError("AdamW does not support sparse gradients")
        device = param.device
        if device.type not in ("cpu", "npu") or not param.is_floating_point():
            raise RuntimeError("Fused AdamW requires floating point parameters on CPU or NPU")
        active.append((param, grad, device))
    return active


def _fused_step(group, states, inv_scale):
    """Advance active parameters once. The Ascend wrapper expects one-based steps."""
    params, grads, means, variances, maxima, steps = [], [], [], [], [], []
    for param, grad, device in _active_fused_params(group):
        if inv_scale is not None:
            grad.copy_(ops.mul(grad, inv_scale.to(device=device)))
        state = states[param]
        if not state:
            state["step"] = msadapter.zeros((), dtype=mindspore.float32, device=device)
            state["exp_avg"] = ops.zeros_like(param)
            state["exp_avg_sq"] = ops.zeros_like(param)
            if group["amsgrad"]:
                state["max_exp_avg_sq"] = ops.zeros_like(param)
        elif not ops.is_tensor(state["step"]):
            # A group can enable fused updates after regular steps with an integer counter.
            state["step"] = msadapter.tensor(state["step"], dtype=mindspore.float32, device=device)
        state["step"].add_(1)
        if device.type == "cpu":
            _cpu_update(param, grad, state, group)
            continue
        params.append(param)
        grads.append(grad)
        means.append(state["exp_avg"])
        variances.append(state["exp_avg_sq"])
        if group["amsgrad"]:
            maxima.append(state["max_exp_avg_sq"])
        steps.append(state["step"])
    if params:
        beta1, beta2 = group["betas"]
        msadapter._fused_adamw_(  # pylint: disable=protected-access
            params, grads, means, variances, maxima, steps, lr=group["lr"], beta1=beta1, beta2=beta2,
            weight_decay=group["weight_decay"], eps=group["eps"], amsgrad=group["amsgrad"], maximize=group["maximize"],
        )


class AdamW(Optimizer):
    """AdamW with optional AMSGrad.

    With fused=True, Ascend uses the fused AdamW operator. CPU uses an
    equivalent tensor update because the fused operator is Ascend-only.
    """

    def __init__(
        self,
        params: ParamsT,
        lr: Union[float, Tensor] = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        *,
        maximize: bool = False,
        foreach: Optional[bool] = None,
        differentiable: bool = False,
        fused: Optional[bool] = None,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        _validate_options(fused, foreach, differentiable)
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            maximize=maximize,
            foreach=foreach,
            differentiable=differentiable,
            fused=fused,
        )
        super().__init__(params, defaults)

    @property
    def _step_supports_amp_scaling(self):
        """Use the optimizer-wide AMP protocol only when every group supports it."""
        return all(group.get("fused") for group in self.param_groups)

    def __setstate__(self, state):
        super().__setstate__(state)
        self.defaults.setdefault("fused", None)
        for group in self.param_groups:
            group.setdefault("amsgrad", False)
            group.setdefault("maximize", False)
            group.setdefault("foreach", None)
            group.setdefault("capturable", False)
            group.setdefault("differentiable", False)
            fused = group.setdefault("fused", None)
            for p in group["params"]:
                p_state = self.state.get(p, [])
                if not p_state:
                    continue
                if fused:
                    device = p.device
                    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                        if key in p_state:
                            p_state[key] = p_state[key].to(device=device, dtype=p.dtype)
                    step = p_state["step"]
                    if ops.is_tensor(step):
                        p_state["step"] = step.to(device=device, dtype=mindspore.float32)
                    else:
                        p_state["step"] = msadapter.tensor(step, device=device, dtype=mindspore.float32)
                elif not ops.is_tensor(p_state["step"]):
                    step = float(p_state["step"])
                    p_state["step"] = (
                        msadapter.tensor(step, dtype=_get_scalar_dtype(), device=p.device)
                        if group["capturable"] else mindspore.tensor(step, dtype=_get_scalar_dtype())
                    )

    def step(self, grads=None):
        """Perform a single optimization step.

        Args:
            closure (Callable, optional): A closure that reevaluates the model
                and returns the loss.
        """

        # GradScaler provides one overflow flag for the entire optimizer.
        # Check it before creating state, advancing counters or applying weight decay.
        found_inf = getattr(self, "found_inf", None)
        if found_inf is not None and found_inf.item():
            return
        # Explicit unscale_ has already divided the gradients and leaves grad_scale unset.
        grad_scale = getattr(self, "grad_scale", None)
        inv_scale = grad_scale.double().reciprocal().float() if grad_scale is not None else None

        for group in self.param_groups:
            # The foreach conflict applies to constructor options. Within a
            # parameter group, PyTorch gives fused dispatch precedence.
            if group.get("fused"):
                if group.get("differentiable"):
                    raise RuntimeError("Adam with fused=True does not support differentiable=True")
                with msadapter.no_grad():
                    _fused_step(group, self.state, inv_scale)
                continue
            amsgrad = group['amsgrad']
            maximize = group["maximize"]
            for p in group['params']:
                grad = p.grad
                if grad is None:
                    continue
                if maximize:
                    grad = -grad

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    # Exponential moving average of gradient values
                    state['exp_avg'] = ops.zeros_like(p)
                    # Exponential moving average of squared gradient values
                    state['exp_avg_sq'] = ops.zeros_like(p)
                    if amsgrad:
                        # Maintains max of all exp. moving avg. of sq. grad. values
                        state['max_exp_avg_sq'] = ops.zeros_like(p)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                if amsgrad:
                    max_exp_avg_sq = state['max_exp_avg_sq']
                beta1, beta2 = group['betas']

                state['step'] += 1

                if group['weight_decay'] != 0:
                    ops.assign(p, (1 - group['lr'] * group['weight_decay']) * p)
                beta1_power = beta1 ** state['step']
                beta2_power = beta2 ** state['step']
                if amsgrad:
                    ops.optim.raw_adam_amsgrad(
                        p, exp_avg, exp_avg_sq, max_exp_avg_sq,
                        beta1_power, beta2_power, group['lr'], beta1, beta2, group['eps'], grad,
                    )
                else:
                    ops.optim.raw_adam(p, exp_avg, exp_avg_sq, beta1_power, beta2_power,
                                               group['lr'], beta1, beta2, group['eps'], grad)
