"""sgd"""
# pylint: disable=use-dict-literal
# mypy: allow-untyped-defs
from ..autograd.grad_mode import no_grad
from ..configs import HAS_OP_PLUGIN
from .optimizer import Optimizer

__all__ = ["SGD"]


class SGD(Optimizer):
    """Apply stochastic gradient descent with optional momentum and Nesterov acceleration."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        momentum: float = 0,
        dampening: float = 0,
        weight_decay: float = 0,
        nesterov=False,
        *,
        maximize: bool = False,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            nesterov=nesterov,
            maximize=maximize,
        )
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")
        super().__init__(params, defaults)

    def __setstate__(self, state):
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault("nesterov", False)
            group.setdefault("maximize", False)
            for param in group["params"]:
                param_state = self.state.get(param)
                if param_state and param_state.get("momentum_buffer") is not None:
                    buf = param_state["momentum_buffer"]
                    param_state["momentum_buffer"] = buf.to(device=param.device, dtype=param.dtype)

    @no_grad()
    def step(self, grads=None):
        """Perform one SGD update for each parameter with a gradient."""
        for group in self.param_groups:
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if group["maximize"]:
                    grad = -grad
                if weight_decay != 0:
                    grad = grad.add(param, alpha=weight_decay)
                if momentum != 0:
                    state = self.state[param]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        # The first gradient initializes the buffer without dampening.
                        buf = state["momentum_buffer"] = grad.detach().clone()
                    elif HAS_OP_PLUGIN and buf.device.type == "npu":
                        buf.mul_(momentum).add_(grad, alpha=1 - group["dampening"])
                    else:
                        # CPU mul_ may not write back even with the plugin enabled.
                        buf.copy_(buf.mul(momentum).add(grad, alpha=1 - group["dampening"]))
                    grad = grad.add(buf, alpha=momentum) if group["nesterov"] else buf
                if HAS_OP_PLUGIN:
                    param.add_(grad, alpha=-group["lr"])
                else:
                    # The CPU fallback for add_ can return a new tensor without writing back.
                    param.copy_(param.add(grad, alpha=-group["lr"]))
