import mindspore
from mindspore.ops.composite.base import _is_differentiable_type
from mindspore import jit, context
from mindspore.common import dtype
from mindspore.common import Tensor
from ..share.utils import allclose_nparray


class _NonLeafInputsCell(mindspore.nn.Cell):
    """Give the tested cell non-leaf inputs so in-place ops do not hit leaf rules."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def construct(self, *inputs):
        copied_inputs = []
        for value in inputs:
            if isinstance(value, Tensor):
                copied_inputs.append(value.copy())
            else:
                copied_inputs.append(value)
        return self.net(*copied_inputs)


class CtrlFactory():
    def __init__(self, *inputs):
        super().__init__()
        self.ms_input = [Tensor(x, dtype.float32) for x in inputs]

        self.count = 0
        self.dyn = []
        for x in self.ms_input:
            xshp = x.shape
            if xshp:
                dshp = [None for _ in x.shape]
                dynt = Tensor(shape=dshp, dtype=x.dtype)
                self.dyn.append(dynt)
            else:
                self.dyn.append(x)

    def compare(self, ps_net, pi_net, dyn=False):
        self.count += 1
        if self.count == 2:
            for x in self.tc_input:
                if x.grad is not None:
                    x.grad.data.zero_()
        for net in (ps_net, pi_net):
            for param in net.get_parameters():
                param.requires_grad_(False)
        if dyn:
            ps_net.set_inputs(*self.dyn)
            pi_net.set_inputs(*self.dyn)
        grad_position = [idx for idx, t in enumerate(self.ms_input) if isinstance(t, Tensor) and _is_differentiable_type(t.dtype)]
        context.set_context(mode=context.GRAPH_MODE)
        jit(function=ps_net.construct, capture_mode="ast")
        grad_net = mindspore.value_and_grad(_NonLeafInputsCell(ps_net), grad_position=tuple(grad_position))
        ps_out, ps_grad = grad_net(*self.ms_input)
        context.set_context(mode=context.PYNATIVE_MODE)
        jit(function=pi_net.construct, capture_mode="bytecode")
        grad_net = mindspore.value_and_grad(_NonLeafInputsCell(pi_net), grad_position=tuple(grad_position))
        pi_out, pi_grad = grad_net(*self.ms_input)
        allclose_nparray(pi_out.asnumpy(), ps_out.asnumpy(), 0.001, 0.001)
        if len(grad_position) == 1:
            allclose_nparray(ps_grad.asnumpy(), pi_grad.asnumpy(), 0.001, 0.001)
            return
        for s, i in zip(ps_grad, pi_grad):
            allclose_nparray(s.asnumpy(), i.asnumpy(), 0.001, 0.001)
