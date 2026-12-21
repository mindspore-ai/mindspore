from mindspore.nn import Cell
from mindspore.common import dtype as ms
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore import context, jit
from mindspore.common.parameter import Parameter
from ..share.utils import match_array
from tests.mark_utils import arg_mark


# These tests compare execution modes after augmented assignments mutate input tensors.
# Give each compile and execution call an independent tensor with the same initial value.
class CtrlForContinueWhileX(Cell):
    def __init__(self):
        super().__init__()
        self.add = P.Add()

    def construct(self, x):
        out = x.copy()
        for _ in range(3):
            x -= 1
            if x < 5:
                continue
            out = self.add(out, x)
        while x > 1:
            out = self.add(out, x)
            x -= 1
        return out


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_control_flow_for_while_continue_in_for_x():
    """
    Feature: PIJit
    Description: create a net, with break in while
    Expectation: No exception.
    """
    context.set_context(mode=context.GRAPH_MODE)
    ps_net = CtrlForContinueWhileX()
    jit(function=CtrlForContinueWhileX.construct, capture_mode="ast")(ps_net, Tensor([7], ms.int32))
    ps_out = ps_net(Tensor([7], ms.int32))
    context.set_context(mode=context.PYNATIVE_MODE)
    pi_net = CtrlForContinueWhileX()
    jit(function=CtrlForContinueWhileX.construct, capture_mode="bytecode")(pi_net, Tensor([7], ms.int32))
    pi_out = pi_net(Tensor([7], ms.int32))
    match_array(ps_out, pi_out)


class CtrlForContinueWhile(Cell):
    def __init__(self):
        super().__init__()
        self.add = P.Add()

    def construct(self, x):
        out = x
        for i in range(5):
            out = self.add(out, x)
            if i > 2:
                continue
        while x > 1:
            x -= 1
            out = self.add(out, x)
        return out


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_control_flow_for_while_continue_in_for():
    """
    Feature: PIJit
    Description: create a net, with continue in for, for by while
    Expectation: No exception.
    """
    context.set_context(mode=context.GRAPH_MODE)
    ps_net = CtrlForContinueWhile()
    jit(function=CtrlForContinueWhile.construct, capture_mode="ast")(ps_net, Tensor([3], ms.int32))
    ps_out = ps_net(Tensor([3], ms.int32))
    context.set_context(mode=context.PYNATIVE_MODE)
    pi_net = CtrlForContinueWhile()
    jit(function=CtrlForContinueWhile.construct, capture_mode="bytecode")(pi_net, Tensor([3], ms.int32))
    pi_out = pi_net(Tensor([3], ms.int32))
    match_array(ps_out, pi_out)


class CtrlForWhileContinueOne(Cell):
    def __init__(self, tensor):
        super().__init__()
        self.param = Parameter(tensor, name="p", requires_grad=False)

    def construct(self, x):
        for _ in range(3):
            self.param += 2
            x += 1
            if x > 1:
                continue
        while x < 5:
            self.param += 1
            x = x + 1
        return x


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_control_flow_while_for_param_continue_in_for():
    """
    Feature: PIJit
    Description: create a net, with continue in for, for by while
    Expectation: No exception.
    """
    t = 2
    context.set_context(mode=context.GRAPH_MODE)
    ps_net = CtrlForWhileContinueOne(t)
    jit(function=CtrlForWhileContinueOne.construct, capture_mode="ast")(ps_net, Tensor([-2], ms.int32))
    ps_out = ps_net(Tensor([-2], ms.int32))
    context.set_context(mode=context.PYNATIVE_MODE)
    pi_net = CtrlForWhileContinueOne(t)
    jit(function=CtrlForWhileContinueOne.construct, capture_mode="bytecode")(pi_net, Tensor([-2], ms.int32))
    pi_out = pi_net(Tensor([-2], ms.int32))
    match_array(ps_out, pi_out)


class CtrlForWhileContinueAdd(Cell):
    def __init__(self):
        super().__init__()
        self.add = P.Add()

    def construct(self, x):
        out = x
        for _ in range(3):
            out = self.add(out, x)
            x += 1
            if x > 1:
                continue
        while x < 5:
            x += 1
            out = self.add(out, x)
        return out


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_control_flow_for_by_while_continue_no_param():
    """
    Feature: PIJit
    Description: create a net, with continue in for, for by while
    Expectation: No exception.
    """
    context.set_context(mode=context.GRAPH_MODE)
    ps_net = CtrlForWhileContinueAdd()
    jit(function=CtrlForWhileContinueAdd.construct, capture_mode="ast")(ps_net, Tensor([-2], ms.int32))
    ps_out = ps_net(Tensor([-2], ms.int32))
    context.set_context(mode=context.PYNATIVE_MODE)
    pi_net = CtrlForWhileContinueAdd()
    jit(function=CtrlForWhileContinueAdd.construct, capture_mode="bytecode")(pi_net, Tensor([-2], ms.int32))
    pi_out = pi_net(Tensor([-2], ms.int32))
    match_array(ps_out, pi_out)


class CtrlForWhileContinueX(Cell):
    def __init__(self):
        super().__init__()
        self.add = P.Add()

    def construct(self, x):
        out = x.copy()
        for _ in range(3):
            x -= 1
            out = self.add(out, x)
        while x > 1:
            x -= 1
            if x < 0:
                continue
            out = self.add(out, x)
        return out


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_control_flow_for_by_while_continue_in_while_x():
    """
    Feature: PIJit
    Description: create a net, with continue in while, for by while
    Expectation: No exception.
    """
    context.set_context(mode=context.GRAPH_MODE)
    ps_net = CtrlForWhileContinueX()
    jit(function=CtrlForWhileContinueX.construct, capture_mode="ast")(ps_net, Tensor([3], ms.int32))
    ps_out = ps_net(Tensor([3], ms.int32))
    context.set_context(mode=context.PYNATIVE_MODE)
    pi_net = CtrlForWhileContinueX()
    jit(function=CtrlForWhileContinueX.construct, capture_mode="bytecode")(pi_net, Tensor([3], ms.int32))
    pi_out = pi_net(Tensor([3], ms.int32))
    match_array(ps_out, pi_out)


class CtrlForWhileContinue(Cell):
    def __init__(self):
        super().__init__()
        self.add = P.Add()

    def construct(self, x):
        out = x
        for _ in range(5):
            out = self.add(out, x)
        while x > 1:
            x -= 1
            out = self.add(out, x)
            if x < 3:
                continue
        return out


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_control_flow_for_while_continue_in_while():
    """
    Feature: PIJit
    Description: create a net, with continue in while, for by while
    Expectation: No exception.
    """
    context.set_context(mode=context.GRAPH_MODE)
    ps_net = CtrlForWhileContinue()
    jit(function=CtrlForWhileContinue.construct, capture_mode="ast")(ps_net, Tensor([5], ms.int32))
    ps_out = ps_net(Tensor([5], ms.int32))
    context.set_context(mode=context.PYNATIVE_MODE)
    pi_net = CtrlForWhileContinue()
    jit(function=CtrlForWhileContinue.construct, capture_mode="bytecode")(pi_net, Tensor([5], ms.int32))
    pi_out = pi_net(Tensor([5], ms.int32))
    match_array(ps_out, pi_out)


class CtrlForWhileContinueP(Cell):
    def __init__(self, t):
        super().__init__()
        self.add = P.Add()
        self.param = Parameter(t, name="p", requires_grad=False)

    def construct(self, x):
        for _ in range(3):
            self.param += 2
        while x < 5:
            self.param += 1
            x += 1
            if self.param > 2:
                continue
            x = self.add(x, self.param)
        return x


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_control_flow_for_while_continue_in_while_param():
    """
    Feature: PIJit
    Description: create a net, with continue in while, for by while
    Expectation: No exception.
    """
    t = -4
    context.set_context(mode=context.GRAPH_MODE)
    ps_net = CtrlForWhileContinueP(t)
    jit(function=CtrlForWhileContinueP.construct, capture_mode="ast")(ps_net, Tensor([1], ms.int32))
    ps_out = ps_net(Tensor([1], ms.int32))
    context.set_context(mode=context.PYNATIVE_MODE)
    pi_net = CtrlForWhileContinueP(t)
    jit(function=CtrlForWhileContinueP.construct, capture_mode="bytecode")(pi_net, Tensor([1], ms.int32))
    pi_out = pi_net(Tensor([1], ms.int32))
    match_array(ps_out, pi_out)


class CtrlForWhileContinueN(Cell):
    def __init__(self):
        super().__init__()
        self.add = P.Add()

    def construct(self, x):
        out = x
        for _ in range(3):
            out = self.add(out, x)
        while x < 5:
            x += 1
            if x > 1:
                continue
            out = self.add(out, x)
        return x


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_control_flow_for_while_continue_in_while_no():
    """
    Feature: PIJit
    Description: create a net, with continue in while, for by while
    Expectation: No exception.
    """
    context.set_context(mode=context.GRAPH_MODE)
    ps_net = CtrlForWhileContinueN()
    jit(function=CtrlForWhileContinueN.construct, capture_mode="ast")(ps_net, Tensor([-3], ms.int32))
    ps_out = ps_net(Tensor([-3], ms.int32))
    context.set_context(mode=context.PYNATIVE_MODE)
    pi_net = CtrlForWhileContinueN()
    jit(function=CtrlForWhileContinueN.construct, capture_mode="bytecode")(pi_net, Tensor([-3], ms.int32))
    pi_out = pi_net(Tensor([-3], ms.int32))
    match_array(ps_out, pi_out)
