from mindspore.nn import Cell
from mindspore.common import dtype as ms
from mindspore import Tensor
from mindspore.ops import operations as P
from mindspore import context, jit
from mindspore.common.parameter import Parameter
from ..share.utils import match_array
from tests.mark_utils import arg_mark


# PIJit modes must receive independent inputs for constructs with in-place assignments.
class CtrlForReturnWhileX(Cell):
    def __init__(self):
        super().__init__()
        self.add = P.Add()

    def construct(self, x):
        out = x.copy()
        for _ in range(3):
            x -= 1
            if x < 5:
                return out
            out = self.add(out, x)
        while x > 1:
            out = self.add(out, x)
            x -= 1
        return out


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_control_flow_for_while_return_in_for_x():
    """
    Feature: PIJit
    Description: create a net, return in for, for by while
    Expectation: No exception.
    """
    context.set_context(mode=context.GRAPH_MODE)
    ps_net = CtrlForReturnWhileX()
    jit(function=CtrlForReturnWhileX.construct, capture_mode="ast")(ps_net, Tensor([7], ms.int32))
    ps_out = ps_net(Tensor([7], ms.int32))
    context.set_context(mode=context.PYNATIVE_MODE)
    pi_net = CtrlForReturnWhileX()
    jit(function=CtrlForReturnWhileX.construct, capture_mode="bytecode")(pi_net, Tensor([7], ms.int32))
    pi_out = pi_net(Tensor([7], ms.int32))
    match_array(ps_out, pi_out)


class CtrlForReturnWhile(Cell):
    def __init__(self):
        super().__init__()
        self.add = P.Add()

    def construct(self, x):
        out = x
        for i in range(5):
            out = self.add(out, x)
            if i > 2:
                return out
        while x > 1:
            x -= 1
            out = self.add(out, x)
        return out


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_control_flow_for_while_return_in_for():
    """
    Feature: PIJit
    Description: create a net, return in for, for by while
    Expectation: No exception.
    """
    context.set_context(mode=context.GRAPH_MODE)
    ps_net = CtrlForReturnWhile()
    jit(function=CtrlForReturnWhile.construct, capture_mode="ast")(ps_net, Tensor([3], ms.int32))
    ps_out = ps_net(Tensor([3], ms.int32))
    context.set_context(mode=context.PYNATIVE_MODE)
    pi_net = CtrlForReturnWhile()
    jit(function=CtrlForReturnWhile.construct, capture_mode="bytecode")(pi_net, Tensor([3], ms.int32))
    pi_out = pi_net(Tensor([3], ms.int32))
    match_array(ps_out, pi_out)


class CtrlForWhileReturnOne(Cell):
    def __init__(self, tensor):
        super().__init__()
        self.param = Parameter(tensor, name="p", requires_grad=False)

    def construct(self, x):
        for _ in range(3):
            self.param += 2
            x += 1
            if x > 1:
                return x
        while x < 5:
            x = x + 1
            self.param += 1
        return x


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_control_flow_while_for_param_return_in_for():
    """
    Feature: PIJit
    Description: create a net, return in for, for by while
    Expectation: No exception.
    """
    t = 2
    context.set_context(mode=context.GRAPH_MODE)
    ps_net = CtrlForWhileReturnOne(t)
    jit(function=CtrlForWhileReturnOne.construct, capture_mode="ast")(ps_net, Tensor([-2], ms.int32))
    ps_out = ps_net(Tensor([-2], ms.int32))
    context.set_context(mode=context.PYNATIVE_MODE)
    pi_net = CtrlForWhileReturnOne(t)
    jit(function=CtrlForWhileReturnOne.construct, capture_mode="bytecode")(pi_net, Tensor([-2], ms.int32))
    pi_out = pi_net(Tensor([-2], ms.int32))
    match_array(ps_out, pi_out)


class CtrlForWhileReturnAdd(Cell):
    def __init__(self):
        super().__init__()
        self.add = P.Add()

    def construct(self, x):
        out = x
        for _ in range(3):
            out = self.add(out, x)
            x += 1
            if x > 1:
                return out
        while x < 5:
            x += 1
            out = self.add(out, x)
        return out


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_control_flow_for_by_while_return_no_param():
    """
    Feature: PIJit
    Description: create a net, return in for, for by while
    Expectation: No exception.
    """
    context.set_context(mode=context.GRAPH_MODE)
    ps_net = CtrlForWhileReturnAdd()
    jit(function=CtrlForWhileReturnAdd.construct, capture_mode="ast")(ps_net, Tensor([-2], ms.int32))
    ps_out = ps_net(Tensor([-2], ms.int32))
    context.set_context(mode=context.PYNATIVE_MODE)
    pi_net = CtrlForWhileReturnAdd()
    jit(function=CtrlForWhileReturnAdd.construct, capture_mode="bytecode")(pi_net, Tensor([-2], ms.int32))
    pi_out = pi_net(Tensor([-2], ms.int32))
    match_array(ps_out, pi_out)


class CtrlForWhileReturnX(Cell):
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
                return out
            out = self.add(out, x)
        return out


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_control_flow_for_by_while_return_in_while_x():
    """
    Feature: PIJit
    Description: create a net, return in while, for by while
    Expectation: No exception.
    """
    context.set_context(mode=context.GRAPH_MODE)
    ps_net = CtrlForWhileReturnX()
    jit(function=CtrlForWhileReturnX.construct, capture_mode="ast")(ps_net, Tensor([3], ms.int32))
    ps_out = ps_net(Tensor([3], ms.int32))
    context.set_context(mode=context.PYNATIVE_MODE)
    pi_net = CtrlForWhileReturnX()
    jit(function=CtrlForWhileReturnX.construct, capture_mode="bytecode")(pi_net, Tensor([3], ms.int32))
    pi_out = pi_net(Tensor([3], ms.int32))
    match_array(ps_out, pi_out)


class CtrlForWhileReturn(Cell):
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
                return out
        return out


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_control_flow_for_while_return_in_while():
    """
    Feature: PIJit
    Description: create a net, return in while, for by while
    Expectation: No exception.
    """
    context.set_context(mode=context.GRAPH_MODE)
    ps_net = CtrlForWhileReturn()
    jit(function=CtrlForWhileReturn.construct, capture_mode="ast")(ps_net, Tensor([5], ms.int32))
    ps_out = ps_net(Tensor([5], ms.int32))
    context.set_context(mode=context.PYNATIVE_MODE)
    pi_net = CtrlForWhileReturn()
    jit(function=CtrlForWhileReturn.construct, capture_mode="bytecode")(pi_net, Tensor([5], ms.int32))
    pi_out = pi_net(Tensor([5], ms.int32))
    match_array(ps_out, pi_out)


class CtrlForWhileReturnP(Cell):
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
                return x
            x = self.add(x, self.param)
        return x


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_control_flow_for_while_return_in_while_param():
    """
    Feature: PIJit
    Description: create a net, return in while, for by while
    Expectation: No exception.
    """
    t = -4
    context.set_context(mode=context.GRAPH_MODE)
    ps_net = CtrlForWhileReturnP(t)
    jit(function=CtrlForWhileReturnP.construct, capture_mode="ast")(ps_net, Tensor([1], ms.int32))
    ps_out = ps_net(Tensor([1], ms.int32))
    context.set_context(mode=context.PYNATIVE_MODE)
    pi_net = CtrlForWhileReturnP(t)
    jit(function=CtrlForWhileReturnP.construct, capture_mode="bytecode")(pi_net, Tensor([1], ms.int32))
    pi_out = pi_net(Tensor([1], ms.int32))
    match_array(ps_out, pi_out)


class CtrlForWhileReturnN(Cell):
    def __init__(self):
        super().__init__()
        self.add = P.Add()

    def construct(self, x):
        out = x
        for _ in range(3):
            out = self.add(out, x)
        while x < 5:
            out = self.add(out, x)
            if x > 1:
                return x
            x += 1
        return x


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_control_flow_for_while_return_in_while_no():
    """
    Feature: PIJit
    Description: create a net, return in while, for by while
    Expectation: No exception.
    """
    context.set_context(mode=context.GRAPH_MODE)
    ps_net = CtrlForWhileReturnN()
    jit(function=CtrlForWhileReturnN.construct, capture_mode="ast")(ps_net, Tensor([-3], ms.int32))
    ps_out = ps_net(Tensor([-3], ms.int32))
    context.set_context(mode=context.PYNATIVE_MODE)
    pi_net = CtrlForWhileReturnN()
    jit(function=CtrlForWhileReturnN.construct, capture_mode="bytecode")(pi_net, Tensor([-3], ms.int32))
    pi_out = pi_net(Tensor([-3], ms.int32))
    match_array(ps_out, pi_out)
