"""MSAdapter compatibility checks for the ``other`` operator group."""
import os
import argparse

import torch

from torch_npu.testing.testcase import TestCase

from torch.testing._internal.common_utils import seed_all


class TestCumsum(TestCase):
    """API compatibility checks for ``torch.cumsum``."""

    def test_api_completeness(self):
        """
        Feature: TestCumsum.
        Description: Exercise the configured operator shapes, dtypes and arguments.
        Expectation: Calls complete and the output shapes and values satisfy the assertions.
        """
        x = torch.randn(10)
        y = torch.cumsum(x, 0)

        x = torch.randn(2, 3)
        y = torch.cumsum(x, 1, dtype=torch.float32)

        x = torch.tensor([[3, 4, 6, 10], [1, 6, 7, 9], [4, 3, 8, 7], [1, 3, 7, 9]])
        y = torch.cumsum(x, 1, dtype=torch.bfloat16)

        print("cumsum: ", y)
        benchmark = torch.tensor([[3., 7., 13., 23.],
                                  [1., 7., 14., 23.],
                                  [4., 7., 15., 22.],
                                  [1., 4., 11., 20.]], dtype=torch.bfloat16)
        assert torch.equal(y, benchmark)


class TestTril(TestCase):
    """API compatibility checks for ``torch.tril``."""

    def test_api_completeness(self):
        """
        Feature: TestTril.
        Description: Exercise the configured operator shapes, dtypes and arguments.
        Expectation: Calls complete and the output shapes and values satisfy the assertions.
        """
        x = torch.randn(3, 3)
        y = torch.tril(x)

        x = torch.arange(16).reshape((4, 4))
        y = torch.tril(x, diagonal=1)
        print("tril: ", y)

        benchmark = torch.tensor([[0, 1, 0, 0],
                                  [4, 5, 6, 0],
                                  [8, 9, 10, 11],
                                  [12, 13, 14, 15]], device=y.device)
        assert torch.equal(y, benchmark)


class TestHistc(TestCase):
    """API compatibility checks for ``torch.histc``."""

    def test_api_completeness(self):
        """
        Feature: TestHistc.
        Description: Exercise the configured operator shapes, dtypes and arguments.
        Expectation: Calls complete and the output shapes and values satisfy the assertions.
        """
        x = torch.tensor([1., 2, 1], dtype=torch.float32)
        bins = 4
        y = torch.histc(x, bins=bins, min=0, max=3)
        print("histc: ", y)

        benchmark = torch.tensor([0., 2., 1., 0.], dtype=torch.float32)
        assert torch.equal(y, benchmark)


class TestTriu(TestCase):
    """API compatibility checks for ``torch.triu``."""

    def test_api_completeness(self):
        """
        Feature: TestTriu.
        Description: Exercise the configured operator shapes, dtypes and arguments.
        Expectation: Calls complete and the output shapes and values satisfy the assertions.
        """
        x = torch.randn(3, 3)
        y = torch.triu(x)

        x = torch.arange(16).reshape((4, 4))
        y = torch.triu(x, diagonal=1)
        print("triu: ", y)

        benchmark = torch.tensor([[0, 1, 2, 3],
                                  [0, 0, 6, 7],
                                  [0, 0, 0, 11],
                                  [0, 0, 0, 0]], device=y.device)
        assert torch.equal(y, benchmark)


class TestDiff(TestCase):
    """API compatibility checks for ``torch.diff``."""

    def test_api_completeness(self):
        """
        Feature: TestDiff.
        Description: Exercise torch.diff across n/dim/prepend/append and supported dtypes.
        Expectation: Results match fixed reference values.
        """
        # This subprocess maps ``torch`` to MSAdapter, so reference values are fixed
        # here instead of being recomputed by the implementation under test.
        # HF transformers masking_utils.find_packed_sequence_indices uses this exact form.
        position_ids = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 0]], dtype=torch.int64)
        y = torch.diff(position_ids, n=1, dim=-1, prepend=position_ids[:, :1])
        benchmark = torch.tensor([[0, 1, 1, 1], [0, 1, 1, -2]], dtype=torch.int64)
        assert torch.equal(y, benchmark)

        # Instance method matches the module-level API.
        assert torch.equal(
            position_ids.diff(n=1, dim=-1, prepend=position_ids[:, :1]), benchmark)

        # Default arguments, append, higher order and dim.
        a = torch.tensor([1, 3, 2])
        assert torch.equal(torch.diff(a), torch.tensor([2, -1]))
        assert torch.equal(
            torch.diff(a, append=torch.tensor([4, 5])), torch.tensor([2, -1, 2, 1]))
        assert torch.equal(
            torch.diff(torch.tensor([1, 3, 6, 10]), n=2), torch.tensor([1, 1]))
        c = torch.tensor([[1, 2, 3], [3, 4, 5]])
        assert torch.equal(torch.diff(c, dim=0), torch.tensor([[2, 2, 2]]))

        # n == 0 returns a copy and ignores prepend/append.
        assert torch.equal(torch.diff(a, n=0), a)

        # prepend/append participate in dtype promotion.
        promoted = torch.diff(
            torch.tensor([1, 2]), prepend=torch.tensor([0.5], dtype=torch.float32))
        assert promoted.dtype == torch.float32
        assert torch.equal(promoted, torch.tensor([0.5, 1.0]))

        mixed_float = torch.diff(
            torch.tensor([1, 2], dtype=torch.int32),
            prepend=torch.tensor([0], dtype=torch.float16))
        assert mixed_float.dtype == torch.float16
        assert torch.equal(mixed_float, torch.tensor([1.0, 1.0], dtype=torch.float16))

        half_to_float = torch.diff(
            torch.tensor([1, 2], dtype=torch.float16),
            prepend=torch.tensor([0], dtype=torch.bfloat16))
        assert half_to_float.dtype == torch.float32
        assert torch.equal(half_to_float, torch.tensor([1.0, 1.0], dtype=torch.float32))

        mixed_uint = torch.diff(
            torch.tensor([1, 2], dtype=torch.int8),
            prepend=torch.tensor([255], dtype=torch.uint8))
        assert mixed_uint.dtype == torch.int16
        assert torch.equal(mixed_uint, torch.tensor([-254, 1], dtype=torch.int16))

        # Bool input uses logical xor.
        assert torch.equal(
            torch.diff(torch.tensor([True, False, True])), torch.tensor([True, True]))

        # Invalid orders and dimensions fail with the expected exception classes.
        self.assertRaises(RuntimeError, torch.diff, a, -1)
        self.assertRaises(IndexError, torch.diff, a, 1, 2)

        # n == 0 preserves the input values and skips dim validation when no
        # prepend/append is supplied; supplied shapes are still validated.
        assert torch.equal(torch.diff(a, n=0, dim=5), a)
        assert torch.equal(
            torch.diff(a, n=0, prepend=torch.tensor([0]), append=torch.tensor([9])), a)
        self.assertRaises(
            RuntimeError, torch.diff, torch.tensor([[1, 2], [3, 4]]), 0, -1,
            torch.tensor([0]))
        self.assertRaises(
            IndexError, torch.diff, torch.tensor([[1, 2], [3, 4]]), 0, 5,
            torch.tensor([[0, 0]]))

        # Integer scalar tensors are accepted for n and dim like Python ints.
        assert torch.equal(
            torch.diff(a, n=torch.tensor(2), dim=torch.tensor(0)), torch.tensor([-3]))

        # Invalid argument types fail before the operator computes a result.
        self.assertRaises(TypeError, torch.diff, a, n=1.5)
        self.assertRaises(TypeError, torch.diff, a, 1, 1.0)
        self.assertRaises(TypeError, torch.diff, a, n=True)
        self.assertRaises(TypeError, torch.diff, a, 1, True)
        self.assertRaises(TypeError, torch.diff, a, n=torch.tensor(True))
        self.assertRaises(TypeError, torch.diff, [1, 2, 3])
        self.assertRaises(TypeError, torch.diff, a, prepend=[0])
        self.assertRaises(TypeError, torch.diff, a, append=[0])

        # Module-level out follows Torch; Tensor.diff does not accept out.
        out = torch.empty(2, dtype=torch.int64, device=a.device)
        returned = torch.diff(a, out=out)
        assert returned is out
        assert torch.equal(out, torch.tensor([2, -1]))
        out_with_wrong_shape = torch.empty(5, dtype=torch.int64, device=a.device)
        returned = torch.diff(a, out=out_with_wrong_shape)
        assert returned is out_with_wrong_shape
        assert torch.equal(out_with_wrong_shape, torch.tensor([2, -1]))
        self.assertRaises(TypeError, torch.diff, a, out=[0, 0])
        self.assertRaises(TypeError, a.diff, out=torch.empty(2, device=a.device))

        # n > 0 out allows Torch safe casts from the result dtype.
        cast_out = torch.empty(2, dtype=torch.float32, device=a.device)
        returned = torch.diff(a, out=cast_out)
        assert returned is cast_out
        assert cast_out.dtype == torch.float32
        assert torch.equal(cast_out, torch.tensor([2.0, -1.0]))
        self.assertRaises(RuntimeError, torch.diff, a, out=torch.empty(2, dtype=torch.bool, device=a.device))
        self.assertRaises(
            RuntimeError, torch.diff, torch.tensor([1.0, 3.0, 2.0]),
            out=torch.empty(2, dtype=torch.int64, device=a.device))

        # n == 0 out requires an exact dtype match, unlike n > 0.
        zero_out = torch.empty(3, dtype=torch.int64, device=a.device)
        returned = torch.diff(a, n=0, out=zero_out)
        assert returned is zero_out
        assert torch.equal(zero_out, a)
        self.assertRaises(
            RuntimeError, torch.diff, a, n=0, out=torch.empty(3, dtype=torch.float32, device=a.device))

        self.assertRaises(TypeError, torch.diff, a, dim=5, prepend=[0])
        self.assertRaises(RuntimeError, torch.diff, torch.tensor(5))
        self.assertRaises(RuntimeError, torch.diff, torch.tensor(5), n=-1)
        self.assertRaises(TypeError, torch.diff, torch.tensor(5), dim=1.0)
        self.assertRaises(RuntimeError, torch.diff, a, n=-1, dim=5)

        # prepend/append dimensionality and shape validation.
        mat = torch.tensor([[1, 2], [3, 4]])
        self.assertRaises(RuntimeError, torch.diff, mat, prepend=torch.tensor([0]))
        self.assertRaises(
            RuntimeError, torch.diff, mat, prepend=torch.tensor([[9], [9], [9]]))

        # 2-D prepend/append, both sides, negative dims and higher order.
        assert torch.equal(
            torch.diff(mat, dim=0, prepend=torch.tensor([[0, 0]])),
            torch.tensor([[1, 2], [2, 2]]))
        assert torch.equal(
            torch.diff(mat, dim=-1, append=torch.tensor([[7], [8]])),
            torch.tensor([[1, 5], [1, 4]]))
        assert torch.equal(
            torch.diff(torch.tensor([[2, 4], [3, 8]]), dim=-1,
                       prepend=torch.tensor([[0], [0]]),
                       append=torch.tensor([[0], [0]])),
            torch.tensor([[2, 2, -4], [3, 5, -8]]))
        assert torch.equal(torch.diff(mat, dim=-2), torch.tensor([[2, 2]]))

        # Empty / over-length inputs produce empty results instead of raising.
        assert torch.diff(torch.tensor([1, 2]), n=5).numel() == 0
        assert torch.diff(torch.tensor([], dtype=torch.int64)).numel() == 0
        assert torch.diff(
            torch.tensor([], dtype=torch.int64), prepend=torch.tensor([0])).numel() == 0

        # Integer wrapping and additional numeric dtypes.
        assert torch.equal(
            torch.diff(torch.tensor([1, 3, 2], dtype=torch.uint8)),
            torch.tensor([2, 255], dtype=torch.uint8))
        assert torch.equal(
            torch.diff(torch.tensor([1, -128, 2], dtype=torch.int8)),
            torch.tensor([127, -126], dtype=torch.int8))
        assert torch.equal(
            torch.diff(torch.tensor([1, 4], dtype=torch.int32)),
            torch.tensor([3], dtype=torch.int32))
        assert torch.equal(
            torch.diff(torch.tensor([1.0, 3.0], dtype=torch.float16)),
            torch.tensor([2.0], dtype=torch.float16))

        print("diff: ", y)

    def test_out_autograd_semantics(self):
        """
        Feature: TestDiff out autograd restrictions.
        Description: Check requires_grad, no_grad, prepend/append gradients and n == 0 out behavior.
        Expectation: Behavior matches PyTorch.
        """
        # Exercise Ascend backward with inputs, output buffers and references on the same device.
        device = "npu"
        x = torch.tensor([1., 3., 2.], requires_grad=True, device=device)
        self.assertRaises(RuntimeError, torch.diff, x, out=torch.empty(2, device=device))
        with torch.no_grad():
            out = torch.empty(2, device=device)
            result = torch.diff(x, out=out)
            assert result is out
            assert torch.equal(out, torch.tensor([2., -1.], device=device))

        prepend = torch.tensor([0.], requires_grad=True, device=device)
        self.assertRaises(
            RuntimeError, torch.diff, torch.tensor([1., 3., 2.], device=device),
            prepend=prepend, out=torch.empty(3, device=device))
        append = torch.tensor([4.], requires_grad=True, device=device)
        self.assertRaises(
            RuntimeError, torch.diff, torch.tensor([1., 3., 2.], device=device),
            append=append, out=torch.empty(3, device=device))

        x = torch.tensor([1., 3., 2.], requires_grad=True, device=device)
        prepend = torch.tensor([0.], requires_grad=True, device=device)
        torch.diff(x, prepend=prepend).sum().backward()
        assert torch.equal(x.grad, torch.tensor([0., 0., 1.], device=device))
        assert torch.equal(prepend.grad, torch.tensor([-1.], device=device))

        x = torch.tensor([1., 3., 2.], requires_grad=True, device=device)
        append = torch.tensor([5.], requires_grad=True, device=device)
        torch.diff(x, append=append).sum().backward()
        assert torch.equal(x.grad, torch.tensor([-1., 0., 0.], device=device))
        assert torch.equal(append.grad, torch.tensor([1.], device=device))

        # n == 0 out uses copy_ semantics instead of rejecting autograd.
        x = torch.tensor([1., 3., 2.], requires_grad=True, device=device)
        out = torch.empty(3, device=device)
        result = torch.diff(x, n=0, out=out)
        assert result is out
        assert result.requires_grad
        result.sum().backward()
        assert torch.equal(x.grad, torch.tensor([1., 1., 1.], device=device))


if __name__ == "__main__":
    print(f"PYTHONPATH is:\n{os.getenv('PYTHONPATH')}")
    seed_all(1921)

    parser = argparse.ArgumentParser()
    parser.add_argument('--test_mode', type=str, choices=['completeness', 'precision', 'performance'],
                        help="test mode")
    args, _ = parser.parse_known_args()

    if args.test_mode == 'completeness':
        TestCumsum().test_api_completeness()
        TestTril().test_api_completeness()
        TestHistc().test_api_completeness()
        TestTriu().test_api_completeness()
        TestDiff().test_api_completeness()
        TestDiff().test_out_autograd_semantics()
