import os
import argparse
import unittest
import pytest
import torch


class TestIsTensor(unittest.TestCase):
    def test_api_completeness(self):
        """
        Feature: TestIsTensor.
        Description: Exercise the configured operator shapes, dtypes and arguments.
        Expectation: Calls complete and the output shapes and values satisfy the assertions.
        """
        a = torch.tensor([1, 2], dtype=torch.float32)
        assert torch.is_tensor(a)

        a = torch.ByteTensor([1, 2])
        assert torch.is_tensor(a)

        a = torch.BoolTensor([0, 1])
        assert torch.is_tensor(a)

class TestIsFloatingPoint(unittest.TestCase):
    def test_api_completeness(self):
        """
        Feature: TestIsFloatingPoint.
        Description: Exercise the configured operator shapes, dtypes and arguments.
        Expectation: Calls complete and the output shapes and values satisfy the assertions.
        """
        assert torch.is_floating_point(torch.tensor(1, dtype=torch.bfloat16))
        assert torch.is_floating_point(torch.tensor(1, dtype=torch.float16))
        assert torch.is_floating_point(torch.tensor(1, dtype=torch.float32))
        assert torch.is_floating_point(torch.tensor(1, dtype=torch.float64))
        assert not torch.is_floating_point(torch.tensor(1, dtype=torch.int32))

        with pytest.raises(TypeError):
            torch.is_floating_point(10.)
        with pytest.raises(TypeError):
            torch.is_floating_point(torch.float32)

class TestIsComplex(unittest.TestCase):
    def test_api_completeness(self):
        """
        Feature: TestIsComplex.
        Description: Exercise the configured operator shapes, dtypes and arguments.
        Expectation: Calls complete and the output shapes and values satisfy the assertions.
        """
        real = torch.tensor([1, 2], dtype=torch.float32)
        imag = torch.tensor([3, 4], dtype=torch.float32)
        z = torch.complex(real, imag)
        assert z.is_complex()
        assert torch.is_complex(z)
        assert not torch.is_complex(real)
        assert not torch.is_complex(imag)

        real = torch.tensor([1, 2], dtype=torch.float64)
        imag = torch.tensor([3, 4], dtype=torch.float64)
        z = torch.complex(real, imag)
        assert z.is_complex()
        assert torch.is_complex(z)

        with pytest.raises(TypeError):
            c = complex(2, 4)
            torch.is_complex(c)
        with pytest.raises(TypeError):
            torch.is_complex(10.)
        with pytest.raises(TypeError):
            torch.is_complex(torch.complex64)


class TestNewTensor(unittest.TestCase):
    def test_api_completeness(self):
        """
        Feature: TestNewTensor.
        Description: Exercise the configured operator shapes, dtypes and arguments.
        Expectation: Calls complete and the output shapes and values satisfy the assertions.
        """
        t = torch.tensor([1, 2], dtype=torch.float32)

        out1 = t.new_tensor([3, 4])
        assert out1.tolist() == [3.0, 4.0]
        assert out1.dtype == t.dtype

        out2 = t.new_tensor(5)
        assert out2.item() == 5.0
        assert out2.dtype == t.dtype

        t_int = torch.tensor([1, 2], dtype=torch.int32)
        out3 = t_int.new_tensor([6, 7])
        assert out3.tolist() == [6, 7]
        assert out3.dtype == t_int.dtype


if __name__ == "__main__":
    print(f"PYTHONPATH is:\n{os.getenv('PYTHONPATH')}")

    parser = argparse.ArgumentParser()
    parser.add_argument('--test_mode', type=str, choices=['completeness', 'performance', 'precision', 'outlier'],
                        help="test mode")
    args, _ = parser.parse_known_args()

    if args.test_mode == 'completeness':
        TestIsTensor().test_api_completeness()
        TestIsFloatingPoint().test_api_completeness()
        TestIsComplex().test_api_completeness()
        TestNewTensor().test_api_completeness()
