"""Check random sampling with a reproducible seed."""

import os
import time
import random
import argparse
import torch
import torch_npu

from torch_npu.testing.testcase import TestCase
import numpy as np


def seed_all(seed=1234):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

    torch_npu.npu.manual_seed_all(seed)
    torch_npu.npu.manual_seed(seed)


class TestMultinomial(TestCase):
    """Check sampling indices from weighted categories."""

    def test_api_completeness(self):
        """
        Feature: TestMultinomial.
        Description: Exercise the configured operator shapes, dtypes and arguments.
        Expectation: Calls complete and the output shapes and values satisfy the assertions.
        """
        x = torch.tensor([[0, 10, 3, 0], [0, 10, 3, 0]], dtype=torch.float32, device="npu")
        num_samples = 2
        y = torch.multinomial(x, num_samples)

        x = torch.tensor([[0, 10, 3, 0], [0, 10, 3, 0]], dtype=torch.bfloat16, device="npu")
        num_samples = 3
        g = torch.Generator(device='cuda')
        default_seed = 67280421310721
        assert g.initial_seed() == default_seed
        default_sample = torch.multinomial(x, num_samples, replacement=True, generator=g)
        g.manual_seed(default_seed)
        seeded_sample = torch.multinomial(x, num_samples, replacement=True, generator=g)
        assert torch.equal(default_sample, seeded_sample)

        # The original 910B reference used the old generator's initial seed and offset of zero.
        g.manual_seed(0)
        y = torch.multinomial(x, num_samples, replacement=True, generator=g)
        print("multinomial: ", y)

        # The same seed yields different sampling streams on Ascend 950 and 910B.
        if torch_npu.npu.get_device_name(0).startswith("Ascend950"):
            assert torch.equal(default_sample, torch.tensor([[1, 1, 2], [1, 1, 2]], device="npu"))
            benchmark = torch.tensor([[1, 1, 1], [1, 2, 1]], device="npu")
        else:
            benchmark = torch.tensor([[1, 2, 1], [1, 2, 1]], device="npu")
        assert torch.equal(y, benchmark)

        # Restoring an explicit generator must replay its own sampling stream.
        g.manual_seed(42)
        state = g.get_state()
        sample = torch.multinomial(x, num_samples, replacement=True, generator=g)
        g.set_state(state)
        replay = torch.multinomial(x, num_samples, replacement=True, generator=g)
        assert torch.equal(sample, replay)


class TestNormal(TestCase):
    """Check normal sampling with scalar and tensor parameters."""

    def test_api_completeness(self):
        """
        Feature: TestNormal.
        Description: Exercise the configured operator shapes, dtypes and arguments.
        Expectation: Calls complete and the output shapes and values satisfy the assertions.
        """
        mean = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device="npu")
        std = 1.0
        y = torch.normal(mean, std)

        mean = 1.0
        std = 2.0
        size = (2, 4)
        y = torch.normal(mean, std, size)
        print("normal: ", y)

        if torch_npu.npu.get_device_name(0).startswith("Ascend950"):
            benchmark = torch.tensor([[0.5979555, 0.3577770, 1.3823491, -0.41172302],
                                      [0.06836271, -1.6413281, 3.9176791, -0.40798223]], device="npu")
        else:
            benchmark = torch.tensor([[3.4507775, -3.8067923, -0.3221755, 0.21491957],
                                      [-1.6801004, 0.40053993, 0.63404095, -0.05613673]], device="npu")

        assert torch.allclose(y, benchmark, rtol=1e-3, atol=1e-5)


class TestRandlike(TestCase):
    """Check uniform sampling with the shape of an input tensor."""

    def test_api_completeness(self):
        """
        Feature: TestRandlike.
        Description: Exercise the configured operator shapes, dtypes and arguments.
        Expectation: Calls complete and the output shapes and values satisfy the assertions.
        """
        x = torch.tensor([[2, 3, 4], [1, 2, 3]], dtype=torch.bfloat16, device="npu")
        y = torch.rand_like(x)

        x = torch.tensor([[2, 3, 4], [1, 2, 3]], dtype=torch.bfloat16, device="npu")
        dtype = torch.float32
        y = torch.rand_like(x, dtype=dtype)

        assert y.shape == x.shape


class TestRandn(TestCase):
    """Check standard normal sampling for a requested shape."""

    def test_api_completeness(self):
        """
        Feature: TestRandn.
        Description: Exercise the configured operator shapes, dtypes and arguments.
        Expectation: Calls complete and the output shapes and values satisfy the assertions.
        """
        size = 4
        y = torch.randn(size, generator=None, layout=None, device=None, requires_grad=False, pin_memory=False)

        size = (2, 3)
        y = torch.randn(size, dtype=torch.bfloat16)
        assert y.shape == (2, 3)

    def test_performance(self, backend):

        """
        Feature: TestRandn.
        Description: Measure the configured forward, backward or memory benchmark cases.
        Expectation: The measured results satisfy the performance bounds asserted in this case.
        """
        repeat_times = 100

        size = (2, 3)

        # forward
        y = torch.randn(size, dtype=torch.bfloat16, requires_grad=True)

        start_time = time.time()
        for _ in range(repeat_times):
            y = torch.randn(size, dtype=torch.bfloat16, requires_grad=True)
            print(y)

        cost_time = time.time() - start_time
        print(f"repeat {repeat_times} times cost time {cost_time}s")

        # not support for torch
        if backend == "torch":
            if not os.path.exists(".tmp"):
                os.mkdir(".tmp")
            torch.save(cost_time, ".tmp/cost_time.pt")

        elif backend == "mindspore":
            pt_cost_time = 0.15727
            if cost_time > pt_cost_time / 0.3:
                raise ValueError(f"Expect ms cost time <= (pt cost time / 0.3), but got "
                                 f"ms cost time {cost_time}, and pt cost time {pt_cost_time}.")


if __name__ == "__main__":
    print(f"PYTHONPATH is:\n{os.getenv('PYTHONPATH')}")
    seed_all(1921)

    parser = argparse.ArgumentParser()
    parser.add_argument('--test_mode', type=str, choices=['completeness', 'precision', 'performance'],
                        help="test mode")
    parser.add_argument('--backend', type=str, choices=['torch', 'mindspore'],
                        help="backend")

    args, _ = parser.parse_known_args()

    if args.test_mode == 'completeness':
        TestMultinomial().test_api_completeness()
        TestNormal().test_api_completeness()
        TestRandlike().test_api_completeness()
        TestRandn().test_api_completeness()

    elif args.test_mode == 'performance':
        TestRandn().test_performance(args.backend)
