"""Device and dtype conversion cases for nn.Module.to."""
import os

import torch
import torch.nn as nn

from torch_npu.testing.testcase import TestCase


class TestModuleTo(TestCase):
    """Exercise the supported nn.Module.to call forms."""

    def test_api_completeness(self):
        """
        Feature: nn.Module.to.
        Description: Exercise the supported device and dtype call forms on CPU and npu.
        Expectation: device and dtype are applied as requested and parameters stay in place.
        """
        # to(device): parameters and buffers move, Parameter identity is preserved.
        model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4)).cpu()
        param_ids = [id(param) for param in model.parameters()]
        model.to('npu')
        assert [id(param) for param in model.parameters()] == param_ids
        for param in model.parameters():
            assert param.device.type == 'npu'
        for buf in model.buffers():
            assert buf.device.type == 'npu'

        model.to('cpu')
        for param in model.parameters():
            assert param.device.type == 'cpu'
        for buf in model.buffers():
            assert buf.device.type == 'cpu'

        # to(device object)
        model = nn.Linear(4, 4).cpu()
        model.to(torch.device('npu'))
        for param in model.parameters():
            assert param.device.type == 'npu'

        # to(dtype) keeps the device unchanged.
        model = nn.Linear(4, 4).cpu()
        model.to(torch.float16)
        assert model.weight.dtype == torch.float16
        assert model.weight.device.type == 'cpu'

        # to(device, dtype)
        model = nn.Linear(4, 4).cpu()
        model.to('npu', torch.float16)
        assert model.weight.dtype == torch.float16
        assert model.weight.device.type == 'npu'

        # to(tensor)
        model = nn.Linear(4, 4).cpu()
        other = torch.empty(1, dtype=torch.float16).to('npu')
        model.to(other)
        assert model.weight.dtype == torch.float16
        assert model.weight.device.type == 'npu'

        # to(None, dtype) and to(None): None means the device is unspecified.
        model = nn.Linear(4, 4).cpu()
        model.to(None, torch.float16)
        assert model.weight.dtype == torch.float16
        assert model.weight.device.type == 'cpu'
        model.to(None)
        assert model.weight.device.type == 'cpu'

        # to(int): accelerator device index.
        model = nn.Linear(4, 4).cpu()
        model.to(0)
        for param in model.parameters():
            assert param.device.type == 'npu'

        # to(device=0): int device passed as a keyword argument.
        model = nn.Linear(4, 4).cpu()
        model.to(device=0)
        for param in model.parameters():
            assert param.device.type == 'npu'

        # to(device=0, dtype=...): int device and dtype through keyword arguments.
        model = nn.Linear(4, 4).cpu()
        model.to(device=0, dtype=torch.float16)
        assert model.weight.dtype == torch.float16
        assert model.weight.device.type == 'npu'

        # keyword arguments
        model = nn.Linear(4, 4).cpu()
        model.to(device='npu', dtype=torch.float16, non_blocking=False)
        assert model.weight.dtype == torch.float16
        assert model.weight.device.type == 'npu'

        # invalid arguments raise TypeError
        model = nn.Linear(4, 4).cpu()
        with self.assertRaises(TypeError):
            model.to(1.5)


if __name__ == "__main__":
    print(f"PYTHONPATH is:\n{os.getenv('PYTHONPATH')}")

    TestModuleTo().test_api_completeness()
