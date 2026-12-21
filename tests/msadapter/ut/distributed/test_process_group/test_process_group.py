"""Validate the MSAdapter process-group compatibility API."""

import os
import time
from types import SimpleNamespace

import pytest

from mindspore.msadapter.distributed.c10d.process_group import (
    BackendType,
    ProcessGroup,
    backend_type_to_string,
    str_to_backend_type,
)

script_list = ('run_process_group_gloo.py', 'run_vllm_process_group_gloo.py')


@pytest.mark.parametrize(
    "backend_type,backend_name",
    [
        (ProcessGroup.BackendType.UNDEFINED, "undefined"),
        (ProcessGroup.BackendType.GLOO, "gloo"),
        (ProcessGroup.BackendType.NCCL, "nccl"),
        (ProcessGroup.BackendType.XCCL, "xccl"),
        (ProcessGroup.BackendType.UCC, "ucc"),
        (ProcessGroup.BackendType.MPI, "mpi"),
        (ProcessGroup.BackendType.CUSTOM, "custom"),
    ],
)
def test_process_group_set_default_backend(backend_type, backend_name):
    """The default backend accepts all PyTorch-compatible backend enum values."""
    store = SimpleNamespace(prefix_="test/")
    process_group = ProcessGroup(store, rank=0, size=1)

    process_group._set_default_backend(backend_type)  # pylint: disable=protected-access

    assert process_group.get_backend_name() == backend_name


def test_process_group_set_default_backend_rejects_invalid_value():
    """Reject values outside the ProcessGroup.BackendType enum."""
    store = SimpleNamespace(prefix_="test/")
    process_group = ProcessGroup(store, rank=0, size=1)

    with pytest.raises(TypeError, match="ProcessGroup.BackendType"):
        process_group._set_default_backend("gloo")  # pylint: disable=protected-access


def test_process_group_backend_type_values_match_pytorch():
    """Keep backend type values aligned with torch.distributed.ProcessGroup."""
    expected_values = {
        "UNDEFINED": 0,
        "GLOO": 1,
        "NCCL": 2,
        "UCC": 3,
        "MPI": 4,
        "XCCL": 5,
        "CUSTOM": 6,
    }
    actual_values = {name: backend.value for name, backend in ProcessGroup.BackendType.__members__.items()}
    assert actual_values == expected_values
    assert {name: backend.value for name, backend in BackendType.__members__.items()} == expected_values


def test_backend_type_xccl_conversion():
    """Convert the PyTorch XCCL backend name and enum consistently."""
    assert str_to_backend_type("xccl") is BackendType.XCCL
    assert backend_type_to_string(BackendType.XCCL) == "xccl"


@pytest.mark.env_onecard
def test_process_group():
    """
    Feature: process group.
    Description: Run the process-group compatibility scripts for the configured backends.
    Expectation: Each script completes its checks and exits successfully.
    """
    log_file = "test_process_group.log"
    for script in script_list:
        cmd = (
            f"python {script} "
            f"--test_mode=completeness "
            f"> {log_file} 2>&1"
        )
        print(f"\nrun cmd is:\n{cmd}")
        ret = os.system(cmd)
        if ret != 0:
            os.system(f"cat {log_file}")
            raise RuntimeError("run test script failed, please check log")
        time.sleep(1)
