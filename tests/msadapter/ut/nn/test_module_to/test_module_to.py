"""Pytest entry for the nn.Module.to device/dtype conversion cases."""
import os
from pathlib import Path

import pytest


def init_env(mode='megatron'):
    """Select the MSAdapter frontend on PYTHONPATH for the test subprocess."""
    msadapter_path = Path.cwd().parents[3] / 'msadapter'
    msa_thirdparty_path = msadapter_path / 'msa_thirdparty'
    python_path_ori = os.getenv('PYTHONPATH').replace(msadapter_path.__str__(), '').replace(
        msa_thirdparty_path.__str__(), '')
    python_path_msadapter = f"{msadapter_path}:{msa_thirdparty_path}:{python_path_ori}"

    if mode == 'megatron':
        os.environ['PYTHONPATH'] = python_path_ori
    elif mode == 'mindspore':
        os.environ['PYTHONPATH'] = python_path_msadapter
    print('## PYTHONPATH: ', os.getenv('PYTHONPATH'))


class TestModuleTo:
    """Run the nn.Module.to conversion cases in a subprocess."""

    script_name = "run_module_to.py"

    @pytest.mark.usefixtures("msadapter_subprocess_env")
    @pytest.mark.env_onecard
    def test_api_completeness(self):
        """
        Feature: TestModuleTo.
        Description: Run the module device/dtype conversion cases through the configured test script.
        Expectation: The test script completes all checks and exits successfully.
        """
        init_env('mindspore')
        log_file = "test_module_to_completeness.log"
        cmd = (
            f"python {self.script_name}"
            f" > {log_file} 2>&1"
        )
        print(f"\nrun cmd is:\n{cmd}")
        ret = os.system(cmd)
        if ret != 0:
            os.system(f"cat {log_file}")
            raise RuntimeError("run test script failed, please check log")
