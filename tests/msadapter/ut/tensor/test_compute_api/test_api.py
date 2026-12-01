"""MSAdapter compatibility test wrappers."""
import os
import pytest
from tests.mark_utils import arg_mark
import time

script_list = ('run_abs_.py', 'run_addcdiv_.py', 'run_addcmul_.py', 'run_as_strided.py', 'run_lerp_.py',
               'run_masked_scatter_.py')


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.usefixtures("msadapter_subprocess_env")
def test_api_completeness():
    """
    Feature: api.
    Description: Run the API compatibility cases through the configured test script.
    Expectation: The test script completes all checks and exits successfully.
    """
    log_file = "test_api_completeness.log"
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
            raise RuntimeError('run test script failed, please check log')
        time.sleep(1)


@pytest.mark.env_onecard
def test_api_performance():
    """
    Feature: api.
    Description: Measure the configured forward, backward or memory benchmark cases.
    Expectation: The measured results satisfy the performance bounds asserted in this case.
    """
    log_file = "test_api_performance.log"
    for script in script_list:
        cmd = (
            f"python {script} "
            f"--test_mode=performance "
            f"> {log_file} 2>&1"
        )
        print(f"\nrun cmd is:\n{cmd}")
        ret = os.system(cmd)
        if ret != 0:
            os.system(f"cat {log_file}")
            raise RuntimeError('run test script failed, please check log')
        time.sleep(1)


@pytest.mark.env_onecard
def test_api_precision():
    """
    Feature: api.
    Description: Run the configured numerical cases against the PyTorch reference results.
    Expectation: Outputs and gradients satisfy the numerical tolerances asserted in this case.
    """
    log_file = "test_api_precision.log"
    for script in script_list:
        cmd = (
            f"python {script} "
            f"--test_mode=precision "
            f"> {log_file} 2>&1"
        )
        print(f"\nrun cmd is:\n{cmd}")
        ret = os.system(cmd)
        if ret != 0:
            os.system(f"cat {log_file}")
            raise RuntimeError('run test script failed, please check log')
        time.sleep(1)
