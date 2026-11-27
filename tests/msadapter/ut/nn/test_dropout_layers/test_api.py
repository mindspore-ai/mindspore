import os
import pytest
import time

script_list = ('run_dropout.py', 'run_dropout2d.py')


@pytest.mark.usefixtures("msadapter_subprocess_env")
@pytest.mark.env_onecard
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
            raise RuntimeError(f"run test script failed, please check log")
        time.sleep(1)
