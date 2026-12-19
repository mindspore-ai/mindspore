import os
import pytest
import time

script_list = ('run_tcp_store.py',)


@pytest.mark.env_onecard
def test_store():
    """
    Feature: store.
    Description: Run the distributed store compatibility script.
    Expectation: Store checks complete and the script exits successfully.
    """
    log_file = "test_store.log"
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
