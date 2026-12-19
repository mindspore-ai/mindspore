"""MSAdapter compatibility test wrappers."""
import os
import pytest
from tests.mark_utils import arg_mark

script_list = ('run_tensor_to.py',)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.usefixtures("msadapter_subprocess_env")
def test_tensor_to():
    """
    Feature: tensor to.
    Description: Run the tensor conversion cases through the configured test script.
    Expectation: All conversion checks complete and the script exits successfully.
    """
    log_file = "test_tensor_to.log"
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
