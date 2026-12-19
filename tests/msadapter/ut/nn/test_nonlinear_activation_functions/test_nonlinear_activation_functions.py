"""MSAdapter compatibility test wrappers."""
import os
import pytest
from tests.mark_utils import arg_mark


class TestNonLiAcFunctions:
    """Run the TestNonLiAcFunctions API compatibility checks."""
    script_name = "run_nonlinear_activation_functions.py"

    @arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
    @pytest.mark.usefixtures("msadapter_subprocess_env")
    def test_api_completeness(self):
        """
        Feature: TestNonLiAcFunctions.
        Description: Run the API compatibility cases through the configured test script.
        Expectation: The test script completes all checks and exits successfully.
        """
        log_file = 'test_nonlinear_activation_functions_completeness.log'
        cmd = (
            f'python {self.script_name}'
            f" --test_mode=completeness "
            f' > {log_file} 2>&1'
        )
        print(f'\nrun cmd is:\n{cmd}')
        ret = os.system(cmd)
        assert ret == 0, f'run test script failed, please check {log_file}'


class TestNonLiAcFunctionsExtra:
    """Keep precision, performance and edge checks outside the basic CI group."""
    script_name = TestNonLiAcFunctions.script_name

    @pytest.mark.env_onecard
    def test_performance_ms(self):
        """
        Feature: MSAdapter API compatibility.
        Description: Run the configured script in the selected test mode.
        Expectation: The script completes its checks and exits successfully.
        """
        log_file = 'test_nonlinear_activation_performance_ms.log'
        cmd = (
            f'python {self.script_name} '
            f'--test_mode=performance '
            f'--backend=mindspore '
            f' > {log_file} 2>&1'
        )
        print(f'\nrun cmd is:\n{cmd}')
        ret = os.system(cmd)
        os.system("cat test_nonlinear_activation_performance_ms.log")  # just for pipeline debug
        assert ret == 0, f'run test script failed, please check {log_file}'
