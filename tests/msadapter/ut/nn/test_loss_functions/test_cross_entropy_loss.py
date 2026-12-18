"""MSAdapter compatibility test wrappers."""
import os
import pytest
from tests.mark_utils import arg_mark
from pathlib import Path


def init_env(mode='megatron'):
    """Configure subprocess import paths for the selected backend."""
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


class TestCrossEntropyLoss:
    """Run the TestCrossEntropyLoss API compatibility checks."""
    script_name = "run_cross_entropy_loss.py"

    # current path: msadapter/tests/ut/nn/test_loss_functions

    @arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
    @pytest.mark.usefixtures("msadapter_subprocess_env")
    def test_api_completeness(self):
        """
        Feature: TestCrossEntropyLoss.
        Description: Run the API compatibility cases through the configured test script.
        Expectation: The test script completes all checks and exits successfully.
        """
        init_env('mindspore')
        log_file = "test_cross_entropy_loss_completeness.log"
        cmd = (
            f"python {self.script_name} "
            f"--test_mode=completeness "
            f" > {log_file} 2>&1"
        )
        print(f"\nrun cmd is:\n{cmd}")
        ret = os.system(cmd)
        if ret != 0:
            os.system(f"cat {log_file}")
            raise RuntimeError('run test script failed, please check log')


class TestCrossEntropyLossExtra:
    """Keep precision, performance and edge checks outside the basic CI group."""
    script_name = TestCrossEntropyLoss.script_name

    @pytest.mark.env_onecard
    def test_precision_ms(self):
        """
        Feature: MSAdapter API compatibility.
        Description: Run the configured script in the selected test mode.
        Expectation: The script completes its checks and exits successfully.
        """
        def test_precision_func(dtype):
            # test ms precision
            init_env('mindspore')
            log_file = f"test_cross_entropy_loss_precision_ms_{dtype}.log"
            cmd = (
                f"python {self.script_name} "
                f"--test_mode=precision "
                f"--backend=mindspore "
                f" > {log_file} 2>&1"
            )
            print(f"\nrun cmd is:\n{cmd}")
            ret = os.system(cmd)
            if ret != 0:
                os.system(f"cat {log_file}")
                raise RuntimeError('run test script failed, please check log')

        test_precision_func("bfloat16")
        # test_precision_func("float16")    # not support for now
        test_precision_func("float32")



    @pytest.mark.env_onecard
    def test_performance(self):
        # test ms performance
        """
        Feature: TestCrossEntropyLoss.
        Description: Measure the configured forward, backward or memory benchmark cases.
        Expectation: The measured results satisfy the performance bounds asserted in this case.
        """
        init_env('mindspore')
        log_file = "test_cross_entropy_loss_performance_ms.log"
        cmd = (
            f"python {self.script_name} "
            f"--test_mode=performance "
            f"--backend=mindspore "
            f" > {log_file} 2>&1"
        )
        print(f"\nrun cmd is:\n{cmd}")
        ret = os.system(cmd)
        if ret != 0:
            os.system(f"cat {log_file}")
            raise RuntimeError('run test script failed, please check log')
