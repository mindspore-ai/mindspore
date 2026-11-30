import os
import pytest
from pathlib import Path


def init_env(mode='megatron'):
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


class TestDtype:
    script_name = "run_dtype.py"

    os.makedirs("/home/workspace/mindspore_dataset/msadapter/test_input/ut/tensor/test_dtype", exist_ok=True)

    @pytest.mark.usefixtures("msadapter_subprocess_env")
    @pytest.mark.env_onecard
    def test_api_completeness(self):
        """
        Feature: TestDtype.
        Description: Run the API compatibility cases through the configured test script.
        Expectation: The test script completes all checks and exits successfully.
        """
        init_env('mindspore')
        log_file = "test_dtype_completeness.log"
        cmd = (
            f"python {self.script_name} "
            f"--test_mode=completeness "
            f"> {log_file} 2>&1"
        )
        print(f"\nrun cmd is:\n{cmd}")
        ret = os.system(cmd)
        if ret != 0:
            os.system(f"cat {log_file}")
            raise RuntimeError(f"run test script failed, please check log")



    @pytest.mark.env_onecard
    def test_api_outlier_ms(self):
        init_env('mindspore')
        log_file = 'test_dtype_outlier_ms.log'
        cmd = (
            f'python {self.script_name} '
            f'--test_mode=outlier '
            f'--backend=mindspore '
            f'> {log_file} 2>&1'
        )
        print(f'\nrun cmd is:\n{cmd}')
        ret = os.system(cmd)
        if ret != 0:
            os.system(f"cat {log_file}")
            raise RuntimeError(f"run test script failed, please check log")







    @pytest.mark.env_onecard
    def test_precision_ms(self):
        # # test ms precision
        init_env('mindspore')
        log_file = "test_dtype_precision_ms.log"
        cmd = (
            f"python {self.script_name} "
            f"--test_mode=precision "
            f"--backend=mindspore "
            f"> {log_file} 2>&1"
        )
        print(f"\nrun cmd is:\n{cmd}")
        ret = os.system(cmd)
        if ret != 0:
            os.system(f"cat {log_file}")
            raise RuntimeError(f"run test script failed, please check log")
