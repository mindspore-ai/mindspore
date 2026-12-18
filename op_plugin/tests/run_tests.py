# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
""" run all test case """
import argparse
from pathlib import Path

import mindspore
import pytest

# MindSpore initializes its bundled plugin before any operator is queried.
if not mindspore._op_plugin.is_enabled():  # pylint: disable=protected-access
    raise RuntimeError("The MindSpore CPU operator plugin is not enabled")

mindspore.set_device('CPU')


def collect_functional_tests(operator_name=None):
    """Collect functional test files.

    Args:
        operator_name: Operator name to filter tests.

    Returns:
        List of functional test file paths.
    """
    excluded_tests = set()
    test_list = []
    mint_test_dir = Path('tests/st/mint')
    if mint_test_dir.exists():
        for test_file in sorted(mint_test_dir.glob('test_*.py')):
            if 'test_perf_' not in test_file.name:
                test_path = str(test_file)
                if test_path not in excluded_tests:
                    if (operator_name is None or
                            operator_name.lower() in test_file.stem.lower()):
                        test_list.append(test_path)

    ops_test_dir = Path('tests/st/ops')
    if ops_test_dir.exists():
        for test_file in sorted(ops_test_dir.glob('test_*.py')):
            if 'test_perf_' not in test_file.name:
                if (operator_name is None or
                        operator_name.lower() in test_file.stem.lower()):
                    test_list.append(str(test_file))

    return test_list


def collect_performance_tests(operator_name=None):
    """
    Collect performance test files.
    Args:
        operator_name: Operator name to filter tests.
    Returns:
        List of performance test files.

    excluded_tests = {
        'tests/st/mint/test_empty.py',
        'tests/st/mint/test_perf_empty.py',
    }
    """
    excluded_tests = {}
    test_list = []
    mint_test_dir = Path('tests/st/mint')
    if mint_test_dir.exists():
        for test_file in sorted(mint_test_dir.glob('test_perf_*.py')):
            test_path = str(test_file)
            if test_path not in excluded_tests:
                if (operator_name is None or
                        operator_name.lower() in test_file.stem.lower()):
                    test_list.append(test_path)

    ops_test_dir = Path('tests/st/ops')
    if ops_test_dir.exists():
        for test_file in sorted(ops_test_dir.glob('test_perf_*.py')):
            if (operator_name is None or
                    operator_name.lower() in test_file.stem.lower()):
                test_list.append(str(test_file))

    return test_list


def run_tests(test_files, level=None):
    """Run test files.
    Args:
        test_files: List of test files to run.
        level: Pytest mark expression to filter tests (e.g., 'level0', 'level1',
               'level0 or level1'). If None, run level0 and level1 tests.
    """
    if not test_files:
        return

    pytest_args = list(test_files)
    if level:
        # Use pytest marker to filter by level.
        pytest_args.extend(['-m', level])
    pytest.main(pytest_args)


if __name__ == '__main__':
    default_level_expr = 'level0 or level1'
    parser = argparse.ArgumentParser(description='Run test cases')
    parser.add_argument(
        '--type',
        type=str,
        choices=['functional', 'performance', 'all'],
        default='functional',
        help='Test type to run: functional (default), performance, or all'
    )
    parser.add_argument(
        '--op',
        type=str,
        default=None,
        help=('Operator name to filter tests '
              '(e.g., polar, mul, upsample_bicubic2d)')
    )
    parser.add_argument(
        '--level',
        type=str,
        default=default_level_expr,
        help=('Pytest mark expression to filter test cases. Default: level0 and level1. '
              'Use "all" to run all levels (no -m filter).')
    )
    args = parser.parse_args()

    # Determine level filter: None means run all levels
    level_arg = (args.level or '').strip()
    if level_arg == 'all':
        level_filter = None
    elif level_arg in ('level0,level1', 'level0+level1', 'level0|level1', 'level0_or_level1'):
        level_filter = default_level_expr
    else:
        level_filter = level_arg

    if args.type == 'functional':
        functional_tests = collect_functional_tests(args.op)
        run_tests(functional_tests, level=level_filter)
    elif args.type == 'performance':
        perf_tests = collect_performance_tests(args.op)
        run_tests(perf_tests, level=level_filter)
    elif args.type == 'all':
        functional_tests = collect_functional_tests(args.op)
        perf_tests = collect_performance_tests(args.op)
        run_tests(functional_tests, level=level_filter)
        run_tests(perf_tests, level=level_filter)
