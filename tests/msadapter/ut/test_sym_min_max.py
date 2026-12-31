# Copyright 2026 Huawei Technologies Co., Ltd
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
"""Regression coverage for msadapter.sym_min and msadapter.sym_max."""

from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_sym_min_concrete_values():
    """
    Feature: msadapter.sym_min.
    Description: Compare concrete integers through the symbolic-min helper.
    Expectation: The smaller value is returned for both argument orders.
    """
    assert msa.sym_min(3, 5) == 3
    assert msa.sym_min(5, 3) == 3
    assert msa.sym_min(7, 7) == 7
    assert msa.sym_min(-2, 1) == -2


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_sym_max_concrete_values():
    """
    Feature: msadapter.sym_max.
    Description: Compare concrete integers through the symbolic-max helper.
    Expectation: The larger value is returned for both argument orders.
    """
    assert msa.sym_max(3, 5) == 5
    assert msa.sym_max(5, 3) == 5
    assert msa.sym_max(7, 7) == 7
    assert msa.sym_max(-2, 1) == 1


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_sym_helpers_used_by_prims_common():
    """
    Feature: _prims_common symbolic shape helpers.
    Description: Call the helper path that requires msadapter.sym_max for non-int dimensions.
    Expectation: The public helpers exist and concrete dimensions produce expected strides.
    """
    from msadapter._prims_common import make_contiguous_strides_for  # pylint: disable=import-outside-toplevel

    assert callable(getattr(msa, "sym_max", None))
    assert callable(getattr(msa, "sym_min", None))
    assert make_contiguous_strides_for((2, 3)) == (3, 1)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_sym_min_max_scalar_types():
    """
    Feature: Concrete symbolic shape helpers.
    Description: Compare integers and mixed Python numbers, including an integer winner.
    Expectation: Results remain Python numbers with float promotion for mixed inputs.
    """
    for operation, expected in ((msa.sym_min, 3), (msa.sym_max, 5)):
        result = operation(3, 5)
        assert isinstance(result, int) and result == expected
        for args in ((3, 5.0), (3.0, 5)):
            result = operation(*args)
            assert isinstance(result, float) and result == expected
