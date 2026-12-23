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
"""Check Qwen2.5-VL LoRA SFT training on eight Ascend devices."""
from tests.mark_utils import arg_mark
from tests.msadapter.st.net.net_utils import check_accuracy


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='allcards')
def test_compare_accuracy(tmp_path):
    """
    Feature: MSAdapter Qwen2.5-VL LoRA SFT.
    Description: Train with msrun and compare each recorded loss with the PTA reference.
    Expectation: The absolute loss error is below 0.01 at every reference step.
    """
    check_accuracy(__file__, tmp_path)
