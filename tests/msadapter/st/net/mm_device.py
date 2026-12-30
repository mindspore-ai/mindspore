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
"""Device scope for the MindSpeed-MM 2.1 Qwen2.5-VL dataset wrapper."""
from functools import wraps

from mindspore import DeviceCtx


def process_in_cpu_wrapper(func):
    """Run CPU preprocessing without changing the rank's training device."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        with DeviceCtx("CPU"):
            return func(*args, **kwargs)

    return wrapper
