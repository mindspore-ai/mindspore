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
"""CPU Generator keeps the legacy state when the op plugin is not loaded."""
import os
import subprocess
import sys
import textwrap

from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', mem_peak=4.0)
def test_cpu_generator_falls_back_without_op_plugin(tmp_path):
    """
    Feature: CPU Generator on a plain MindSpore install.
    Description: Without ms_op_plugin there is no libtorch engine to borrow.
    Expectation: The public RNG state API works on the legacy seed/offset state.
    """
    script = tmp_path / 'cpu_generator_fallback.py'
    script.write_text(textwrap.dedent("""
        import numpy as np
        import mindspore as ms
        ms.set_context(device_target='CPU', mode=ms.PYNATIVE_MODE)
        state = ms.get_rng_state()
        assert state.shape == (16,) and state.dtype == ms.uint8
        ms.set_rng_state(state)
        np.testing.assert_array_equal(ms.get_rng_state().asnumpy(), state.asnumpy())
        generator = ms.Generator('CPU').manual_seed(7)
        assert generator.initial_seed() == 7
        seed, offset = generator._step(ms.Tensor(12, ms.int64))
        assert int(seed) == 7 and int(offset) == 0
    """))
    env = os.environ.copy()
    env.pop('MS_OP_PLUGIN_PATH', None)
    result = subprocess.run([sys.executable, str(script)], env=env,
                            capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
