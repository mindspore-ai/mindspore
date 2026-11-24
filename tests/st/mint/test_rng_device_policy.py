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
"""Ascend RNG policy depends on the hardware generation, not PTA environment switches."""
import os
import subprocess
import sys
import textwrap
import numpy as np
import pytest
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend950'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.skip(reason="Pending Ascend 950 CI scheduling support.")
def test_rng_ignores_pta_legacy_switch(tmp_path):
    """
    Feature: A5 and newer always use the new RNG policy.
    Description: Compare fresh processes with and without PTA's legacy variable.
    Expectation: Identical samples and shape-dependent offsets in both execution modes.
    """
    script = tmp_path / 'sample.py'
    script.write_text(textwrap.dedent("""
        import sys
        import numpy as np
        import mindspore as ms
        from mindspore import mint
        ms.set_device('Ascend', 0)
        ms.set_context(mode=ms.PYNATIVE_MODE)
        generator = ms.Generator(device='Ascend:0').manual_seed(42)
        def sample():
            return mint.rand((128,), generator=generator)
        first = sample().asnumpy()
        second = ms.jit(sample, jit_level='O0')().asnumpy()
        state = generator.get_state().asnumpy()
        assert np.frombuffer(state.tobytes(), np.uint64)[1] == 8
        np.savez(sys.argv[1], first=first, second=second, state=state)
    """))
    outputs = []
    for name, value in [('default', None), ('legacy_env', 'randomness')]:
        env = os.environ.copy()
        if value is None:
            env.pop('TORCH_NPU_LEGACY_IMPL_LIST', None)
        else:
            env['TORCH_NPU_LEGACY_IMPL_LIST'] = value
        output = tmp_path / (name + '.npz')
        subprocess.run([sys.executable, str(script), str(output)], env=env, check=True,
                       capture_output=True, text=True, timeout=120)
        with np.load(output) as data:
            outputs.append({key: data[key].copy() for key in data.files})
    for key in outputs[0]:
        np.testing.assert_array_equal(outputs[0][key], outputs[1][key])
