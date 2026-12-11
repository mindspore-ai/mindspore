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
"""Keep the FasterRCNN detection backbone independent of optional MindCV imports."""
import os
from pathlib import Path
import subprocess
import sys
import textwrap

from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard')
def test_local_backbone_without_mindcv():
    """
    Feature: FasterRCNN local backbone construction without MindCV.
    Description: Block MindCV imports in a fresh process and exercise ResNet and checkpoint loading.
    Expectation: Local ResNet50 features and checkpoint parameters are preserved without MindCV.
    """
    script = textwrap.dedent("""
        import importlib.abc
        import sys
        import tempfile
        from pathlib import Path

        class BlockMindCV(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == 'mindcv' or fullname.startswith('mindcv.'):
                    raise AssertionError('Unexpected optional dependency: ' + fullname)
                return None

        sys.meta_path.insert(0, BlockMindCV())
        import numpy as np
        import mindspore as ms
        from src.backbone import create_model

        ms.set_context(mode=ms.PYNATIVE_MODE, device_target='CPU')
        model = create_model('det_resnet50', pretrained=False)
        model.set_train(False)
        assert [len(getattr(model, 'layer' + str(i))) for i in range(1, 5)] == [3, 4, 6, 3]
        features = model(ms.Tensor(np.zeros((1, 3, 32, 32), np.float32)))
        assert [tuple(value.shape) for value in features] == [
            (1, 256, 8, 8), (1, 512, 4, 4), (1, 1024, 2, 2), (1, 2048, 1, 1)]
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / 'backbone.ckpt')
            ms.save_checkpoint(model, checkpoint)
            restored = create_model('det_resnet50', pretrained=False, checkpoint_path=checkpoint)
            expected = model.parameters_dict()
            actual = restored.parameters_dict()
            assert actual.keys() == expected.keys()
            for name in expected:
                np.testing.assert_array_equal(actual[name].asnumpy(), expected[name].asnumpy())
        assert not any(name == 'mindcv' or name.startswith('mindcv.') for name in sys.modules)
    """)
    result = subprocess.run([sys.executable, '-c', script], cwd=Path(__file__).parent,
                            env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'),
                            capture_output=True, text=True, timeout=180, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
