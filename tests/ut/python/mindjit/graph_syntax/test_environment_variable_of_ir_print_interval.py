# Copyright 2020-2024 Huawei Technologies Co., Ltd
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
""" test_cont_break """
import re

import mindspore as ms
from mindspore import Tensor, context
from mindspore.nn import Cell

context.set_context(mode=context.GRAPH_MODE)


class WhileSubGraphParam2(Cell):
    def __init__(self):
        super().__init__()
        self.update = ms.Parameter(Tensor(1, ms.float32), "update")

    def construct(self, x, y, z):
        out1 = z
        i = self.update
        while x < y:
            i = i + 1
            out1 = out1 + 1
            x = x + 1
        return out1, self.update


def test_environment_variable_ir_print_interval(tmp_path, monkeypatch):
    """
    Feature: environment variable of ir print
    Description: Dump every second IR into a directory owned by this test.
    Expectation: Pipeline IR identifiers obey the configured interval.
    """
    x = Tensor(0, ms.float32)
    y = Tensor(10, ms.float32)
    z = Tensor(100, ms.float32)

    graph_save_path = tmp_path / 'graphs'
    monkeypatch.setenv('MS_DEV_SAVE_GRAPHS', '1')
    monkeypatch.setenv('MS_DEV_SAVE_GRAPHS_PATH', str(graph_save_path))
    monkeypatch.setenv('MS_DEV_DUMP_IR_INTERVAL', '2')
    monkeypatch.delenv('MS_DEV_DUMP_IR_PASSES', raising=False)
    net = WhileSubGraphParam2()
    net(x, y, z)
    # Backend dumps have their own naming/filtering rules. Check pipeline dumps,
    # whose final identifier is assigned by Common::AddId before interval filtering.
    ir_ids = [int(match.group(1)) for path in graph_save_path.glob('*.ir')
              if (match := re.fullmatch(r'\d{2}_.+_(\d+)\.ir', path.name))]
    assert ir_ids, f'No pipeline IR was generated in {graph_save_path}'
    assert all((ir_id + 1) % 2 == 0 for ir_id in ir_ids), ir_ids
    # The counter is process-global: either of these consecutive passes may be
    # selected depending on earlier dumps, but the interval must exclude one.
    first_passes = list(graph_save_path.glob('*_bootstrap_*.ir'))
    first_passes.extend(graph_save_path.glob('*_type_inference_*.ir'))
    assert len(first_passes) == 1, first_passes
