#!/bin/bash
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

# Source once per training job so all ranks use the same private copy.
mf_source="$(dirname "${BASH_SOURCE[0]}")/mindformers"
MF_PATH=$(mktemp -d)
readonly MF_PATH
trap 'rm -rf -- "$MF_PATH"' EXIT
export MF_PATH
cp -R "$mf_source"/{mindformers,configs,research,run_mindformer.py} "$MF_PATH/"

# MindFormers 9346440 imports an inference-only operator even for training.
# Resolve it only when fused inference is requested, as for PagedAttention.
sed -i -e 's/^from mindspore\.ops\.auto_generate import FusedAddTopKDiv$/from mindspore.ops import auto_generate/' \
       -e 's/= FusedAddTopKDiv()/= auto_generate.FusedAddTopKDiv()/' \
       "$MF_PATH/mindformers/parallel_core/inference/transformer/moe/moe_utils.py"
