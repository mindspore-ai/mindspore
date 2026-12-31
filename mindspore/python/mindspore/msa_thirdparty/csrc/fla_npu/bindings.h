/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MINDSPORE_MSA_THIRDPARTY_FLA_NPU_BINDINGS_H_
#define MINDSPORE_MSA_THIRDPARTY_FLA_NPU_BINDINGS_H_

#include "pybind11/pybind11.h"

namespace mindspore::msa::fla_npu {
void RegisterCausalConv1dFn(pybind11::module_ &module);
void RegisterChunkKdaFwdFinalize(pybind11::module_ &module);
void RegisterCausalConv1dBwd(pybind11::module_ &module);
void RegisterChunkFwdH(pybind11::module_ &module);
void RegisterKdaState(pybind11::module_ &module);
void RegisterChunkGatedDeltaRuleBwdDhu(pybind11::module_ &module);
void RegisterChunkKdaBwdFinalize(pybind11::module_ &module);
void RegisterChunkKdaBwdPrepare(pybind11::module_ &module);
void RegisterChunkKdaBwdRecompute(pybind11::module_ &module);
void RegisterChunkKdaFwdPrepare(pybind11::module_ &module);
}  // namespace mindspore::msa::fla_npu

#endif  // MINDSPORE_MSA_THIRDPARTY_FLA_NPU_BINDINGS_H_
