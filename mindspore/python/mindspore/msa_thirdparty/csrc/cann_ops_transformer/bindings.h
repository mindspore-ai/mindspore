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
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MINDSPORE_MSA_THIRDPARTY_CANN_OPS_TRANSFORMER_BINDINGS_H_
#define MINDSPORE_MSA_THIRDPARTY_CANN_OPS_TRANSFORMER_BINDINGS_H_

#include "pybind11/pybind11.h"

namespace mindspore::msa::cann_ops_transformer {
void RegisterBlockAttentionResiduals(pybind11::module_ &module);
void RegisterBlockAttentionResidualsBackward(pybind11::module_ &module);
void RegisterLightningIndexer(pybind11::module_ &module);
void RegisterLightningIndexerMetadata(pybind11::module_ &module);
void RegisterSparseFlashAttentionGrad(pybind11::module_ &module);
void RegisterGenericBlockSparseAttention(pybind11::module_ &module);
void RegisterGenericBlockSparseAttentionMetadata(pybind11::module_ &module);
void RegisterGenericBlockSparseAttentionGrad(pybind11::module_ &module);
void RegisterMhcPreSinkhorn(pybind11::module_ &module);
void RegisterMhcPreSinkhornBackward(pybind11::module_ &module);
void RegisterMhcPost(pybind11::module_ &module);
void RegisterMhcPostBackward(pybind11::module_ &module);
}  // namespace mindspore::msa::cann_ops_transformer

#endif  // MINDSPORE_MSA_THIRDPARTY_CANN_OPS_TRANSFORMER_BINDINGS_H_
