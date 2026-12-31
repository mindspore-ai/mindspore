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

#include <string>
#include "include/pynative/utils/pyboost/custom/tensor.h"
#include "ir/format_utils.h"
#include "include/pynative/utils/pyboost/npu_storage_format.h"
#include "fla_npu/bindings.h"
#include "cann_ops_nn/bindings.h"
#include "cann_ops_transformer/bindings.h"

namespace {
std::string GetNpuFormat(const ms::Tensor &input) {
  if (!input.is_defined()) {
    throw pybind11::value_error("get_npu_format requires a defined tensor");
  }
  input.ConvertStubNodeToTensor();
  const auto &tensor = input.tensor();
  if (tensor == nullptr) {
    throw pybind11::value_error("get_npu_format could not resolve the tensor");
  }
  // ConvertStubNodeToTensor waits for this tensor's frontend result, without draining the backend queue.
  const auto &address = tensor->device_address();
  if (address == nullptr || address->GetDeviceType() != mindspore::device::DeviceType::kAscend) {
    PyErr_SetString(PyExc_NotImplementedError, "get_npu_format is only available for NPU tensors");
    throw pybind11::error_already_set();
  }
  const auto format = mindspore::tensor::GetNpuStorageFormat(tensor);
  // Internal Format values and ACL format codes have different numbering.
  return mindspore::kernel::GetFormatFromEnumToStr(format);
}
}  // namespace

PYBIND11_MODULE(_ms_ops, module) {
  module.def("get_npu_format", &GetNpuFormat, "Return the Ascend storage format name.");
  auto cann_ops_nn = module.def_submodule("cann_ops_nn", "CANN neural-network operator bindings.");
  mindspore::msa::cann_ops_nn::RegisterSituGlu(cann_ops_nn);
  auto fla_npu = module.def_submodule("fla_npu", "FLA NPU operator bindings.");
  mindspore::msa::fla_npu::RegisterChunkKdaFwdFinalize(fla_npu);
  mindspore::msa::fla_npu::RegisterCausalConv1dFn(fla_npu);
  mindspore::msa::fla_npu::RegisterCausalConv1dBwd(fla_npu);
  mindspore::msa::fla_npu::RegisterChunkFwdH(fla_npu);
  mindspore::msa::fla_npu::RegisterKdaState(fla_npu);
  mindspore::msa::fla_npu::RegisterChunkGatedDeltaRuleBwdDhu(fla_npu);
  mindspore::msa::fla_npu::RegisterChunkKdaBwdFinalize(fla_npu);
  mindspore::msa::fla_npu::RegisterChunkKdaBwdPrepare(fla_npu);
  mindspore::msa::fla_npu::RegisterChunkKdaFwdPrepare(fla_npu);
  auto cann_ops_transformer = module.def_submodule("cann_ops_transformer", "CANN transformer operator bindings.");
  mindspore::msa::cann_ops_transformer::RegisterBlockAttentionResiduals(cann_ops_transformer);
  mindspore::msa::cann_ops_transformer::RegisterBlockAttentionResidualsBackward(cann_ops_transformer);
  mindspore::msa::cann_ops_transformer::RegisterLightningIndexer(cann_ops_transformer);
  mindspore::msa::cann_ops_transformer::RegisterLightningIndexerMetadata(cann_ops_transformer);
  mindspore::msa::cann_ops_transformer::RegisterSparseFlashAttentionGrad(cann_ops_transformer);
  mindspore::msa::cann_ops_transformer::RegisterGenericBlockSparseAttention(cann_ops_transformer);
  mindspore::msa::cann_ops_transformer::RegisterGenericBlockSparseAttentionMetadata(cann_ops_transformer);
  mindspore::msa::cann_ops_transformer::RegisterGenericBlockSparseAttentionGrad(cann_ops_transformer);
  mindspore::msa::cann_ops_transformer::RegisterMhcPreSinkhorn(cann_ops_transformer);
  mindspore::msa::cann_ops_transformer::RegisterMhcPreSinkhornBackward(cann_ops_transformer);
  mindspore::msa::cann_ops_transformer::RegisterMhcPost(cann_ops_transformer);
  mindspore::msa::cann_ops_transformer::RegisterMhcPostBackward(cann_ops_transformer);
}
