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

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "fla_npu/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;
using HostInts = std::optional<std::vector<int64_t>>;

// The wheel's Finalize API requires ND descriptors, including a logical
// storage shape for the output. The general rank-based converter uses NCHW.
std::shared_ptr<ascend::aclTensor> FinalizeTensor(const ms::Tensor &tensor) {
  static const auto create = reinterpret_cast<ascend::_aclCreateTensor>(ascend::GetOpApiFunc("aclCreateTensor"));
  MS_EXCEPTION_IF_NULL(create);
  const auto &shape = tensor.shape();
  const auto strides = tensor.stride();
  const auto &storage = tensor.tensor()->storage_info();
  const auto &storage_shape = storage ? storage->ori_shape : shape;
  auto *descriptor = create(shape.data(), shape.size(), ascend::AclConverter::ConvertType(tensor.data_type()),
                            strides.data(), tensor.storage_offset(), ACL_FORMAT_ND, storage_shape.data(),
                            storage_shape.size(), tensor.tensor()->device_address()->GetMutablePtr());
  MS_EXCEPTION_IF_NULL(descriptor);
  return {descriptor, [](ascend::aclTensor *value) { ascend::Release(value); }};
}

class FinalizeRunner final : public ms::pynative::PyboostRunner {
 public:
  FinalizeRunner(std::string layout, bool state_v_first, HostInts cu, HostInts indices)
      : PyboostRunner("ChunkKdaFwdFinalize"),
        layout_(std::move(layout)),
        state_v_first_(state_v_first),
        cu_(std::move(cu)),
        indices_(std::move(indices)) {}

  size_t CalcWorkspace() override {
    (void)std::transform(inputs().cbegin(), inputs().cend(), std::back_inserter(descriptors_), FinalizeTensor);
    descriptors_.push_back(FinalizeTensor(outputs()[0]));
    cu_descriptor_ = {ascend::ConvertType(cu_), [](ascend::aclIntArray *value) { ascend::Release(value); }};
    indices_descriptor_ = {ascend::ConvertType(indices_), [](ascend::aclIntArray *value) { ascend::Release(value); }};
    using WorkspaceFunc = int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclIntArray *, const ascend::aclIntArray *,
                                  const char *, bool, const ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnChunkKdaFwdFinalizeGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnChunkKdaFwdFinalizeGetWorkspaceSize is unavailable. Install a compatible fla_npu OPP "
                           "and configure ASCEND_CUSTOM_OPP_PATH before starting Python.";
    }
    auto status = query(descriptors_[0].get(), descriptors_[1].get(), descriptors_[2].get(), descriptors_[3].get(),
                        cu_descriptor_.get(), indices_descriptor_.get(), layout_.c_str(), state_v_first_,
                        descriptors_[4].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnChunkKdaFwdFinalizeGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnChunkKdaFwdFinalize";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  std::string layout_;
  bool state_v_first_;
  HostInts cu_;
  HostInts indices_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<std::shared_ptr<ascend::aclTensor>> descriptors_;
  std::shared_ptr<ascend::aclIntArray> cu_descriptor_;
  std::shared_ptr<ascend::aclIntArray> indices_descriptor_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

ms::Tensor ChunkKdaFwdFinalize(const ms::Tensor &qg_scaled, const ms::Tensor &aqk, const ms::Tensor &v_new,
                               const ms::Tensor &h, const std::string &output_layout, bool state_v_first,
                               const HostInts &cu_seqlens, const HostInts &chunk_indices) {
  const bool packed = output_layout == "TND" || output_layout == "NTD";
  const bool sequence_major = output_layout == "BSND" || output_layout == "TND";
  if (!packed && output_layout != "BSND" && output_layout != "BNSD") {
    MS_LOG(EXCEPTION) << "chunk_kda_fwd_finalize: output_layout must be BSND, BNSD, TND or NTD.";
  }
  const auto &shape = qg_scaled.shape();
  if (shape.size() != (packed ? 3 : 4)) {
    MS_LOG(EXCEPTION) << "chunk_kda_fwd_finalize: qg_scaled rank does not match output_layout.";
  }
  const int64_t heads = shape[packed ? 0 : 1];
  const int64_t tokens = shape[packed ? 1 : 2];
  constexpr int64_t value_dim = 128;
  ShapeVector output_shape;
  if (packed) {
    output_shape = sequence_major ? ShapeVector{tokens, heads, value_dim} : ShapeVector{heads, tokens, value_dim};
  } else {
    output_shape = sequence_major ? ShapeVector{shape[0], tokens, heads, value_dim}
                                  : ShapeVector{shape[0], heads, tokens, value_dim};
  }
  auto output = ms::Tensor(qg_scaled.data_type(), output_shape);
  auto runner = std::make_shared<FinalizeRunner>(output_layout, state_v_first, cu_seqlens, chunk_indices);
  runner->Run({qg_scaled, aqk, v_new, h}, {output});
  return output;
}

auto PyboostChunkKdaFwdFinalize(const ms::Tensor &qg_scaled, const ms::Tensor &aqk, const ms::Tensor &v_new,
                                const ms::Tensor &h, const std::string &output_layout, bool state_v_first,
                                const HostInts &cu_seqlens, const HostInts &chunk_indices) {
  return ms::pynative::PyboostRunner::Call<1>(ChunkKdaFwdFinalize, qg_scaled, aqk, v_new, h, output_layout,
                                              state_v_first, cu_seqlens, chunk_indices);
}
}  // namespace

namespace mindspore::msa::fla_npu {
void RegisterChunkKdaFwdFinalize(pybind11::module_ &module) {
  module.def("chunk_kda_fwd_finalize", &PyboostChunkKdaFwdFinalize, pybind11::arg("qg_scaled"), pybind11::arg("aqk"),
             pybind11::arg("v_new"), pybind11::arg("h"), pybind11::arg("output_layout"), pybind11::arg("state_v_first"),
             pybind11::arg("cu_seqlens"), pybind11::arg("chunk_indices"));
}
}  // namespace mindspore::msa::fla_npu
