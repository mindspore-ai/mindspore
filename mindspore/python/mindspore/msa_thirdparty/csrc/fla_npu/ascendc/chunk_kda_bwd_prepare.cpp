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

// The bwd-prepare ACLNN reads its own logical shape and writes head-major
// outputs through the descriptor, so every tensor is described as ND with a
// logical storage shape. The upstream Stable-ABI bridge spells the same
// requirement as nd_tensor / nd_out_tensor over TensorMeta, and the upstream
// ctypes reference passes `storage_shape_override=tuple(tensor.shape)`.
//
// Do not substitute `storage_info()->ori_shape` here. MindSpore keeps the
// pre-view physical shape after a transpose whose swapped axes include a
// singleton token axis: `.contiguous()` on (B, H, 1, D) transposed to
// (B, 1, H, D) is already contiguous, so it returns the same buffer and the
// storage info still says (B, H, 1, D). Tiling then parses H and T from the
// storage shape, sees H != the d_o view's H, and rejects the call with 561103
// even though the tensor is a legal head-major input.
std::shared_ptr<ascend::aclTensor> PrepareTensor(const ms::Tensor &tensor) {
  static const auto create = reinterpret_cast<ascend::_aclCreateTensor>(ascend::GetOpApiFunc("aclCreateTensor"));
  MS_EXCEPTION_IF_NULL(create);
  const auto &shape = tensor.shape();
  const auto strides = tensor.stride();
  auto *descriptor = create(shape.data(), shape.size(), ascend::AclConverter::ConvertType(tensor.data_type()),
                            strides.data(), tensor.storage_offset(), ACL_FORMAT_ND, shape.data(), shape.size(),
                            tensor.tensor()->device_address()->GetMutablePtr());
  MS_EXCEPTION_IF_NULL(descriptor);
  return {descriptor, [](ascend::aclTensor *value) { ascend::Release(value); }};
}

class PrepareRunner final : public ms::pynative::PyboostRunner {
 public:
  PrepareRunner(std::string layout, double scale, int64_t chunk_size, bool state_v_first, HostInts cu_seqlens,
                HostInts chunk_indices)
      : PyboostRunner("ChunkKdaBwdPrepare"),
        layout_(std::move(layout)),
        scale_(scale),
        chunk_size_(chunk_size),
        state_v_first_(state_v_first),
        cu_seqlens_(std::move(cu_seqlens)),
        chunk_indices_(std::move(chunk_indices)) {}

  size_t CalcWorkspace() override {
    // Four required BF16 inputs, then the three head-major outputs.
    for (const auto &input : inputs()) {
      if (!input.is_defined() || input.tensor() == nullptr) {
        MS_LOG(EXCEPTION) << "chunk_kda_bwd_prepare: required input is undefined.";
      }
      descriptors_.push_back(PrepareTensor(input));
    }
    if (descriptors_.size() != 4) {
      MS_LOG(EXCEPTION) << "chunk_kda_bwd_prepare: expected 4 inputs, got " << descriptors_.size();
    }
    std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(descriptors_), PrepareTensor);
    if (descriptors_.size() != 7) {
      MS_LOG(EXCEPTION) << "chunk_kda_bwd_prepare: expected 7 descriptors, got " << descriptors_.size();
    }
    // Absent metadata becomes a null aclIntArray; the ACLNN layer derives canonical
    // chunk_indices when only cu_seqlens is supplied.
    cu_descriptor_ = {ascend::ConvertType(cu_seqlens_), [](ascend::aclIntArray *value) { ascend::Release(value); }};
    indices_descriptor_ = {ascend::ConvertType(chunk_indices_),
                           [](ascend::aclIntArray *value) { ascend::Release(value); }};
    // Order follows the installed header exactly: the layout string sits after the
    // two optional metadata arrays and before double scale.
    using WorkspaceFunc =
      int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclIntArray *, const ascend::aclIntArray *, const char *, double,
              int64_t, bool, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnChunkKdaBwdPrepareGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnChunkKdaBwdPrepareGetWorkspaceSize is unavailable. Install a compatible fla_npu "
                           "wheel whose embedded OPP exports ChunkKdaBwdPrepare and configure "
                           "ASCEND_CUSTOM_OPP_PATH before starting Python.";
    }
    auto status =
      query(descriptors_[0].get(), descriptors_[1].get(), descriptors_[2].get(), descriptors_[3].get(),
            cu_descriptor_.get(), indices_descriptor_.get(), layout_.c_str(), scale_, chunk_size_, state_v_first_,
            descriptors_[4].get(), descriptors_[5].get(), descriptors_[6].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnChunkKdaBwdPrepareGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnChunkKdaBwdPrepare";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  std::string layout_;
  double scale_;
  int64_t chunk_size_;
  bool state_v_first_;
  HostInts cu_seqlens_;
  HostInts chunk_indices_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op,
  // so the descriptors it points at stay alive for the whole launch.
  std::vector<std::shared_ptr<ascend::aclTensor>> descriptors_;
  std::shared_ptr<ascend::aclIntArray> cu_descriptor_;
  std::shared_ptr<ascend::aclIntArray> indices_descriptor_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

std::vector<ms::Tensor> ChunkKdaBwdPrepare(const ms::Tensor &aqk, const ms::Tensor &v_new, const ms::Tensor &d_o,
                                           const ms::Tensor &h, const std::string &layout, double scale,
                                           int64_t chunk_size, bool state_v_first, const HostInts &cu_seqlens,
                                           const HostInts &chunk_indices) {
  const bool packed = layout == "NTD" || layout == "TND";
  const bool sequence_major = layout == "BSND" || layout == "TND";
  if (!packed && layout != "BNSD" && layout != "BSND") {
    MS_LOG(EXCEPTION) << "chunk_kda_bwd_prepare: layout must be BNSD, BSND, NTD or TND.";
  }
  const auto &shape = aqk.shape();
  if (shape.size() != (packed ? 3u : 4u)) {
    MS_LOG(EXCEPTION) << "chunk_kda_bwd_prepare: aqk rank does not match layout.";
  }
  // Head-major outputs regardless of the input token order, mirroring the
  // upstream Stable-ABI bridge (layout_math::head_axis/token_axis).
  const size_t base = packed ? 0 : 1;
  const int64_t heads = shape[base + (sequence_major ? 1 : 0)];
  const int64_t tokens = shape[base + (sequence_major ? 0 : 1)];
  ShapeVector prefix;
  if (!packed) {
    prefix.push_back(shape[0]);
  }
  prefix.push_back(heads);
  prefix.push_back(tokens);
  constexpr int64_t key_width = 64;
  constexpr int64_t value_width = 128;
  ShapeVector d_aqk_shape = prefix;
  d_aqk_shape.push_back(key_width);
  ShapeVector dv_shape = prefix;
  dv_shape.push_back(value_width);
  auto d_aqk = ms::Tensor(ms::TypeId::kNumberTypeFloat32, d_aqk_shape);
  auto dv = ms::Tensor(ms::TypeId::kNumberTypeBFloat16, dv_shape);
  auto dq_raw = ms::Tensor(ms::TypeId::kNumberTypeFloat32, dv_shape);
  auto runner = std::make_shared<PrepareRunner>(layout, scale, chunk_size, state_v_first, cu_seqlens, chunk_indices);
  runner->Run({aqk, v_new, d_o, h}, {d_aqk, dv, dq_raw});
  return {d_aqk, dv, dq_raw};
}

auto PyboostChunkKdaBwdPrepare(const ms::Tensor &aqk, const ms::Tensor &v_new, const ms::Tensor &d_o,
                               const ms::Tensor &h, const std::string &layout, double scale, int64_t chunk_size,
                               bool state_v_first, const HostInts &cu_seqlens, const HostInts &chunk_indices) {
  return ms::pynative::PyboostRunner::Call<3>(ChunkKdaBwdPrepare, aqk, v_new, d_o, h, layout, scale, chunk_size,
                                              state_v_first, cu_seqlens, chunk_indices);
}
}  // namespace

namespace mindspore::msa::fla_npu {
void RegisterChunkKdaBwdPrepare(pybind11::module_ &module) {
  module.def("chunk_kda_bwd_prepare", &PyboostChunkKdaBwdPrepare, pybind11::arg("aqk"), pybind11::arg("v_new"),
             pybind11::arg("d_o"), pybind11::arg("h"), pybind11::arg("layout"), pybind11::arg("scale"),
             pybind11::arg("chunk_size"), pybind11::arg("state_v_first"), pybind11::arg("cu_seqlens"),
             pybind11::arg("chunk_indices"));
}
}  // namespace mindspore::msa::fla_npu
