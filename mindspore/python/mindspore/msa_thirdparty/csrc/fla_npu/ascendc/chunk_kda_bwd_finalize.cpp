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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "fla_npu/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;
using HostInts = std::optional<std::vector<int64_t>>;

// The finalize ACLNN reads its own storage shape and writes outputs through the
// descriptor, so every tensor is described as ND with a logical storage shape.
// A flat rank-1 storage shape makes the tiling reject the call; the upstream
// Stable-ABI bridge spells the same requirement as nd_tensor /
// nd_logical_out_tensor.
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
  FinalizeRunner(std::string output_layout, double scale, double lower_bound, int64_t chunk_size, bool safe_gate,
                 bool use_gate_in_kernel, bool use_exp2, bool state_v_first, bool use_beta_sigmoid,
                 bool allow_neg_eigval, HostInts cu_seqlens, HostInts chunk_indices)
      : PyboostRunner("ChunkKdaBwdFinalize"),
        output_layout_(std::move(output_layout)),
        scale_(scale),
        lower_bound_(lower_bound),
        chunk_size_(chunk_size),
        safe_gate_(safe_gate),
        use_gate_in_kernel_(use_gate_in_kernel),
        use_exp2_(use_exp2),
        state_v_first_(state_v_first),
        use_beta_sigmoid_(use_beta_sigmoid),
        allow_neg_eigval_(allow_neg_eigval),
        cu_seqlens_(std::move(cu_seqlens)),
        chunk_indices_(std::move(chunk_indices)) {}

  size_t CalcWorkspace() override {
    // The ACLNN always takes 17 logical input descriptors: 15 required tensors
    // plus the optional q_rstd/k_rstd pair, which becomes two null descriptors
    // when the caller omits it. The seven gradient descriptors follow at 17.
    // inputs() holds 15 tensors, or 17 when the caller supplied the rstd pair;
    // only that real tensors are ever indexed (no placeholder Tensor is built).
    constexpr size_t kRequiredInputs = 15;
    constexpr size_t kLogicalInputs = 17;
    if (inputs().size() != kRequiredInputs && inputs().size() != kLogicalInputs) {
      MS_LOG(EXCEPTION) << "chunk_kda_bwd_finalize: expected 15 or 17 input tensors, got " << inputs().size();
    }
    for (size_t index = 0; index < kRequiredInputs; ++index) {
      const auto &input = inputs()[index];
      if (!input.is_defined() || input.tensor() == nullptr) {
        MS_LOG(EXCEPTION) << "chunk_kda_bwd_finalize: required input " << index << " is undefined.";
      }
      descriptors_.push_back(FinalizeTensor(input));
    }
    if (inputs().size() == kLogicalInputs) {
      for (size_t index = kRequiredInputs; index < kLogicalInputs; ++index) {
        descriptors_.push_back(FinalizeTensor(inputs()[index]));
      }
    } else {
      // Omitted optional pair: the ABI spells "not provided" as a null tensor.
      descriptors_.emplace_back();
      descriptors_.emplace_back();
    }
    if (descriptors_.size() != kLogicalInputs) {
      MS_LOG(EXCEPTION) << "chunk_kda_bwd_finalize: expected " << kLogicalInputs << " input descriptors, got "
                        << descriptors_.size();
    }
    (void)std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(descriptors_), FinalizeTensor);
    cu_descriptor_ = {ascend::ConvertType(cu_seqlens_), [](ascend::aclIntArray *value) { ascend::Release(value); }};
    indices_descriptor_ = {ascend::ConvertType(chunk_indices_),
                           [](ascend::aclIntArray *value) { ascend::Release(value); }};
    using WorkspaceFunc = int (*)(
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, const ascend::aclIntArray *, const ascend::aclIntArray *, double, double, int64_t,
      bool, bool, bool, bool, bool, bool, const char *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnChunkKdaBwdFinalizeGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnChunkKdaBwdFinalizeGetWorkspaceSize is unavailable. Install a compatible fla_npu "
                           "wheel whose embedded OPP exports ChunkKdaBwdFinalize and configure "
                           "ASCEND_CUSTOM_OPP_PATH before starting Python.";
    }
    // Outputs start after the 17 logical inputs, not after the 15 required ones.
    const size_t out_base = kLogicalInputs;
    auto status =
      query(descriptors_[0].get(), descriptors_[1].get(), descriptors_[2].get(), descriptors_[3].get(),
            descriptors_[4].get(), descriptors_[5].get(), descriptors_[6].get(), descriptors_[7].get(),
            descriptors_[8].get(), descriptors_[9].get(), descriptors_[10].get(), descriptors_[11].get(),
            descriptors_[12].get(), descriptors_[13].get(), descriptors_[14].get(), descriptors_[15].get(),
            descriptors_[16].get(), cu_descriptor_.get(), indices_descriptor_.get(), scale_, lower_bound_, chunk_size_,
            safe_gate_, use_gate_in_kernel_, use_exp2_, state_v_first_, use_beta_sigmoid_, allow_neg_eigval_,
            output_layout_.c_str(), descriptors_[out_base + 0].get(), descriptors_[out_base + 1].get(),
            descriptors_[out_base + 2].get(), descriptors_[out_base + 3].get(), descriptors_[out_base + 4].get(),
            descriptors_[out_base + 5].get(), descriptors_[out_base + 6].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnChunkKdaBwdFinalizeGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnChunkKdaBwdFinalize";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  std::string output_layout_;
  double scale_;
  double lower_bound_;
  int64_t chunk_size_;
  bool safe_gate_;
  bool use_gate_in_kernel_;
  bool use_exp2_;
  bool state_v_first_;
  bool use_beta_sigmoid_;
  bool allow_neg_eigval_;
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

std::vector<ms::Tensor> ChunkKdaBwdFinalize(
  const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &v, const ms::Tensor &gk, const ms::Tensor &raw_g,
  const ms::Tensor &beta, const ms::Tensor &a_log, const ms::Tensor &dt_bias, const ms::Tensor &akk,
  const ms::Tensor &v_new, const ms::Tensor &h, const ms::Tensor &dh, const ms::Tensor &dv_scan,
  const ms::Tensor &d_aqk, const ms::Tensor &dq_raw, const std::optional<ms::Tensor> &q_rstd,
  const std::optional<ms::Tensor> &k_rstd, const std::string &output_layout, double scale, double lower_bound,
  int64_t chunk_size, bool safe_gate, bool use_gate_in_kernel, bool use_exp2, bool state_v_first,
  bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, const HostInts &cu_seqlens, const HostInts &chunk_indices) {
  const auto &q_shape = q.shape();
  const bool rank3 = q_shape.size() == 3;
  const bool token_major = output_layout == "BSND" || output_layout == "TND";
  const size_t first = rank3 ? 0 : 1;
  // A token-major layout swaps the two token/head axes of the incoming shape.
  ShapeVector token_shape = q_shape;
  if (token_major) {
    std::swap(token_shape[first], token_shape[first + 1]);
  }
  const ShapeVector &qkv_shape = token_major ? token_shape : q_shape;
  ShapeVector beta_shape = token_shape;
  beta_shape.pop_back();
  ShapeVector gate_shape = token_shape;
  // d_beta/d_g follow output_layout minus the last dim; the standalone Finalize
  // path keeps rawTokenMajor=false, so only the output layout decides.
  auto dq = ms::Tensor(q.data_type(), qkv_shape);
  auto dk = ms::Tensor(q.data_type(), qkv_shape);
  auto dv = ms::Tensor(q.data_type(), qkv_shape);
  auto d_beta = ms::Tensor(beta.data_type(), beta_shape);
  auto d_g = ms::Tensor(raw_g.data_type(), gate_shape);
  auto d_a_log = ms::Tensor(ms::TypeId::kNumberTypeFloat32, a_log.shape());
  auto d_dt_bias = ms::Tensor(ms::TypeId::kNumberTypeFloat32, dt_bias.shape());
  auto runner = std::make_shared<FinalizeRunner>(
    output_layout, scale, lower_bound, chunk_size, safe_gate, use_gate_in_kernel, use_exp2, state_v_first,
    use_beta_sigmoid_in_kernel, allow_neg_eigval, cu_seqlens, chunk_indices);
  // Run() owns device-address preparation, so the rstd pair joins the input vector
  // only when it actually exists; an omitted pair stays omitted and CalcWorkspace
  // supplies the two null descriptors the ABI expects.
  std::vector<ms::Tensor> input_tensors = {q,   k,     v, gk, raw_g,   beta,  a_log, dt_bias,
                                           akk, v_new, h, dh, dv_scan, d_aqk, dq_raw};
  const bool has_rstd = q_rstd.has_value() && k_rstd.has_value();
  if (q_rstd.has_value() != k_rstd.has_value()) {
    MS_LOG(EXCEPTION) << "chunk_kda_bwd_finalize: q_rstd and k_rstd must appear together.";
  }
  if (has_rstd) {
    input_tensors.push_back(*q_rstd);
    input_tensors.push_back(*k_rstd);
  }
  std::vector<ms::Tensor> output_tensors = {dq, dk, dv, d_beta, d_g, d_a_log, d_dt_bias};
  runner->Run(input_tensors, output_tensors);
  // PyboostRunner::Call<7> passes this return value to the installed SDK's
  // multi-output SetPromise, which accepts std::vector<ms::Tensor>.
  return {dq, dk, dv, d_beta, d_g, d_a_log, d_dt_bias};
}

auto PyboostChunkKdaBwdFinalize(const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &v, const ms::Tensor &gk,
                                const ms::Tensor &raw_g, const ms::Tensor &beta, const ms::Tensor &a_log,
                                const ms::Tensor &dt_bias, const ms::Tensor &akk, const ms::Tensor &v_new,
                                const ms::Tensor &h, const ms::Tensor &dh, const ms::Tensor &dv_scan,
                                const ms::Tensor &d_aqk, const ms::Tensor &dq_raw,
                                const std::optional<ms::Tensor> &q_rstd, const std::optional<ms::Tensor> &k_rstd,
                                const std::string &output_layout, double scale, double lower_bound, int64_t chunk_size,
                                bool safe_gate, bool use_gate_in_kernel, bool use_exp2, bool state_v_first,
                                bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, const HostInts &cu_seqlens,
                                const HostInts &chunk_indices) {
  return ms::pynative::PyboostRunner::Call<7>(
    ChunkKdaBwdFinalize, q, k, v, gk, raw_g, beta, a_log, dt_bias, akk, v_new, h, dh, dv_scan, d_aqk, dq_raw, q_rstd,
    k_rstd, output_layout, scale, lower_bound, chunk_size, safe_gate, use_gate_in_kernel, use_exp2, state_v_first,
    use_beta_sigmoid_in_kernel, allow_neg_eigval, cu_seqlens, chunk_indices);
}
}  // namespace

namespace mindspore::msa::fla_npu {
void RegisterChunkKdaBwdFinalize(pybind11::module_ &module) {
  module.def("chunk_kda_bwd_finalize", &PyboostChunkKdaBwdFinalize, pybind11::arg("q"), pybind11::arg("k"),
             pybind11::arg("v"), pybind11::arg("gk"), pybind11::arg("raw_g"), pybind11::arg("beta"),
             pybind11::arg("a_log"), pybind11::arg("dt_bias"), pybind11::arg("akk"), pybind11::arg("v_new"),
             pybind11::arg("h"), pybind11::arg("dh"), pybind11::arg("dv_scan"), pybind11::arg("d_aqk"),
             pybind11::arg("dq_raw"), pybind11::arg("q_rstd"), pybind11::arg("k_rstd"), pybind11::arg("output_layout"),
             pybind11::arg("scale"), pybind11::arg("lower_bound"), pybind11::arg("chunk_size"),
             pybind11::arg("safe_gate"), pybind11::arg("use_gate_in_kernel"), pybind11::arg("use_exp2"),
             pybind11::arg("state_v_first"), pybind11::arg("use_beta_sigmoid_in_kernel"),
             pybind11::arg("allow_neg_eigval"), pybind11::arg("cu_seqlens"), pybind11::arg("chunk_indices"));
}
}  // namespace mindspore::msa::fla_npu
