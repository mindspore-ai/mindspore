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

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "cann_ops_transformer/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;

// ACLNN role order: (query, key, value, dout, out, lse, sparseBlockIdx, sparseBlockCount, metadata?,
// attenMask?, cuSeqLensQ?, cuSeqLensKv?, sequsedQ?, sequsedKv?), then outputs (dQuery, dKey, dValue).
constexpr size_t kRoleCount = 14;

// An absent optional arrives as an undefined Tensor: PyboostRunner skips it when preparing device
// addresses and this helper turns it into a genuine nullptr descriptor, which is how the ACLNN layer
// expresses "not provided".
std::shared_ptr<ascend::aclTensor> GbsaGradTensor(const ms::Tensor &tensor) {
  if (!tensor.is_defined()) {
    return nullptr;
  }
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

class GbsaGradRunner final : public ms::pynative::PyboostRunner {
 public:
  GbsaGradRunner(std::vector<int64_t> block_shape, std::string layout_q, std::string layout_kv,
                 int64_t layout_sparse_pattern, double softmax_scale, int64_t mask_mode, int64_t softmax_precision,
                 int64_t win_left, int64_t win_right, int64_t residual_block_mode, bool is_consistent_topk)
      : PyboostRunner("GenericBlockSparseAttentionGrad"),
        block_shape_(std::move(block_shape)),
        layout_q_(std::move(layout_q)),
        layout_kv_(std::move(layout_kv)),
        layout_sparse_pattern_(layout_sparse_pattern),
        softmax_scale_(softmax_scale),
        mask_mode_(mask_mode),
        softmax_precision_(softmax_precision),
        win_left_(win_left),
        win_right_(win_right),
        residual_block_mode_(residual_block_mode),
        is_consistent_topk_(is_consistent_topk) {}

  ~GbsaGradRunner() override {
    if (block_shape_array_ != nullptr) {
      static const auto destroy = reinterpret_cast<ascend::_aclDestroyIntArray>(ascend::GetOpApiFunc(
        "aclDestroyIntArray"));
      if (destroy != nullptr) {
        (void)destroy(block_shape_array_);
      }
      block_shape_array_ = nullptr;
    }
  }

  size_t CalcWorkspace() override {
    // Descriptors in ACLNN role order, keeping the device addresses of every provided optional.
    tensors_.reserve(kRoleCount + outputs().size());
    (void)std::transform(inputs().cbegin(), inputs().cend(), std::back_inserter(tensors_), GbsaGradTensor);
    (void)std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(tensors_), GbsaGradTensor);
    static const auto create_array =
      reinterpret_cast<ascend::_aclCreateIntArray>(ascend::GetOpApiFunc("aclCreateIntArray"));
    MS_EXCEPTION_IF_NULL(create_array);
    block_shape_array_ = create_array(block_shape_.data(), static_cast<uint64_t>(block_shape_.size()));
    MS_EXCEPTION_IF_NULL(block_shape_array_);
    // Prototype copied from the installed aclnn contract: fourteen tensor inputs, the blockShape int
    // array, the two char* layout attributes, eight scalar attributes, three outputs, then the
    // workspace/executor pair.
    using WorkspaceFunc = int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclIntArray *,
                                  char *, char *, int64_t, double, int64_t, int64_t, int64_t, int64_t, int64_t,
                                  bool, ascend::aclTensor *, ascend::aclTensor *, ascend::aclTensor *, uint64_t *,
                                  ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnGenericBlockSparseAttentionGradGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnGenericBlockSparseAttentionGradGetWorkspaceSize is unavailable. Install a CANN "
                           "release whose built-in opapi library exports GenericBlockSparseAttentionGrad; the "
                           "Python wrapping wheel alone does not supply this kernel.";
    }
    const auto &t = tensors_;
    // char* is non-const in the ABI; the strings are runner members and outlive this call.
    char *layout_q_ptr = const_cast<char *>(layout_q_.c_str());
    char *layout_kv_ptr = const_cast<char *>(layout_kv_.c_str());
    auto status = query(t[0].get(), t[1].get(), t[2].get(), t[3].get(), t[4].get(), t[5].get(), t[6].get(), t[7].get(),
                        t[8].get(), t[9].get(), t[10].get(), t[11].get(), t[12].get(), t[13].get(),
                        block_shape_array_, layout_q_ptr, layout_kv_ptr, layout_sparse_pattern_, softmax_scale_,
                        mask_mode_, softmax_precision_, win_left_, win_right_, residual_block_mode_,
                        is_consistent_topk_, t[14].get(), t[15].get(), t[16].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnGenericBlockSparseAttentionGradGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnGenericBlockSparseAttentionGrad";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  std::vector<int64_t> block_shape_;
  std::string layout_q_;
  std::string layout_kv_;
  int64_t layout_sparse_pattern_;
  double softmax_scale_;
  int64_t mask_mode_;
  int64_t softmax_precision_;
  int64_t win_left_;
  int64_t win_right_;
  int64_t residual_block_mode_;
  bool is_consistent_topk_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<std::shared_ptr<ascend::aclTensor>> tensors_;
  ascend::aclIntArray *block_shape_array_{nullptr};
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

std::vector<ms::Tensor> GenericBlockSparseAttentionGrad(
  const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &v, const ms::Tensor &dout, const ms::Tensor &attn_out,
  const ms::Tensor &softmax_lse, const ms::Tensor &sparse_block_idx, const ms::Tensor &sparse_block_count,
  const std::optional<ms::Tensor> &metadata, const std::optional<ms::Tensor> &attn_mask,
  const std::optional<ms::Tensor> &cu_seqlens_q, const std::optional<ms::Tensor> &cu_seqlens_kv,
  const std::optional<ms::Tensor> &seqused_q, const std::optional<ms::Tensor> &seqused_kv,
  std::vector<int64_t> block_shape, const std::string &layout_q, const std::string &layout_kv,
  int64_t layout_sparse_pattern, double softmax_scale, int64_t mask_mode, int64_t softmax_precision, int64_t win_left,
  int64_t win_right, int64_t residual_block_mode, bool is_consistent_topk) {
  // Gradient tensors mirror their forward inputs, exactly like the upstream bridge (empty_like).
  auto d_query = ms::Tensor(q.data_type(), q.shape());
  auto d_key = ms::Tensor(k.data_type(), k.shape());
  auto d_value = ms::Tensor(v.data_type(), v.shape());
  auto runner = std::make_shared<GbsaGradRunner>(std::move(block_shape), layout_q, layout_kv, layout_sparse_pattern,
                                                 softmax_scale, mask_mode, softmax_precision, win_left, win_right,
                                                 residual_block_mode, is_consistent_topk);
  // PyboostRunner::Run takes a flat input vector; unsupplied optionals stay undefined and become
  // nullptr ACLNN descriptors in CalcWorkspace.
  runner->Run({q, k, v, dout, attn_out, softmax_lse, sparse_block_idx, sparse_block_count,
               metadata.value_or(ms::Tensor()), attn_mask.value_or(ms::Tensor()),
               cu_seqlens_q.value_or(ms::Tensor()), cu_seqlens_kv.value_or(ms::Tensor()),
               seqused_q.value_or(ms::Tensor()), seqused_kv.value_or(ms::Tensor())},
              {d_query, d_key, d_value});
  return {d_query, d_key, d_value};
}

auto PyboostGenericBlockSparseAttentionGrad(
  const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &v, const ms::Tensor &dout, const ms::Tensor &attn_out,
  const ms::Tensor &softmax_lse, const ms::Tensor &sparse_block_idx, const ms::Tensor &sparse_block_count,
  const std::optional<ms::Tensor> &metadata, const std::optional<ms::Tensor> &attn_mask,
  const std::optional<ms::Tensor> &cu_seqlens_q, const std::optional<ms::Tensor> &cu_seqlens_kv,
  const std::optional<ms::Tensor> &seqused_q, const std::optional<ms::Tensor> &seqused_kv,
  std::vector<int64_t> block_shape, const std::string &layout_q, const std::string &layout_kv,
  int64_t layout_sparse_pattern, double softmax_scale, int64_t mask_mode, int64_t softmax_precision, int64_t win_left,
  int64_t win_right, int64_t residual_block_mode, bool is_consistent_topk) {
  // Only is_defined()-style checks are safe here: they read the holder pointer without materializing
  // the tensor. Everything that needs a dtype or shape belongs in GenericBlockSparseAttentionGrad.
  if (!q.is_defined() || !k.is_defined() || !v.is_defined() || !dout.is_defined() || !attn_out.is_defined() ||
      !softmax_lse.is_defined() || !sparse_block_idx.is_defined() || !sparse_block_count.is_defined()) {
    MS_LOG(EXCEPTION) << "generic_block_sparse_attention_grad: q, k, v, dout, attn_out, softmax_lse, sparse_block_idx "
                         "and sparse_block_count must be defined Tensors.";
  }
  return ms::pynative::PyboostRunner::Call<3>(
    GenericBlockSparseAttentionGrad, q, k, v, dout, attn_out, softmax_lse, sparse_block_idx, sparse_block_count,
    metadata, attn_mask, cu_seqlens_q, cu_seqlens_kv, seqused_q, seqused_kv, std::move(block_shape), layout_q,
    layout_kv, layout_sparse_pattern, softmax_scale, mask_mode, softmax_precision, win_left, win_right,
    residual_block_mode, is_consistent_topk);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterGenericBlockSparseAttentionGrad(pybind11::module_ &module) {
  module.def("generic_block_sparse_attention_grad", &PyboostGenericBlockSparseAttentionGrad, pybind11::arg("q"),
             pybind11::arg("k"), pybind11::arg("v"), pybind11::arg("dout"), pybind11::arg("attn_out"),
             pybind11::arg("softmax_lse"), pybind11::arg("sparse_block_idx"), pybind11::arg("sparse_block_count"),
             pybind11::arg("metadata"), pybind11::arg("attn_mask"), pybind11::arg("cu_seqlens_q"),
             pybind11::arg("cu_seqlens_kv"), pybind11::arg("seqused_q"), pybind11::arg("seqused_kv"),
             pybind11::arg("block_shape"), pybind11::arg("layout_q"), pybind11::arg("layout_kv"),
             pybind11::arg("layout_sparse_pattern"), pybind11::arg("softmax_scale"), pybind11::arg("mask_mode"),
             pybind11::arg("softmax_precision"), pybind11::arg("win_left"), pybind11::arg("win_right"),
             pybind11::arg("residual_block_mode"), pybind11::arg("is_consistent_topk"));
}
}  // namespace mindspore::msa::cann_ops_transformer
