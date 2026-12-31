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

// ACLNN role order: (q, k, w, sparseIndices, attnSoftmaxL1Norm, cuSeqLensQ?, cuSeqLensK?, sequsedQ?,
// sequsedK?, cmpResidualK?, metadata?), then the two char* layout attributes and the mask/compare
// scalars, then the four outputs (dq, dk, dw, softmaxOut).
constexpr size_t kRequiredCount = 5;
constexpr size_t kOptionalCount = 6;

// An absent optional arrives as an undefined Tensor: PyboostRunner skips it when preparing device
// addresses and this helper turns it into a genuine nullptr descriptor, which is how the ACLNN layer
// expresses "not provided" for this operator (the upstream torch bridge forwards the c10::optional
// straight into ACLNN_CMD).
std::shared_ptr<ascend::aclTensor> SliKlGradTensor(const ms::Tensor &tensor) {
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

class SliKlLossGradRunner final : public ms::pynative::PyboostRunner {
 public:
  SliKlLossGradRunner(std::string layout_q, std::string layout_k, int64_t mask_mode, int64_t cmp_ratio)
      : PyboostRunner("SparseLightningIndexerKLLossGrad"),
        layout_q_(std::move(layout_q)),
        layout_k_(std::move(layout_k)),
        mask_mode_(mask_mode),
        cmp_ratio_(cmp_ratio) {}

  size_t CalcWorkspace() override {
    // Descriptors in ACLNN role order, keeping the nullptr descriptors of absent optionals.
    tensors_.reserve(kRequiredCount + kOptionalCount + outputs().size());
    (void)std::transform(inputs().cbegin(), inputs().cend(), std::back_inserter(tensors_), SliKlGradTensor);
    (void)std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(tensors_), SliKlGradTensor);
    // Prototype copied from the upstream torch bridge ACLNN_CMD argument order: eleven tensor inputs
    // (five required, six optional), the two char* layout attributes, two scalar attributes, four
    // outputs, then the workspace/executor pair.
    using WorkspaceFunc = int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, char *, char *, int64_t,
                                  int64_t, ascend::aclTensor *, ascend::aclTensor *, ascend::aclTensor *,
                                  ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnSparseLightningIndexerKLLossGradGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnSparseLightningIndexerKLLossGradGetWorkspaceSize is unavailable. Install a CANN "
                           "release whose built-in opapi library exports SparseLightningIndexerKLLossGrad; the "
                           "Python wrapping wheel alone does not supply this kernel.";
    }
    const auto &t = tensors_;
    // char* is non-const in the ABI; the strings are runner members and outlive this call.
    char *layout_q_ptr = const_cast<char *>(layout_q_.c_str());
    char *layout_k_ptr = const_cast<char *>(layout_k_.c_str());
    auto status = query(t[0].get(), t[1].get(), t[2].get(), t[3].get(), t[4].get(), t[5].get(), t[6].get(), t[7].get(),
                        t[8].get(), t[9].get(), t[10].get(), layout_q_ptr, layout_k_ptr, mask_mode_, cmp_ratio_,
                        t[11].get(), t[12].get(), t[13].get(), t[14].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnSparseLightningIndexerKLLossGradGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnSparseLightningIndexerKLLossGrad";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  std::string layout_q_;
  std::string layout_k_;
  int64_t mask_mode_;
  int64_t cmp_ratio_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<std::shared_ptr<ascend::aclTensor>> tensors_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

std::vector<ms::Tensor> SparseLightningIndexerKlLossGrad(
  const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &w, const ms::Tensor &sparse_indices,
  const ms::Tensor &attn_softmax_l1_norm, const std::optional<ms::Tensor> &cu_seqlens_q,
  const std::optional<ms::Tensor> &cu_seqlens_k, const std::optional<ms::Tensor> &seqused_q,
  const std::optional<ms::Tensor> &seqused_k, const std::optional<ms::Tensor> &cmp_residual_k,
  const std::optional<ms::Tensor> &metadata, const std::string &layout_q, const std::string &layout_k,
  int64_t mask_mode, int64_t cmp_ratio) {
  // Gradient tensors mirror their inputs, exactly like the upstream bridge (empty_like); dw and
  // softmax_out keep the float32 dtype of their input templates.
  auto d_query = ms::Tensor(q.data_type(), q.shape());
  auto d_key = ms::Tensor(k.data_type(), k.shape());
  auto d_weight = ms::Tensor(w.data_type(), w.shape());
  auto softmax_out = ms::Tensor(attn_softmax_l1_norm.data_type(), attn_softmax_l1_norm.shape());
  auto runner = std::make_shared<SliKlLossGradRunner>(layout_q, layout_k, mask_mode, cmp_ratio);
  // PyboostRunner::Run takes a flat input vector; unsupplied optionals stay undefined and become
  // nullptr ACLNN descriptors in CalcWorkspace.
  runner->Run({q, k, w, sparse_indices, attn_softmax_l1_norm, cu_seqlens_q.value_or(ms::Tensor()),
               cu_seqlens_k.value_or(ms::Tensor()), seqused_q.value_or(ms::Tensor()),
               seqused_k.value_or(ms::Tensor()), cmp_residual_k.value_or(ms::Tensor()),
               metadata.value_or(ms::Tensor())},
              {d_query, d_key, d_weight, softmax_out});
  return {d_query, d_key, d_weight, softmax_out};
}

auto PyboostSparseLightningIndexerKlLossGrad(
  const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &w, const ms::Tensor &sparse_indices,
  const ms::Tensor &attn_softmax_l1_norm, const std::optional<ms::Tensor> &cu_seqlens_q,
  const std::optional<ms::Tensor> &cu_seqlens_k, const std::optional<ms::Tensor> &seqused_q,
  const std::optional<ms::Tensor> &seqused_k, const std::optional<ms::Tensor> &cmp_residual_k,
  const std::optional<ms::Tensor> &metadata, const std::string &layout_q, const std::string &layout_k,
  int64_t mask_mode, int64_t cmp_ratio) {
  // Only is_defined()-style checks are safe here: they read the holder pointer without materializing
  // the tensor. Everything that needs a dtype or shape belongs in SparseLightningIndexerKlLossGrad.
  if (!q.is_defined() || !k.is_defined() || !w.is_defined() || !sparse_indices.is_defined() ||
      !attn_softmax_l1_norm.is_defined()) {
    MS_LOG(EXCEPTION) << "sparse_lightning_indexer_kl_loss_grad: q, k, w, sparse_indices and attn_softmax_l1_norm "
                         "must be defined Tensors.";
  }
  return ms::pynative::PyboostRunner::Call<4>(
    SparseLightningIndexerKlLossGrad, q, k, w, sparse_indices, attn_softmax_l1_norm, cu_seqlens_q, cu_seqlens_k,
    seqused_q, seqused_k, cmp_residual_k, metadata, layout_q, layout_k, mask_mode, cmp_ratio);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterSparseLightningIndexerKlLossGrad(pybind11::module_ &module) {
  module.def("sparse_lightning_indexer_kl_loss_grad", &PyboostSparseLightningIndexerKlLossGrad, pybind11::arg("q"),
             pybind11::arg("k"), pybind11::arg("w"), pybind11::arg("sparse_indices"),
             pybind11::arg("attn_softmax_l1_norm"), pybind11::arg("cu_seqlens_q"), pybind11::arg("cu_seqlens_k"),
             pybind11::arg("seqused_q"), pybind11::arg("seqused_k"), pybind11::arg("cmp_residual_k"),
             pybind11::arg("metadata"), pybind11::arg("layout_q"), pybind11::arg("layout_k"),
             pybind11::arg("mask_mode"), pybind11::arg("cmp_ratio"));
}
}  // namespace mindspore::msa::cann_ops_transformer
