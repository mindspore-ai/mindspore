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

// ACLNN role order: (cuSeqLensQ?, cuSeqLensK?, sequsedQ?, sequsedK?, cmpResidualK?), then the
// batch/sequence/head/topk scalars, the two char* layout attributes, the mask/compare scalars and
// the int32 metadata output.
constexpr size_t kRoleCount = 5;

// Metadata capacity, frozen to the upstream cann_ops_transformer torch bridge, which allocates a
// fixed 64-slot int32 schedule (SLI_KL_LOSS_GRAD_METADATA_SIZE).
constexpr int64_t kMetadataSize = 64;

// An absent optional arrives as an undefined Tensor: PyboostRunner skips it when preparing device
// addresses and this helper turns it into a genuine nullptr descriptor, which is how the ACLNN layer
// expresses "not provided". This build's AICPU planner reads the batch from the first provided
// input and misreads a shape-[0] descriptor as "provided with batch 0" (an empty schedule), so the
// nullptr form is the only one that works here, even though the upstream torch bridge passes
// empty-tensor placeholders from get_valid_tensor.
std::shared_ptr<ascend::aclTensor> SliKlGradMetaTensor(const ms::Tensor &tensor) {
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

class SliKlLossGradMetadataRunner final : public ms::pynative::PyboostRunner {
 public:
  SliKlLossGradMetadataRunner(int64_t batch_size, int64_t max_seqlen_q, int64_t max_seqlen_k, int64_t num_heads_q,
                              int64_t num_heads_k, int64_t head_dim, int64_t topk, std::string layout_q,
                              std::string layout_k, int64_t mask_mode, int64_t cmp_ratio)
      : PyboostRunner("SparseLightningIndexerKLLossGradMetadata"),
        batch_size_(batch_size),
        max_seqlen_q_(max_seqlen_q),
        max_seqlen_k_(max_seqlen_k),
        num_heads_q_(num_heads_q),
        num_heads_k_(num_heads_k),
        head_dim_(head_dim),
        topk_(topk),
        layout_q_(std::move(layout_q)),
        layout_k_(std::move(layout_k)),
        mask_mode_(mask_mode),
        cmp_ratio_(cmp_ratio) {}

  size_t CalcWorkspace() override {
    // Descriptors in ACLNN role order, keeping the nullptr descriptors of absent optionals.
    tensors_.reserve(kRoleCount + outputs().size());
    (void)std::transform(inputs().cbegin(), inputs().cend(), std::back_inserter(tensors_), SliKlGradMetaTensor);
    (void)std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(tensors_), SliKlGradMetaTensor);
    // Prototype mirrors the upstream torch bridge ACLNN_CMD argument order: five optional tensor
    // inputs, six batch/sequence/head/topk scalars, the two char* layout attributes, the two mask /
    // compare scalars, then the int32 output and the workspace/executor pair.
    using WorkspaceFunc = int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, int64_t, int64_t, int64_t,
                                  int64_t, int64_t, int64_t, int64_t, char *, char *, int64_t, int64_t,
                                  ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnSparseLightningIndexerKLLossGradMetadataGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnSparseLightningIndexerKLLossGradMetadataGetWorkspaceSize is unavailable. Install a "
                           "CANN release whose built-in opapi library exports SparseLightningIndexerKLLossGradMetadata; "
                           "the Python wrapping wheel alone does not supply this kernel.";
    }
    const auto &t = tensors_;
    // char* is non-const in the ABI; the strings are runner members and outlive this call.
    char *layout_q_ptr = const_cast<char *>(layout_q_.c_str());
    char *layout_k_ptr = const_cast<char *>(layout_k_.c_str());
    auto status = query(t[0].get(), t[1].get(), t[2].get(), t[3].get(), t[4].get(), batch_size_, max_seqlen_q_,
                        max_seqlen_k_, num_heads_q_, num_heads_k_, head_dim_, topk_, layout_q_ptr, layout_k_ptr,
                        mask_mode_, cmp_ratio_, t[5].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnSparseLightningIndexerKLLossGradMetadataGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnSparseLightningIndexerKLLossGradMetadata";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  int64_t batch_size_;
  int64_t max_seqlen_q_;
  int64_t max_seqlen_k_;
  int64_t num_heads_q_;
  int64_t num_heads_k_;
  int64_t head_dim_;
  int64_t topk_;
  std::string layout_q_;
  std::string layout_k_;
  int64_t mask_mode_;
  int64_t cmp_ratio_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<std::shared_ptr<ascend::aclTensor>> tensors_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

ms::Tensor SparseLightningIndexerKlLossGradMetadata(
  const std::optional<ms::Tensor> &cu_seqlens_q, const std::optional<ms::Tensor> &cu_seqlens_k,
  const std::optional<ms::Tensor> &seqused_q, const std::optional<ms::Tensor> &seqused_k,
  const std::optional<ms::Tensor> &cmp_residual_k, int64_t batch_size, int64_t max_seqlen_q,
  int64_t max_seqlen_k, int64_t num_heads_q, int64_t num_heads_k, int64_t head_dim, int64_t topk,
  const std::string &layout_q, const std::string &layout_k, int64_t mask_mode, int64_t cmp_ratio) {
  auto metadata = ms::Tensor(ms::TypeId::kNumberTypeInt32, ShapeVector{kMetadataSize});
  auto runner = std::make_shared<SliKlLossGradMetadataRunner>(batch_size, max_seqlen_q, max_seqlen_k, num_heads_q,
                                                              num_heads_k, head_dim, topk, layout_q, layout_k,
                                                              mask_mode, cmp_ratio);
  // PyboostRunner::Run takes a flat input vector; unsupplied optionals stay undefined and become
  // nullptr ACLNN descriptors in CalcWorkspace.
  runner->Run({cu_seqlens_q.value_or(ms::Tensor()), cu_seqlens_k.value_or(ms::Tensor()),
               seqused_q.value_or(ms::Tensor()), seqused_k.value_or(ms::Tensor()),
               cmp_residual_k.value_or(ms::Tensor())},
              {metadata});
  return metadata;
}

auto PyboostSparseLightningIndexerKlLossGradMetadata(
  const std::optional<ms::Tensor> &cu_seqlens_q, const std::optional<ms::Tensor> &cu_seqlens_k,
  const std::optional<ms::Tensor> &seqused_q, const std::optional<ms::Tensor> &seqused_k,
  const std::optional<ms::Tensor> &cmp_residual_k, int64_t batch_size, int64_t max_seqlen_q,
  int64_t max_seqlen_k, int64_t num_heads_q, int64_t num_heads_k, int64_t head_dim, int64_t topk,
  const std::string &layout_q, const std::string &layout_k, int64_t mask_mode, int64_t cmp_ratio) {
  return ms::pynative::PyboostRunner::Call<1>(
    SparseLightningIndexerKlLossGradMetadata, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, cmp_residual_k,
    batch_size, max_seqlen_q, max_seqlen_k, num_heads_q, num_heads_k, head_dim, topk, layout_q, layout_k, mask_mode,
    cmp_ratio);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterSparseLightningIndexerKlLossGradMetadata(pybind11::module_ &module) {
  module.def("sparse_lightning_indexer_kl_loss_grad_metadata", &PyboostSparseLightningIndexerKlLossGradMetadata,
             pybind11::arg("cu_seqlens_q"), pybind11::arg("cu_seqlens_k"), pybind11::arg("seqused_q"),
             pybind11::arg("seqused_k"), pybind11::arg("cmp_residual_k"), pybind11::arg("batch_size"),
             pybind11::arg("max_seqlen_q"), pybind11::arg("max_seqlen_k"), pybind11::arg("num_heads_q"),
             pybind11::arg("num_heads_k"), pybind11::arg("head_dim"), pybind11::arg("topk"),
             pybind11::arg("layout_q"), pybind11::arg("layout_k"), pybind11::arg("mask_mode"),
             pybind11::arg("cmp_ratio"));
}
}  // namespace mindspore::msa::cann_ops_transformer
