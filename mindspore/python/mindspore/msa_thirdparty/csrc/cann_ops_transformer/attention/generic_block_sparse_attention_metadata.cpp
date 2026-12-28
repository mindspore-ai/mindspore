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

// ACLNN role order: (sparseBlockIdx, sparseBlockCount, cuSeqLensQ?, cuSeqLensKv?, sequsedQ?,
// sequsedKv?), then the scalar attributes, then the int32 output.
constexpr size_t kRoleCount = 6;

// Metadata capacity, frozen to the upstream cann_ops_transformer python bridge, which
// allocates a fixed 1024-slot int32 schedule regardless of the SoC core count.
constexpr int64_t kMetadataCapacity = 1024;

// An absent optional arrives as an undefined Tensor: PyboostRunner skips it when preparing device
// addresses and this helper turns it into a genuine nullptr descriptor, which is how the ACLNN layer
// expresses "not provided".
std::shared_ptr<ascend::aclTensor> GbsaMetaTensor(const ms::Tensor &tensor) {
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

class GbsaMetadataRunner final : public ms::pynative::PyboostRunner {
 public:
  GbsaMetadataRunner(int64_t max_seqlen_q, int64_t max_seqlen_kv, int64_t num_heads_q, int64_t num_heads_kv,
                     int64_t head_dim, std::vector<int64_t> block_shape, std::string layout_q, std::string layout_kv,
                     int64_t layout_sparse_pattern, int64_t mask_mode, int64_t quant_mode, int64_t softmax_precision,
                     int64_t win_left, int64_t win_right, int64_t residual_block_mode, bool is_consistent_topk)
      : PyboostRunner("GenericBlockSparseAttentionMetadata"),
        max_seqlen_q_(max_seqlen_q),
        max_seqlen_kv_(max_seqlen_kv),
        num_heads_q_(num_heads_q),
        num_heads_kv_(num_heads_kv),
        head_dim_(head_dim),
        block_shape_(std::move(block_shape)),
        layout_q_(std::move(layout_q)),
        layout_kv_(std::move(layout_kv)),
        layout_sparse_pattern_(layout_sparse_pattern),
        mask_mode_(mask_mode),
        quant_mode_(quant_mode),
        softmax_precision_(softmax_precision),
        win_left_(win_left),
        win_right_(win_right),
        residual_block_mode_(residual_block_mode),
        is_consistent_topk_(is_consistent_topk) {}

  ~GbsaMetadataRunner() override {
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
    (void)std::transform(inputs().cbegin(), inputs().cend(), std::back_inserter(tensors_), GbsaMetaTensor);
    (void)std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(tensors_), GbsaMetaTensor);
    static const auto create_array =
      reinterpret_cast<ascend::_aclCreateIntArray>(ascend::GetOpApiFunc("aclCreateIntArray"));
    MS_EXCEPTION_IF_NULL(create_array);
    block_shape_array_ = create_array(block_shape_.data(), static_cast<uint64_t>(block_shape_.size()));
    MS_EXCEPTION_IF_NULL(block_shape_array_);
    // Prototype mirrors the upstream torch bridge ACLNN_CMD argument order: six tensor inputs, six
    // sequence/head scalars, the blockShape int array, the two char* layout attributes, six mask and
    // window scalars, then the int32 output and the workspace/executor pair.
    using WorkspaceFunc = int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  int64_t, int64_t, int64_t, int64_t, int64_t, const ascend::aclIntArray *, char *,
                                  char *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool,
                                  ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnGenericBlockSparseAttentionMetadataGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnGenericBlockSparseAttentionMetadataGetWorkspaceSize is unavailable. Install a CANN "
                           "release whose built-in opapi library exports GenericBlockSparseAttentionMetadata; the "
                           "Python wrapping wheel alone does not supply this kernel.";
    }
    const auto &t = tensors_;
    // char* is non-const in the ABI; the strings are runner members and outlive this call.
    char *layout_q_ptr = const_cast<char *>(layout_q_.c_str());
    char *layout_kv_ptr = const_cast<char *>(layout_kv_.c_str());
    auto status = query(t[0].get(), t[1].get(), t[2].get(), t[3].get(), t[4].get(), t[5].get(), max_seqlen_q_,
                        max_seqlen_kv_, num_heads_q_, num_heads_kv_, head_dim_, block_shape_array_, layout_q_ptr,
                        layout_kv_ptr, layout_sparse_pattern_, mask_mode_, quant_mode_, softmax_precision_, win_left_,
                        win_right_, residual_block_mode_, is_consistent_topk_, t[6].get(), &workspace_size_,
                        &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnGenericBlockSparseAttentionMetadataGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnGenericBlockSparseAttentionMetadata";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  int64_t max_seqlen_q_;
  int64_t max_seqlen_kv_;
  int64_t num_heads_q_;
  int64_t num_heads_kv_;
  int64_t head_dim_;
  std::vector<int64_t> block_shape_;
  std::string layout_q_;
  std::string layout_kv_;
  int64_t layout_sparse_pattern_;
  int64_t mask_mode_;
  int64_t quant_mode_;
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

ms::Tensor GenericBlockSparseAttentionMetadata(
  const ms::Tensor &sparse_block_idx, const ms::Tensor &sparse_block_count,
  const std::optional<ms::Tensor> &cu_seqlens_q, const std::optional<ms::Tensor> &cu_seqlens_kv,
  const std::optional<ms::Tensor> &seqused_q, const std::optional<ms::Tensor> &seqused_kv, int64_t max_seqlen_q,
  int64_t max_seqlen_kv, int64_t num_heads_q, int64_t num_heads_kv, int64_t head_dim,
  std::vector<int64_t> block_shape, const std::string &layout_q, const std::string &layout_kv,
  int64_t layout_sparse_pattern, int64_t mask_mode, int64_t quant_mode, int64_t softmax_precision, int64_t win_left,
  int64_t win_right, int64_t residual_block_mode, bool is_consistent_topk) {
  auto metadata = ms::Tensor(ms::TypeId::kNumberTypeInt32, ShapeVector{kMetadataCapacity});
  auto runner = std::make_shared<GbsaMetadataRunner>(max_seqlen_q, max_seqlen_kv, num_heads_q, num_heads_kv, head_dim,
                                                     std::move(block_shape), layout_q, layout_kv,
                                                     layout_sparse_pattern, mask_mode, quant_mode, softmax_precision,
                                                     win_left, win_right, residual_block_mode, is_consistent_topk);
  // PyboostRunner::Run takes a flat input vector; unsupplied optionals stay undefined and become
  // nullptr ACLNN descriptors in CalcWorkspace.
  runner->Run({sparse_block_idx, sparse_block_count, cu_seqlens_q.value_or(ms::Tensor()),
               cu_seqlens_kv.value_or(ms::Tensor()), seqused_q.value_or(ms::Tensor()),
               seqused_kv.value_or(ms::Tensor())},
              {metadata});
  return metadata;
}

auto PyboostGenericBlockSparseAttentionMetadata(
  const ms::Tensor &sparse_block_idx, const ms::Tensor &sparse_block_count,
  const std::optional<ms::Tensor> &cu_seqlens_q, const std::optional<ms::Tensor> &cu_seqlens_kv,
  const std::optional<ms::Tensor> &seqused_q, const std::optional<ms::Tensor> &seqused_kv, int64_t max_seqlen_q,
  int64_t max_seqlen_kv, int64_t num_heads_q, int64_t num_heads_kv, int64_t head_dim,
  std::vector<int64_t> block_shape, const std::string &layout_q, const std::string &layout_kv,
  int64_t layout_sparse_pattern, int64_t mask_mode, int64_t quant_mode, int64_t softmax_precision, int64_t win_left,
  int64_t win_right, int64_t residual_block_mode, bool is_consistent_topk) {
  // Only is_defined()-style checks are safe here: they read the holder pointer without materializing
  // the tensor. Everything that needs a dtype or shape belongs in GenericBlockSparseAttentionMetadata.
  if (!sparse_block_idx.is_defined() || !sparse_block_count.is_defined()) {
    MS_LOG(EXCEPTION) << "generic_block_sparse_attention_metadata: sparse_block_idx and sparse_block_count must be "
                         "defined Tensors.";
  }
  return ms::pynative::PyboostRunner::Call<1>(
    GenericBlockSparseAttentionMetadata, sparse_block_idx, sparse_block_count, cu_seqlens_q, cu_seqlens_kv, seqused_q,
    seqused_kv, max_seqlen_q, max_seqlen_kv, num_heads_q, num_heads_kv, head_dim, std::move(block_shape), layout_q,
    layout_kv, layout_sparse_pattern, mask_mode, quant_mode, softmax_precision, win_left, win_right,
    residual_block_mode, is_consistent_topk);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterGenericBlockSparseAttentionMetadata(pybind11::module_ &module) {
  module.def("generic_block_sparse_attention_metadata", &PyboostGenericBlockSparseAttentionMetadata,
             pybind11::arg("sparse_block_idx"), pybind11::arg("sparse_block_count"), pybind11::arg("cu_seqlens_q"),
             pybind11::arg("cu_seqlens_kv"), pybind11::arg("seqused_q"), pybind11::arg("seqused_kv"),
             pybind11::arg("max_seqlen_q"), pybind11::arg("max_seqlen_kv"), pybind11::arg("num_heads_q"),
             pybind11::arg("num_heads_kv"), pybind11::arg("head_dim"), pybind11::arg("block_shape"),
             pybind11::arg("layout_q"), pybind11::arg("layout_kv"), pybind11::arg("layout_sparse_pattern"),
             pybind11::arg("mask_mode"), pybind11::arg("quant_mode"), pybind11::arg("softmax_precision"),
             pybind11::arg("win_left"), pybind11::arg("win_right"), pybind11::arg("residual_block_mode"),
             pybind11::arg("is_consistent_topk"));
}
}  // namespace mindspore::msa::cann_ops_transformer
