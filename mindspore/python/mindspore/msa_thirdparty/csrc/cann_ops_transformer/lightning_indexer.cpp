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
#include <iterator>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "cann_ops_transformer/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;

// An absent optional arrives as an undefined Tensor: PyboostRunner skips it when
// preparing device addresses and this runner turns it into a null ACLNN descriptor.
ms::Tensor Present(const std::optional<ms::Tensor> &tensor) { return tensor.value_or(ms::Tensor{}); }

// The LightningIndexerV2 OpDef declares FORMAT_ND for every tensor, and the
// upstream bridge allocates plain ND tensors, so every descriptor uses the
// logical shape as its storage shape with ACL_FORMAT_ND.
std::shared_ptr<ascend::aclTensor> IndexerTensor(const ms::Tensor &tensor) {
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

class LightningIndexerRunner final : public ms::pynative::PyboostRunner {
 public:
  LightningIndexerRunner(int64_t topk, int64_t max_seqlen_q, std::string layout_q, std::string layout_k,
                         int64_t mask_mode, int64_t cmp_ratio, int64_t return_value)
      : PyboostRunner("LightningIndexer"),
        topk_(topk),
        max_seqlen_q_(max_seqlen_q),
        layout_q_(std::move(layout_q)),
        layout_k_(std::move(layout_k)),
        mask_mode_(mask_mode),
        cmp_ratio_(cmp_ratio),
        return_value_(return_value) {}

  size_t CalcWorkspace() override {
    // inputs()[0..2] are q/k/w; inputs()[3..10] are the eight optional tensors.
    // An absent optional arrives undefined and becomes a null descriptor, which
    // is how the ACLNN spells "not provided".
    constexpr size_t kRequiredInputs = 3;
    for (size_t index = 0; index < inputs().size(); ++index) {
      const auto &input = inputs()[index];
      if (!input.is_defined() || input.tensor() == nullptr) {
        if (index < kRequiredInputs) {
          MS_LOG(EXCEPTION) << "lightning_indexer: required input " << index << " is undefined.";
        }
        descriptors_.emplace_back();
        continue;
      }
      descriptors_.push_back(IndexerTensor(input));
    }
    (void)std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(descriptors_), IndexerTensor);
    using WorkspaceFunc =
      int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, int64_t, int64_t, char *, char *, int64_t, int64_t,
              int64_t, const ascend::aclTensor *, const ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnLightningIndexerV2GetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnLightningIndexerV2GetWorkspaceSize is unavailable. Install a CANN release whose "
                           "libopapi_transformer.so exports LightningIndexerV2 (the cann_ops_transformer Python "
                           "wheel alone does not supply this kernel).";
    }
    auto status = query(descriptors_[0].get(), descriptors_[1].get(), descriptors_[2].get(), descriptors_[3].get(),
                        descriptors_[4].get(), descriptors_[5].get(), descriptors_[6].get(), descriptors_[7].get(),
                        descriptors_[8].get(), descriptors_[9].get(), descriptors_[10].get(), topk_, max_seqlen_q_,
                        layout_q_ptr(), layout_k_ptr(), mask_mode_, cmp_ratio_, return_value_, descriptors_[11].get(),
                        descriptors_[12].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnLightningIndexerV2GetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnLightningIndexerV2";
    // GetWorkspaceSize hands back an executor owned by the caller; the shared
    // third-party runner has no cache slot for it, so it must be destroyed once
    // the launch is submitted. MindSpore resolves this symbol from the same
    // opapi libraries used for the aclnn call.
    std::function<void()> release;
    static const auto destroy =
      reinterpret_cast<ascend::_aclDestroyAclOpExecutor>(ascend::GetOpApiFunc("aclDestroyAclOpExecutor"));
    if (destroy != nullptr && executor_ != nullptr) {
      auto executor = executor_;
      release = [executor]() { (void)destroy(executor); };
    }
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  int64_t topk_;
  int64_t max_seqlen_q_;
  std::string layout_q_;
  std::string layout_k_;
  int64_t mask_mode_;
  int64_t cmp_ratio_;
  int64_t return_value_;
  std::vector<std::shared_ptr<ascend::aclTensor>> descriptors_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};

  // aclnn borrows the char* only for the duration of the query call, but the
  // std::string itself must outlive it; these stay alive until LaunchKernel.
  char *layout_q_ptr() { return const_cast<char *>(layout_q_.c_str()); }
  char *layout_k_ptr() { return const_cast<char *>(layout_k_.c_str()); }
};

std::vector<ms::Tensor> LightningIndexer(
  const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &w, int64_t topk,
  const std::optional<ms::Tensor> &cu_seqlens_q, const std::optional<ms::Tensor> &cu_seqlens_k,
  const std::optional<ms::Tensor> &seqused_q, const std::optional<ms::Tensor> &seqused_k,
  const std::optional<ms::Tensor> &cmp_residual_k, const std::optional<ms::Tensor> &block_table,
  const std::optional<ms::Tensor> &output_idx_offset, const std::optional<ms::Tensor> &metadata,
  const std::string &layout_q, const std::string &layout_k, int64_t mask_mode, int64_t cmp_ratio, int64_t return_value,
  int64_t max_seqlen_q) {
  const ShapeVector &q_shape = q.shape();
  const ShapeVector &k_shape = k.shape();
  const bool key_token_major = layout_k == "TND";
  const bool values_returned = return_value == 1;
  // Mirrors the upstream bridge: BSND output is (B, S1, N2, topk), TND output is (T1, N2, topk).
  const int64_t key_head_num = key_token_major ? k_shape[1] : k_shape[2];
  ShapeVector out_shape;
  if (layout_q == "BSND") {
    out_shape = {q_shape[0], q_shape[1], key_head_num, topk};
  } else {
    out_shape = {q_shape[0], key_head_num, topk};
  }
  auto sparse_indices = ms::Tensor(ms::TypeId::kNumberTypeInt32, out_shape);
  auto sparse_values = values_returned ? ms::Tensor(ms::TypeId::kNumberTypeFloat32, out_shape)
                                       : ms::Tensor(ms::TypeId::kNumberTypeFloat32, ShapeVector{0});
  auto runner = std::make_shared<LightningIndexerRunner>(topk, max_seqlen_q, layout_q, layout_k, mask_mode, cmp_ratio,
                                                         return_value);
  std::vector<ms::Tensor> inputs = {q,
                                    k,
                                    w,
                                    Present(cu_seqlens_q),
                                    Present(cu_seqlens_k),
                                    Present(seqused_q),
                                    Present(seqused_k),
                                    Present(cmp_residual_k),
                                    Present(block_table),
                                    Present(output_idx_offset),
                                    Present(metadata)};
  std::vector<ms::Tensor> outputs = {sparse_indices, sparse_values};
  runner->Run(inputs, outputs);
  return {sparse_indices, sparse_values};
}

auto PyboostLightningIndexer(const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &w, int64_t topk,
                             const std::optional<ms::Tensor> &cu_seqlens_q,
                             const std::optional<ms::Tensor> &cu_seqlens_k, const std::optional<ms::Tensor> &seqused_q,
                             const std::optional<ms::Tensor> &seqused_k,
                             const std::optional<ms::Tensor> &cmp_residual_k,
                             const std::optional<ms::Tensor> &block_table,
                             const std::optional<ms::Tensor> &output_idx_offset,
                             const std::optional<ms::Tensor> &metadata, const std::string &layout_q,
                             const std::string &layout_k, int64_t mask_mode, int64_t cmp_ratio, int64_t return_value,
                             int64_t max_seqlen_q) {
  return ms::pynative::PyboostRunner::Call<2>(LightningIndexer, q, k, w, topk, cu_seqlens_q, cu_seqlens_k, seqused_q,
                                              seqused_k, cmp_residual_k, block_table, output_idx_offset, metadata,
                                              layout_q, layout_k, mask_mode, cmp_ratio, return_value, max_seqlen_q);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterLightningIndexer(pybind11::module_ &module) {
  module.def("lightning_indexer", &PyboostLightningIndexer, pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("w"),
             pybind11::arg("topk"), pybind11::arg("cu_seqlens_q"), pybind11::arg("cu_seqlens_k"),
             pybind11::arg("seqused_q"), pybind11::arg("seqused_k"), pybind11::arg("cmp_residual_k"),
             pybind11::arg("block_table"), pybind11::arg("output_idx_offset"), pybind11::arg("metadata"),
             pybind11::arg("layout_q"), pybind11::arg("layout_k"), pybind11::arg("mask_mode"),
             pybind11::arg("cmp_ratio"), pybind11::arg("return_value"), pybind11::arg("max_seqlen_q"));
}
}  // namespace mindspore::msa::cann_ops_transformer
