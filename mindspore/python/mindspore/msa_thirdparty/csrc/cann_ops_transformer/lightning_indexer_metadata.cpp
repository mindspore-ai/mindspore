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

#include <array>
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

// The component ABI, rather than the SoC or toolkit version, owns this size.
// ops-transformer 9.2.0, 9.2.1 and pinned 0b08075 use 1024 slots (36/72 cores);
// the official v9.3.0-beta.1 release line uses 2048 slots (80/80 cores).
int64_t MetadataCapacity() {
  using VersionFunc = int (*)(char *, char *);
  static const auto query = reinterpret_cast<VersionFunc>(ascend::GetOpApiFunc("aclsysGetVersionStr"));
  if (query == nullptr) {
    MS_LOG(EXCEPTION) << "LightningIndexer metadata requires aclsysGetVersionStr for the ops_transformer ABI.";
  }
  char component[] = "ops_transformer";
  std::array<char, 128> version{};  // ACL_PKG_VERSION_MAX_SIZE
  const auto status = query(component, version.data());
  if (status != 0) {
    MS_LOG(EXCEPTION) << "Cannot query ops_transformer component version: " << status;
  }
  const std::string release(version.data());
  if (release == "9.2.0" || release.rfind("9.2.0-", 0) == 0 || release == "9.2.1" || release.rfind("9.2.1-", 0) == 0) {
    return 1024;
  }
  // Keep the release version and its prereleases on the same 9.3.0 ABI;
  // do not reject 9.3.0 simply because it no longer carries a beta suffix.
  if (release == "9.3.0" || release.rfind("9.3.0-", 0) == 0) {
    return 2048;
  }
  MS_LOG(EXCEPTION) << "Unrecognized ops_transformer metadata ABI for component " << release
                    << "; expected the 9.2.0, 9.2.1 or 9.3.0 release line.";
}

// Descriptor roles in ACLNN argument order; also the order of the runner inputs.
enum MetadataRole : size_t {
  kCuSeqlensQ = 0,
  kCuSeqlensK = 1,
  kSequsedQ = 2,
  kSequsedK = 3,
  kCmpResidualK = 4,
  kRoleCount = 5
};

// Every descriptor is int32 with a single logical rank, declared as ND.
std::shared_ptr<ascend::aclTensor> MetadataTensor(const ms::Tensor &tensor) {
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

// An absent optional input stays a genuine nullptr, which is how ACLNN expresses
// "not provided"; only real tensors reach the runner input list.
std::vector<ms::Tensor> DefinedOptionalTensors(const std::optional<ms::Tensor> &cu_seqlens_q,
                                               const std::optional<ms::Tensor> &cu_seqlens_k,
                                               const std::optional<ms::Tensor> &seqused_q,
                                               const std::optional<ms::Tensor> &seqused_k,
                                               const std::optional<ms::Tensor> &cmp_residual_k,
                                               std::vector<int64_t> *present) {
  std::vector<ms::Tensor> tensors;
  const std::array<const std::optional<ms::Tensor> *, kRoleCount> roles{&cu_seqlens_q, &cu_seqlens_k, &seqused_q,
                                                                        &seqused_k, &cmp_residual_k};
  for (size_t role = 0; role < kRoleCount; ++role) {
    if (roles[role]->has_value() && roles[role]->value().is_defined()) {
      present->push_back(static_cast<int64_t>(role));
      tensors.emplace_back(roles[role]->value());
    }
  }
  return tensors;
}

class LightningIndexerMetadataRunner final : public ms::pynative::PyboostRunner {
 public:
  LightningIndexerMetadataRunner(std::vector<int64_t> present, int64_t num_heads_q, int64_t num_heads_k,
                                 int64_t head_dim, int64_t topk, int64_t batch_size, int64_t max_seqlen_q,
                                 int64_t max_seqlen_k, std::string layout_q, std::string layout_k, int64_t mask_mode,
                                 int64_t cmp_ratio)
      : PyboostRunner("LightningIndexerMetadata"),
        present_(std::move(present)),
        num_heads_q_(num_heads_q),
        num_heads_k_(num_heads_k),
        head_dim_(head_dim),
        topk_(topk),
        batch_size_(batch_size),
        max_seqlen_q_(max_seqlen_q),
        max_seqlen_k_(max_seqlen_k),
        layout_q_(std::move(layout_q)),
        layout_k_(std::move(layout_k)),
        mask_mode_(mask_mode),
        cmp_ratio_(cmp_ratio) {}

  size_t CalcWorkspace() override {
    // Inputs are in ACLNN role order, so slot i is the i-th present role. Keeping the
    // descriptors here covers device addresses for every provided optional input.
    for (size_t slot = 0; slot < present_.size(); ++slot) {
      descriptors_[static_cast<size_t>(present_[slot])] = MetadataTensor(inputs()[slot]);
    }
    metadata_ = MetadataTensor(outputs()[0]);
    // Prototypes copied from the installed aclnn/aclnn_lightning_indexer_v2_metadata.h.
    using WorkspaceFunc = int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, int64_t, int64_t, int64_t,
                                  int64_t, int64_t, int64_t, int64_t, char *, char *, int64_t, int64_t,
                                  const ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnLightningIndexerV2MetadataGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnLightningIndexerV2MetadataGetWorkspaceSize is unavailable. Install a CANN release "
                           "that ships the ops-transformer LightningIndexerV2Metadata AI CPU operator.";
    }
    // char* is non-const in the ABI; the strings are runner members and outlive this call.
    auto status = query(descriptors_[kCuSeqlensQ].get(), descriptors_[kCuSeqlensK].get(), descriptors_[kSequsedQ].get(),
                        descriptors_[kSequsedK].get(), descriptors_[kCmpResidualK].get(), num_heads_q_, num_heads_k_,
                        head_dim_, topk_, batch_size_, max_seqlen_q_, max_seqlen_k_, layout_q_.data(), layout_k_.data(),
                        mask_mode_, cmp_ratio_, metadata_.get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnLightningIndexerV2MetadataGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnLightningIndexerV2Metadata";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  std::vector<int64_t> present_;
  int64_t num_heads_q_;
  int64_t num_heads_k_;
  int64_t head_dim_;
  int64_t topk_;
  int64_t batch_size_;
  int64_t max_seqlen_q_;
  int64_t max_seqlen_k_;
  std::string layout_q_;
  std::string layout_k_;
  int64_t mask_mode_;
  int64_t cmp_ratio_;
  std::array<std::shared_ptr<ascend::aclTensor>, kRoleCount> descriptors_{};
  std::shared_ptr<ascend::aclTensor> metadata_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

ms::Tensor LightningIndexerMetadata(const std::optional<ms::Tensor> &cu_seqlens_q,
                                    const std::optional<ms::Tensor> &cu_seqlens_k,
                                    const std::optional<ms::Tensor> &seqused_q,
                                    const std::optional<ms::Tensor> &seqused_k,
                                    const std::optional<ms::Tensor> &cmp_residual_k, int64_t num_heads_q,
                                    int64_t num_heads_k, int64_t head_dim, int64_t topk, int64_t batch_size,
                                    int64_t max_seqlen_q, int64_t max_seqlen_k, const std::string &layout_q,
                                    const std::string &layout_k, int64_t mask_mode, int64_t cmp_ratio) {
  std::vector<int64_t> present;
  auto inputs = DefinedOptionalTensors(cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, cmp_residual_k, &present);
  auto output = ms::Tensor(ms::TypeId::kNumberTypeInt32, ShapeVector{MetadataCapacity()});
  auto runner = std::make_shared<LightningIndexerMetadataRunner>(std::move(present), num_heads_q, num_heads_k, head_dim,
                                                                 topk, batch_size, max_seqlen_q, max_seqlen_k, layout_q,
                                                                 layout_k, mask_mode, cmp_ratio);
  runner->Run(inputs, {output});
  return output;
}

pybind11::object PyboostLightningIndexerMetadata(
  const std::optional<ms::Tensor> &cu_seqlens_q, const std::optional<ms::Tensor> &cu_seqlens_k,
  const std::optional<ms::Tensor> &seqused_q, const std::optional<ms::Tensor> &seqused_k,
  const std::optional<ms::Tensor> &cmp_residual_k, int64_t num_heads_q, int64_t num_heads_k, int64_t head_dim,
  int64_t topk, int64_t batch_size, int64_t max_seqlen_q, int64_t max_seqlen_k, std::string layout_q,
  std::string layout_k, int64_t mask_mode, int64_t cmp_ratio) {
  // Individual arguments (not a struct) let PyBoost convert every real optional
  // tensor from a stub node before the runner consumes it.
  return ms::pynative::PyboostRunner::Call<1>(LightningIndexerMetadata, cu_seqlens_q, cu_seqlens_k, seqused_q,
                                              seqused_k, cmp_residual_k, num_heads_q, num_heads_k, head_dim, topk,
                                              batch_size, max_seqlen_q, max_seqlen_k, std::move(layout_q),
                                              std::move(layout_k), mask_mode, cmp_ratio);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterLightningIndexerMetadata(pybind11::module_ &module) {
  module.def("lightning_indexer_metadata", &PyboostLightningIndexerMetadata, pybind11::arg("cu_seqlens_q"),
             pybind11::arg("cu_seqlens_k"), pybind11::arg("seqused_q"), pybind11::arg("seqused_k"),
             pybind11::arg("cmp_residual_k"), pybind11::arg("num_heads_q"), pybind11::arg("num_heads_k"),
             pybind11::arg("head_dim"), pybind11::arg("topk"), pybind11::arg("batch_size"),
             pybind11::arg("max_seqlen_q"), pybind11::arg("max_seqlen_k"), pybind11::arg("layout_q"),
             pybind11::arg("layout_k"), pybind11::arg("mask_mode"), pybind11::arg("cmp_ratio"));
}
}  // namespace mindspore::msa::cann_ops_transformer
