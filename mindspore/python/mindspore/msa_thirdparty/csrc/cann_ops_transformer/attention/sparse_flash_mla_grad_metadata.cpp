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
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "acl/acl_base_rt.h"  // NOLINT(build/include_subdir) -- aclrtGetSocName for the Ascend950-family gate
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "cann_ops_transformer/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;

// ACLNN role order is (cuSeqlensQ?, cuSeqlensOriKv?, cuSeqlensCmpKv?, sequsedQ?, sequsedOriKv?,
// sequsedCmpKv?, cmpResidualKv?, oriTopkLength?, cmpTopkLength?), then the int32 output.
constexpr size_t kRoleCount = 9;

// Capacity frozen to the upstream torch bridge (SMLAG_METADATA_SIZE): a fixed 1024-slot int32
// schedule regardless of the SoC core count.
constexpr int64_t kMetadataCapacity = 1024;

// The upstream torch bridge gates the grad-metadata planner (and the metadata input of the grad
// operator) to the Ascend950 family; elsewhere the planner yields an undefined tensor and the grad
// clears the metadata slot. This bridge mirrors both behaviors with the same SoC-name check.
bool IsAscend950Family() {
  const char *soc_name = aclrtGetSocName();
  if (soc_name == nullptr) {
    return false;
  }
  return std::strstr(soc_name, "Ascend950") != nullptr || std::strstr(soc_name, "Ascend350") != nullptr ||
         std::strstr(soc_name, "Ascend960") != nullptr;
}

// An absent optional arrives as an undefined Tensor: PyboostRunner skips it when preparing device
// addresses and this helper turns it into a genuine nullptr descriptor, which is how the ACLNN layer
// expresses "not provided".
std::shared_ptr<ascend::aclTensor> SmlaGradMetaTensor(const ms::Tensor &tensor) {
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

class SmlaGradMetadataRunner final : public ms::pynative::PyboostRunner {
 public:
  SmlaGradMetadataRunner(int64_t num_heads_q, int64_t num_heads_kv, int64_t head_dim, int64_t batch_size,
                         int64_t max_seqlen_q, int64_t max_seqlen_ori_kv, int64_t max_seqlen_cmp_kv, int64_t ori_topk,
                         int64_t cmp_topk, int64_t cmp_ratio, int64_t ori_mask_mode, int64_t cmp_mask_mode,
                         int64_t ori_win_left, int64_t ori_win_right, std::string layout_q, std::string layout_kv,
                         bool has_ori_kv, bool has_cmp_kv)
      : PyboostRunner("SparseFlashMlaGradMetadata"),
        num_heads_q_(num_heads_q),
        num_heads_kv_(num_heads_kv),
        head_dim_(head_dim),
        batch_size_(batch_size),
        max_seqlen_q_(max_seqlen_q),
        max_seqlen_ori_kv_(max_seqlen_ori_kv),
        max_seqlen_cmp_kv_(max_seqlen_cmp_kv),
        ori_topk_(ori_topk),
        cmp_topk_(cmp_topk),
        cmp_ratio_(cmp_ratio),
        ori_mask_mode_(ori_mask_mode),
        cmp_mask_mode_(cmp_mask_mode),
        ori_win_left_(ori_win_left),
        ori_win_right_(ori_win_right),
        layout_q_(std::move(layout_q)),
        layout_kv_(std::move(layout_kv)),
        has_ori_kv_(has_ori_kv),
        has_cmp_kv_(has_cmp_kv) {}

  size_t CalcWorkspace() override {
    // Descriptors in ACLNN role order, keeping the device addresses of every provided optional.
    tensors_.reserve(kRoleCount + outputs().size());
    (void)std::transform(inputs().cbegin(), inputs().cend(), std::back_inserter(tensors_), SmlaGradMetaTensor);
    (void)std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(tensors_), SmlaGradMetaTensor);
    // Prototype mirrors the installed aclnn/aclnn_sparse_flash_mla_grad_metadata.h contract, which
    // shares the metadata operator's parameter block: nine tensor inputs, the head/sequence/topk
    // scalar block, the two char* layout attributes, the two has-*Kv flags, the int32 output, then
    // the workspace/executor pair.
    using WorkspaceFunc = int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                  int64_t, int64_t, int64_t, int64_t, int64_t, char *, char *, bool, bool,
                                  ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnSparseFlashMlaGradMetadataGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnSparseFlashMlaGradMetadataGetWorkspaceSize is unavailable. Install a CANN release "
                           "whose built-in opapi library exports SparseFlashMlaGradMetadata; the Python wrapping "
                           "wheel alone does not supply this kernel.";
    }
    const auto &t = tensors_;
    // char* is non-const in the ABI; the strings are runner members and outlive this call.
    char *layout_q_ptr = const_cast<char *>(layout_q_.c_str());
    char *layout_kv_ptr = const_cast<char *>(layout_kv_.c_str());
    auto status = query(t[0].get(), t[1].get(), t[2].get(), t[3].get(), t[4].get(), t[5].get(), t[6].get(), t[7].get(),
                        t[8].get(), num_heads_q_, num_heads_kv_, head_dim_, batch_size_, max_seqlen_q_,
                        max_seqlen_ori_kv_, max_seqlen_cmp_kv_, ori_topk_, cmp_topk_, cmp_ratio_, ori_mask_mode_,
                        cmp_mask_mode_, ori_win_left_, ori_win_right_, layout_q_ptr, layout_kv_ptr, has_ori_kv_,
                        has_cmp_kv_, t[9].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnSparseFlashMlaGradMetadataGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnSparseFlashMlaGradMetadata";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  int64_t num_heads_q_;
  int64_t num_heads_kv_;
  int64_t head_dim_;
  int64_t batch_size_;
  int64_t max_seqlen_q_;
  int64_t max_seqlen_ori_kv_;
  int64_t max_seqlen_cmp_kv_;
  int64_t ori_topk_;
  int64_t cmp_topk_;
  int64_t cmp_ratio_;
  int64_t ori_mask_mode_;
  int64_t cmp_mask_mode_;
  int64_t ori_win_left_;
  int64_t ori_win_right_;
  std::string layout_q_;
  std::string layout_kv_;
  bool has_ori_kv_;
  bool has_cmp_kv_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<std::shared_ptr<ascend::aclTensor>> tensors_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

ms::Tensor SparseFlashMlaGradMetadata(
  const std::optional<ms::Tensor> &cu_seqlens_q, const std::optional<ms::Tensor> &cu_seqlens_ori_kv,
  const std::optional<ms::Tensor> &cu_seqlens_cmp_kv, const std::optional<ms::Tensor> &seqused_q,
  const std::optional<ms::Tensor> &seqused_ori_kv, const std::optional<ms::Tensor> &seqused_cmp_kv,
  const std::optional<ms::Tensor> &cmp_residual_kv, const std::optional<ms::Tensor> &ori_topk_length,
  const std::optional<ms::Tensor> &cmp_topk_length, int64_t num_heads_q, int64_t num_heads_kv, int64_t head_dim,
  int64_t batch_size, int64_t max_seqlen_q, int64_t max_seqlen_ori_kv, int64_t max_seqlen_cmp_kv, int64_t ori_topk,
  int64_t cmp_topk, int64_t cmp_ratio, int64_t ori_mask_mode, int64_t cmp_mask_mode, int64_t ori_win_left,
  int64_t ori_win_right, const std::string &layout_q, const std::string &layout_kv, bool has_ori_kv,
  bool has_cmp_kv) {
  auto metadata = ms::Tensor(ms::TypeId::kNumberTypeInt32, ShapeVector{kMetadataCapacity});
  auto runner = std::make_shared<SmlaGradMetadataRunner>(num_heads_q, num_heads_kv, head_dim, batch_size, max_seqlen_q,
                                                         max_seqlen_ori_kv, max_seqlen_cmp_kv, ori_topk, cmp_topk,
                                                         cmp_ratio, ori_mask_mode, cmp_mask_mode, ori_win_left,
                                                         ori_win_right, layout_q, layout_kv, has_ori_kv, has_cmp_kv);
  // PyboostRunner::Run takes a flat input vector; unsupplied optionals stay undefined and become
  // nullptr ACLNN descriptors in CalcWorkspace.
  runner->Run({cu_seqlens_q.value_or(ms::Tensor()), cu_seqlens_ori_kv.value_or(ms::Tensor()),
               cu_seqlens_cmp_kv.value_or(ms::Tensor()), seqused_q.value_or(ms::Tensor()),
               seqused_ori_kv.value_or(ms::Tensor()), seqused_cmp_kv.value_or(ms::Tensor()),
               cmp_residual_kv.value_or(ms::Tensor()), ori_topk_length.value_or(ms::Tensor()),
               cmp_topk_length.value_or(ms::Tensor())},
              {metadata});
  return metadata;
}

pybind11::object PyboostSparseFlashMlaGradMetadata(
  const std::optional<ms::Tensor> &cu_seqlens_q, const std::optional<ms::Tensor> &cu_seqlens_ori_kv,
  const std::optional<ms::Tensor> &cu_seqlens_cmp_kv, const std::optional<ms::Tensor> &seqused_q,
  const std::optional<ms::Tensor> &seqused_ori_kv, const std::optional<ms::Tensor> &seqused_cmp_kv,
  const std::optional<ms::Tensor> &cmp_residual_kv, const std::optional<ms::Tensor> &ori_topk_length,
  const std::optional<ms::Tensor> &cmp_topk_length, int64_t num_heads_q, int64_t num_heads_kv, int64_t head_dim,
  int64_t batch_size, int64_t max_seqlen_q, int64_t max_seqlen_ori_kv, int64_t max_seqlen_cmp_kv, int64_t ori_topk,
  int64_t cmp_topk, int64_t cmp_ratio, int64_t ori_mask_mode, int64_t cmp_mask_mode, int64_t ori_win_left,
  int64_t ori_win_right, const std::string &layout_q, const std::string &layout_kv, bool has_ori_kv,
  bool has_cmp_kv) {
  // Upstream parity (sparse_flash_mla_grad.cpp of the upstream torch bridge): outside the
  // Ascend950 family the grad scheduler yields an UNDEFINED tensor -- the vendored GradMetadata
  // product table marks the planner unsupported on A2/A3 -- and the grad operator clears the
  // schedule slot and dispatches without metadata. Raising here would break the A2 autograd path
  // before the grad call ever runs, so the undefined-tensor contract is mirrored instead.
  if (!IsAscend950Family()) {
    return pybind11::cast(ms::Tensor());
  }
  return ms::pynative::PyboostRunner::Call<1>(
    SparseFlashMlaGradMetadata, cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv,
    seqused_cmp_kv, cmp_residual_kv, ori_topk_length, cmp_topk_length, num_heads_q, num_heads_kv, head_dim, batch_size,
    max_seqlen_q, max_seqlen_ori_kv, max_seqlen_cmp_kv, ori_topk, cmp_topk, cmp_ratio, ori_mask_mode, cmp_mask_mode,
    ori_win_left, ori_win_right, layout_q, layout_kv, has_ori_kv, has_cmp_kv);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterSparseFlashMlaGradMetadata(pybind11::module_ &module) {
  module.def("sparse_flash_mla_grad_metadata", &PyboostSparseFlashMlaGradMetadata, pybind11::arg("cu_seqlens_q"),
             pybind11::arg("cu_seqlens_ori_kv"), pybind11::arg("cu_seqlens_cmp_kv"), pybind11::arg("seqused_q"),
             pybind11::arg("seqused_ori_kv"), pybind11::arg("seqused_cmp_kv"), pybind11::arg("cmp_residual_kv"),
             pybind11::arg("ori_topk_length"), pybind11::arg("cmp_topk_length"), pybind11::arg("num_heads_q"),
             pybind11::arg("num_heads_kv"), pybind11::arg("head_dim"), pybind11::arg("batch_size"),
             pybind11::arg("max_seqlen_q"), pybind11::arg("max_seqlen_ori_kv"), pybind11::arg("max_seqlen_cmp_kv"),
             pybind11::arg("ori_topk"), pybind11::arg("cmp_topk"), pybind11::arg("cmp_ratio"),
             pybind11::arg("ori_mask_mode"), pybind11::arg("cmp_mask_mode"), pybind11::arg("ori_win_left"),
             pybind11::arg("ori_win_right"), pybind11::arg("layout_q"), pybind11::arg("layout_kv"),
             pybind11::arg("has_ori_kv"), pybind11::arg("has_cmp_kv"));
}
}  // namespace mindspore::msa::cann_ops_transformer
