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

// ACLNN role order is (q, oriKv?, cmpKv?, oriSparseIndices?, cmpSparseIndices?, oriBlockTable?,
// cmpBlockTable?, cuSeqlensQ?, cuSeqlensOriKv?, cuSeqlensCmpKv?, sequsedQ?, sequsedOriKv?,
// sequsedCmpKv?, cmpResidualKv?, oriTopkLength?, cmpTopkLength?, sinks?, metadata?), then the
// (attnOut, softmaxLse?) outputs.
constexpr size_t kRoleCount = 18;
constexpr size_t kRoleOriKv = 1;
constexpr size_t kRoleCmpKv = 2;

// An absent optional arrives as an undefined Tensor: PyboostRunner skips it when preparing device
// addresses and this helper turns it into a genuine nullptr descriptor, which is how the ACLNN layer
// expresses "not provided".
std::shared_ptr<ascend::aclTensor> SmlaTensor(const ms::Tensor &tensor) {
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

class SmlaRunner final : public ms::pynative::PyboostRunner {
 public:
  SmlaRunner(std::string layout_q, std::string layout_kv, double softmax_scale, int64_t cmp_ratio,
             int64_t ori_mask_mode, int64_t cmp_mask_mode, int64_t ori_win_left, int64_t ori_win_right,
             int64_t topk_value_mode, bool return_softmax_lse)
      : PyboostRunner("SparseFlashMla"),
        layout_q_(std::move(layout_q)),
        layout_kv_(std::move(layout_kv)),
        softmax_scale_(softmax_scale),
        cmp_ratio_(cmp_ratio),
        ori_mask_mode_(ori_mask_mode),
        cmp_mask_mode_(cmp_mask_mode),
        ori_win_left_(ori_win_left),
        ori_win_right_(ori_win_right),
        topk_value_mode_(topk_value_mode),
        return_softmax_lse_(return_softmax_lse) {}

  size_t CalcWorkspace() override {
    // Descriptors in ACLNN role order, keeping the device addresses of every provided optional.
    tensors_.reserve(kRoleCount + outputs().size());
    (void)std::transform(inputs().cbegin(), inputs().cend(), std::back_inserter(tensors_), SmlaTensor);
    (void)std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(tensors_), SmlaTensor);
    // Prototype copied from the installed aclnn/aclnn_sparse_flash_mla.h contract: eighteen tensor
    // inputs, six scalar attributes, the two char* layout attributes, the topk-value-mode attribute,
    // the LSE return flag, two outputs, then the workspace/executor pair.
    using WorkspaceFunc = int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  double, int64_t, int64_t, int64_t, int64_t, int64_t, char *, char *, int64_t,
                                  bool, ascend::aclTensor *, ascend::aclTensor *, uint64_t *,
                                  ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnSparseFlashMlaGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnSparseFlashMlaGetWorkspaceSize is unavailable. Install a CANN release whose built-in "
                           "opapi library exports SparseFlashMla; the Python wrapping wheel alone does not supply "
                           "this kernel.";
    }
    const auto &t = tensors_;
    // char* is non-const in the ABI; the strings are runner members and outlive this call.
    char *layout_q_ptr = const_cast<char *>(layout_q_.c_str());
    char *layout_kv_ptr = const_cast<char *>(layout_kv_.c_str());
    auto status = query(t[0].get(), t[1].get(), t[2].get(), t[3].get(), t[4].get(), t[5].get(), t[6].get(), t[7].get(),
                        t[8].get(), t[9].get(), t[10].get(), t[11].get(), t[12].get(), t[13].get(), t[14].get(),
                        t[15].get(), t[16].get(), t[17].get(), softmax_scale_, cmp_ratio_, ori_mask_mode_,
                        cmp_mask_mode_, ori_win_left_, ori_win_right_, layout_q_ptr, layout_kv_ptr, topk_value_mode_,
                        return_softmax_lse_, t[18].get(), t[19].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnSparseFlashMlaGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnSparseFlashMla";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  std::string layout_q_;
  std::string layout_kv_;
  double softmax_scale_;
  int64_t cmp_ratio_;
  int64_t ori_mask_mode_;
  int64_t cmp_mask_mode_;
  int64_t ori_win_left_;
  int64_t ori_win_right_;
  int64_t topk_value_mode_;
  bool return_softmax_lse_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<std::shared_ptr<ascend::aclTensor>> tensors_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

// The LSE slot follows the upstream torch bridge (MakeSparseFlashMlaOutputs): an unrequested LSE is
// an empty FP32 descriptor, and a requested one is (B, N2, S1, N1/N2) for BSND or (N2, T1, N1/N2) for
// TND, where the KV head count comes from ori_kv first and cmp_kv otherwise.
ShapeVector SmlaLseShape(const ms::Tensor &q, const ms::Tensor &ori_kv, const ms::Tensor &cmp_kv,
                         const std::string &layout_q, const std::string &layout_kv) {
  const ms::Tensor &kv = ori_kv.is_defined() ? ori_kv : cmp_kv;
  if (!kv.is_defined()) {
    MS_LOG(EXCEPTION) << "sparse_flash_mla: ori_kv or cmp_kv is required when return_softmax_lse is true.";
  }
  const auto &kv_shape = kv.shape();
  const int64_t kv_heads = (layout_kv == "TND") ? kv_shape.at(1) : kv_shape.at(2);
  if (kv_heads <= 0) {
    MS_LOG(EXCEPTION) << "sparse_flash_mla: head num of ori_kv or cmp_kv must be greater than 0, but got "
                      << kv_heads << ".";
  }
  const auto &q_shape = q.shape();
  if (layout_q == "BSND") {
    if (q_shape.size() < 3 || q_shape.at(2) % kv_heads != 0) {
      MS_LOG(EXCEPTION) << "sparse_flash_mla: BSND LSE needs q [B, S1, N1, D] with N1 divisible by " << kv_heads
                        << ".";
    }
    return ShapeVector{q_shape.at(0), kv_heads, q_shape.at(1), q_shape.at(2) / kv_heads};
  }
  if (layout_q == "TND") {
    if (q_shape.size() < 2 || q_shape.at(1) % kv_heads != 0) {
      MS_LOG(EXCEPTION) << "sparse_flash_mla: TND LSE needs q [T1, N1, D] with N1 divisible by " << kv_heads << ".";
    }
    return ShapeVector{kv_heads, q_shape.at(0), q_shape.at(1) / kv_heads};
  }
  MS_LOG(EXCEPTION) << "sparse_flash_mla: layout_q only supports BSND and TND, but got " << layout_q << ".";
}

std::vector<ms::Tensor> SparseFlashMla(
  const ms::Tensor &q, const std::optional<ms::Tensor> &ori_kv, const std::optional<ms::Tensor> &cmp_kv,
  const std::optional<ms::Tensor> &ori_sparse_indices, const std::optional<ms::Tensor> &cmp_sparse_indices,
  const std::optional<ms::Tensor> &ori_block_table, const std::optional<ms::Tensor> &cmp_block_table,
  const std::optional<ms::Tensor> &cu_seqlens_q, const std::optional<ms::Tensor> &cu_seqlens_ori_kv,
  const std::optional<ms::Tensor> &cu_seqlens_cmp_kv, const std::optional<ms::Tensor> &seqused_q,
  const std::optional<ms::Tensor> &seqused_ori_kv, const std::optional<ms::Tensor> &seqused_cmp_kv,
  const std::optional<ms::Tensor> &cmp_residual_kv, const std::optional<ms::Tensor> &ori_topk_length,
  const std::optional<ms::Tensor> &cmp_topk_length, const std::optional<ms::Tensor> &sinks,
  const std::optional<ms::Tensor> &metadata, const std::string &layout_q, const std::string &layout_kv,
  double softmax_scale, int64_t cmp_ratio, int64_t ori_mask_mode, int64_t cmp_mask_mode, int64_t ori_win_left,
  int64_t ori_win_right, int64_t topk_value_mode, bool return_softmax_lse) {
  // This body runs after PyboostRunner materialized every stub node, so the tensor accessors below
  // are safe. Everything that needs a dtype or shape belongs here, not in the pybind wrapper.
  auto attn_out = ms::Tensor(q.data_type(), q.shape());
  ms::Tensor softmax_lse;
  if (return_softmax_lse) {
    softmax_lse =
      ms::Tensor(ms::TypeId::kNumberTypeFloat32,
                 SmlaLseShape(q, ori_kv.value_or(ms::Tensor()), cmp_kv.value_or(ms::Tensor()), layout_q, layout_kv));
  } else {
    // Shape-[0] placeholder, matching the upstream bridge and the shipped GBSA runner: the ACLNN
    // layer receives an empty FP32 descriptor for the unrequested LSE slot.
    softmax_lse = ms::Tensor(ms::TypeId::kNumberTypeFloat32, ShapeVector{0});
  }
  auto runner = std::make_shared<SmlaRunner>(layout_q, layout_kv, softmax_scale, cmp_ratio, ori_mask_mode,
                                             cmp_mask_mode, ori_win_left, ori_win_right, topk_value_mode,
                                             return_softmax_lse);
  // PyboostRunner::Run takes a flat input vector; unsupplied optionals stay undefined and become
  // nullptr ACLNN descriptors in CalcWorkspace.
  runner->Run({q, ori_kv.value_or(ms::Tensor()), cmp_kv.value_or(ms::Tensor()),
               ori_sparse_indices.value_or(ms::Tensor()), cmp_sparse_indices.value_or(ms::Tensor()),
               ori_block_table.value_or(ms::Tensor()), cmp_block_table.value_or(ms::Tensor()),
               cu_seqlens_q.value_or(ms::Tensor()), cu_seqlens_ori_kv.value_or(ms::Tensor()),
               cu_seqlens_cmp_kv.value_or(ms::Tensor()), seqused_q.value_or(ms::Tensor()),
               seqused_ori_kv.value_or(ms::Tensor()), seqused_cmp_kv.value_or(ms::Tensor()),
               cmp_residual_kv.value_or(ms::Tensor()), ori_topk_length.value_or(ms::Tensor()),
               cmp_topk_length.value_or(ms::Tensor()), sinks.value_or(ms::Tensor()),
               metadata.value_or(ms::Tensor())},
              {attn_out, softmax_lse});
  return {attn_out, softmax_lse};
}

auto PyboostSparseFlashMla(
  const ms::Tensor &q, const std::optional<ms::Tensor> &ori_kv, const std::optional<ms::Tensor> &cmp_kv,
  const std::optional<ms::Tensor> &ori_sparse_indices, const std::optional<ms::Tensor> &cmp_sparse_indices,
  const std::optional<ms::Tensor> &ori_block_table, const std::optional<ms::Tensor> &cmp_block_table,
  const std::optional<ms::Tensor> &cu_seqlens_q, const std::optional<ms::Tensor> &cu_seqlens_ori_kv,
  const std::optional<ms::Tensor> &cu_seqlens_cmp_kv, const std::optional<ms::Tensor> &seqused_q,
  const std::optional<ms::Tensor> &seqused_ori_kv, const std::optional<ms::Tensor> &seqused_cmp_kv,
  const std::optional<ms::Tensor> &cmp_residual_kv, const std::optional<ms::Tensor> &ori_topk_length,
  const std::optional<ms::Tensor> &cmp_topk_length, const std::optional<ms::Tensor> &sinks,
  const std::optional<ms::Tensor> &metadata, const std::string &layout_q, const std::string &layout_kv,
  double softmax_scale, int64_t cmp_ratio, int64_t ori_mask_mode, int64_t cmp_mask_mode, int64_t ori_win_left,
  int64_t ori_win_right, int64_t topk_value_mode, bool return_softmax_lse) {
  // Only is_defined()-style checks are safe here: they read the holder pointer without materializing
  // the tensor. Everything that needs a dtype or shape belongs in SparseFlashMla above.
  if (!q.is_defined()) {
    MS_LOG(EXCEPTION) << "sparse_flash_mla: q must be a defined Tensor.";
  }
  return ms::pynative::PyboostRunner::Call<2>(
    SparseFlashMla, q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices, ori_block_table, cmp_block_table,
    cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv, cmp_residual_kv,
    ori_topk_length, cmp_topk_length, sinks, metadata, layout_q, layout_kv, softmax_scale, cmp_ratio, ori_mask_mode,
    cmp_mask_mode, ori_win_left, ori_win_right, topk_value_mode, return_softmax_lse);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterSparseFlashMla(pybind11::module_ &module) {
  module.def("sparse_flash_mla", &PyboostSparseFlashMla, pybind11::arg("q"), pybind11::arg("ori_kv"),
             pybind11::arg("cmp_kv"), pybind11::arg("ori_sparse_indices"), pybind11::arg("cmp_sparse_indices"),
             pybind11::arg("ori_block_table"), pybind11::arg("cmp_block_table"), pybind11::arg("cu_seqlens_q"),
             pybind11::arg("cu_seqlens_ori_kv"), pybind11::arg("cu_seqlens_cmp_kv"), pybind11::arg("seqused_q"),
             pybind11::arg("seqused_ori_kv"), pybind11::arg("seqused_cmp_kv"), pybind11::arg("cmp_residual_kv"),
             pybind11::arg("ori_topk_length"), pybind11::arg("cmp_topk_length"), pybind11::arg("sinks"),
             pybind11::arg("metadata"), pybind11::arg("layout_q"), pybind11::arg("layout_kv"),
             pybind11::arg("softmax_scale"), pybind11::arg("cmp_ratio"), pybind11::arg("ori_mask_mode"),
             pybind11::arg("cmp_mask_mode"), pybind11::arg("ori_win_left"), pybind11::arg("ori_win_right"),
             pybind11::arg("topk_value_mode"), pybind11::arg("return_softmax_lse"));
}
}  // namespace mindspore::msa::cann_ops_transformer
