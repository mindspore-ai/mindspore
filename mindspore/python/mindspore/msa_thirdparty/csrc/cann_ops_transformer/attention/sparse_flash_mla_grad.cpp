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
#include <cmath>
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

// The upstream torch bridge gates the grad-metadata planner (and the metadata input of the grad
// operator) to the Ascend950 family; elsewhere it yields no schedule and the grad clears the
// metadata slot. Both bridges mirror that gate with the same SoC-name check.
bool IsAscend950Family() {
  const char *soc_name = aclrtGetSocName();
  if (soc_name == nullptr) {
    return false;
  }
  return std::strstr(soc_name, "Ascend950") != nullptr || std::strstr(soc_name, "Ascend350") != nullptr ||
         std::strstr(soc_name, "Ascend960") != nullptr;
}

// ACLNN role order is (query, dOut, out, lse, oriKv?, cmpKv?, oriSparseIndices?, cmpSparseIndices?,
// cuSeqlensQ?, cuSeqlensOriKv?, cuSeqlensCmpKv?, sequsedQ?, sequsedOriKv?, sequsedCmpKv?,
// cmpResidualKv?, oriTopkLength?, cmpTopkLength?, sinks?, metadata?), then the (dQuery, dOriKv?,
// dCmpKv?, dSinks?, oriSoftmaxL1Norm?, cmpSoftmaxL1Norm?) outputs.
constexpr size_t kRoleCount = 19;
constexpr size_t kRoleOriKv = 4;
constexpr size_t kRoleCmpKv = 5;
constexpr size_t kRoleOriSparseIndices = 6;
constexpr size_t kRoleCmpSparseIndices = 7;
constexpr size_t kRoleSinks = 17;

// An absent optional arrives as an undefined Tensor: PyboostRunner skips it when preparing device
// addresses and this helper turns it into a genuine nullptr descriptor, which is how the ACLNN layer
// expresses "not provided".
std::shared_ptr<ascend::aclTensor> SmlaGradTensor(const ms::Tensor &tensor) {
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

class SmlaGradRunner final : public ms::pynative::PyboostRunner {
 public:
  SmlaGradRunner(std::string layout_q, std::string layout_kv, double scale_value, int64_t cmp_ratio,
                 int64_t ori_mask_mode, int64_t cmp_mask_mode, int64_t ori_win_left, int64_t ori_win_right)
      : PyboostRunner("SparseFlashMlaGrad"),
        layout_q_(std::move(layout_q)),
        layout_kv_(std::move(layout_kv)),
        scale_value_(scale_value),
        cmp_ratio_(cmp_ratio),
        ori_mask_mode_(ori_mask_mode),
        cmp_mask_mode_(cmp_mask_mode),
        ori_win_left_(ori_win_left),
        ori_win_right_(ori_win_right) {}

  size_t CalcWorkspace() override {
    // Descriptors in ACLNN role order, keeping the device addresses of every provided optional.
    tensors_.reserve(kRoleCount + outputs().size());
    (void)std::transform(inputs().cbegin(), inputs().cend(), std::back_inserter(tensors_), SmlaGradTensor);
    (void)std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(tensors_), SmlaGradTensor);
    // Prototype copied from the installed aclnn/aclnn_sparse_flash_mla_grad.h contract: nineteen
    // tensor inputs, the scale attribute, five mask/window scalar attributes, the two char* layout
    // attributes, six outputs, then the workspace/executor pair.
    using WorkspaceFunc = int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, double, int64_t, int64_t, int64_t, int64_t, int64_t,
                                  char *, char *, ascend::aclTensor *, ascend::aclTensor *, ascend::aclTensor *,
                                  ascend::aclTensor *, ascend::aclTensor *, ascend::aclTensor *, uint64_t *,
                                  ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnSparseFlashMlaGradGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnSparseFlashMlaGradGetWorkspaceSize is unavailable. Install a CANN release whose "
                           "built-in opapi library exports SparseFlashMlaGrad; the Python wrapping wheel alone does "
                           "not supply this kernel.";
    }
    const auto &t = tensors_;
    // char* is non-const in the ABI; the strings are runner members and outlive this call.
    char *layout_q_ptr = const_cast<char *>(layout_q_.c_str());
    char *layout_kv_ptr = const_cast<char *>(layout_kv_.c_str());
    auto status = query(t[0].get(), t[1].get(), t[2].get(), t[3].get(), t[4].get(), t[5].get(), t[6].get(), t[7].get(),
                        t[8].get(), t[9].get(), t[10].get(), t[11].get(), t[12].get(), t[13].get(), t[14].get(),
                        t[15].get(), t[16].get(), t[17].get(), t[18].get(), scale_value_, cmp_ratio_, ori_mask_mode_,
                        cmp_mask_mode_, ori_win_left_, ori_win_right_, layout_q_ptr, layout_kv_ptr, t[19].get(),
                        t[20].get(), t[21].get(), t[22].get(), t[23].get(), t[24].get(), &workspace_size_,
                        &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnSparseFlashMlaGradGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnSparseFlashMlaGrad";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  std::string layout_q_;
  std::string layout_kv_;
  double scale_value_;
  int64_t cmp_ratio_;
  int64_t ori_mask_mode_;
  int64_t cmp_mask_mode_;
  int64_t ori_win_left_;
  int64_t ori_win_right_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<std::shared_ptr<ascend::aclTensor>> tensors_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

std::vector<ms::Tensor> SparseFlashMlaGrad(
  const ms::Tensor &q, const ms::Tensor &dout, const ms::Tensor &attn_out, const ms::Tensor &softmax_lse,
  const std::optional<ms::Tensor> &ori_kv, const std::optional<ms::Tensor> &cmp_kv,
  const std::optional<ms::Tensor> &ori_sparse_indices, const std::optional<ms::Tensor> &cmp_sparse_indices,
  const std::optional<ms::Tensor> &cu_seqlens_q, const std::optional<ms::Tensor> &cu_seqlens_ori_kv,
  const std::optional<ms::Tensor> &cu_seqlens_cmp_kv, const std::optional<ms::Tensor> &seqused_q,
  const std::optional<ms::Tensor> &seqused_ori_kv, const std::optional<ms::Tensor> &seqused_cmp_kv,
  const std::optional<ms::Tensor> &cmp_residual_kv, const std::optional<ms::Tensor> &ori_topk_length,
  const std::optional<ms::Tensor> &cmp_topk_length, const std::optional<ms::Tensor> &sinks,
  const std::optional<ms::Tensor> &metadata, const std::string &layout_q, const std::string &layout_kv,
  double scale_value, int64_t cmp_ratio, int64_t ori_mask_mode, int64_t cmp_mask_mode, int64_t ori_win_left,
  int64_t ori_win_right) {
  // This body runs after PyboostRunner materialized every stub node, so the tensor accessors below
  // are safe. Gradient tensors mirror their forward inputs, exactly like the upstream bridge
  // (empty_like with a shape-[0] fallback for absent optionals).
  const auto &ori_kv_t = ori_kv.value_or(ms::Tensor());
  const auto &cmp_kv_t = cmp_kv.value_or(ms::Tensor());
  const auto &ori_sparse_indices_t = ori_sparse_indices.value_or(ms::Tensor());
  const auto &cmp_sparse_indices_t = cmp_sparse_indices.value_or(ms::Tensor());
  const auto &sinks_t = sinks.value_or(ms::Tensor());
  auto d_query = ms::Tensor(q.data_type(), q.shape());
  auto d_ori_kv = ori_kv_t.is_defined() ? ms::Tensor(ori_kv_t.data_type(), ori_kv_t.shape())
                                        : ms::Tensor(q.data_type(), ShapeVector{0});
  auto d_cmp_kv = cmp_kv_t.is_defined() ? ms::Tensor(cmp_kv_t.data_type(), cmp_kv_t.shape())
                                        : ms::Tensor(q.data_type(), ShapeVector{0});
  auto d_sinks = sinks_t.is_defined() ? ms::Tensor(sinks_t.data_type(), sinks_t.shape())
                                      : ms::Tensor(ms::TypeId::kNumberTypeFloat32, ShapeVector{0});
  auto ori_softmax_l1_norm =
    ori_sparse_indices_t.is_defined()
      ? ms::Tensor(ms::TypeId::kNumberTypeFloat32, ori_sparse_indices_t.shape())
      : ms::Tensor(ms::TypeId::kNumberTypeFloat32, ShapeVector{0});
  auto cmp_softmax_l1_norm =
    cmp_sparse_indices_t.is_defined()
      ? ms::Tensor(ms::TypeId::kNumberTypeFloat32, cmp_sparse_indices_t.shape())
      : ms::Tensor(ms::TypeId::kNumberTypeFloat32, ShapeVector{0});
  auto runner = std::make_shared<SmlaGradRunner>(layout_q, layout_kv, scale_value, cmp_ratio, ori_mask_mode,
                                                 cmp_mask_mode, ori_win_left, ori_win_right);
  // PyboostRunner::Run takes a flat input vector; unsupplied optionals stay undefined and become
  // nullptr ACLNN descriptors in CalcWorkspace.
  runner->Run({q, dout, attn_out, softmax_lse, ori_kv_t, cmp_kv_t, ori_sparse_indices_t, cmp_sparse_indices_t,
               cu_seqlens_q.value_or(ms::Tensor()), cu_seqlens_ori_kv.value_or(ms::Tensor()),
               cu_seqlens_cmp_kv.value_or(ms::Tensor()), seqused_q.value_or(ms::Tensor()),
               seqused_ori_kv.value_or(ms::Tensor()), seqused_cmp_kv.value_or(ms::Tensor()),
               cmp_residual_kv.value_or(ms::Tensor()), ori_topk_length.value_or(ms::Tensor()),
               cmp_topk_length.value_or(ms::Tensor()), sinks_t, metadata.value_or(ms::Tensor())},
              {d_query, d_ori_kv, d_cmp_kv, d_sinks, ori_softmax_l1_norm, cmp_softmax_l1_norm});
  return {d_query, d_ori_kv, d_cmp_kv, d_sinks, ori_softmax_l1_norm, cmp_softmax_l1_norm};
}

auto PyboostSparseFlashMlaGrad(
  const ms::Tensor &q, const ms::Tensor &dout, const ms::Tensor &attn_out, const ms::Tensor &softmax_lse,
  const std::optional<ms::Tensor> &ori_kv, const std::optional<ms::Tensor> &cmp_kv,
  const std::optional<ms::Tensor> &ori_sparse_indices, const std::optional<ms::Tensor> &cmp_sparse_indices,
  const std::optional<ms::Tensor> &cu_seqlens_q, const std::optional<ms::Tensor> &cu_seqlens_ori_kv,
  const std::optional<ms::Tensor> &cu_seqlens_cmp_kv, const std::optional<ms::Tensor> &seqused_q,
  const std::optional<ms::Tensor> &seqused_ori_kv, const std::optional<ms::Tensor> &seqused_cmp_kv,
  const std::optional<ms::Tensor> &cmp_residual_kv, const std::optional<ms::Tensor> &ori_topk_length,
  const std::optional<ms::Tensor> &cmp_topk_length, const std::optional<ms::Tensor> &sinks,
  const std::optional<ms::Tensor> &metadata, const std::string &layout_q, const std::string &layout_kv,
  double scale_value, int64_t cmp_ratio, int64_t ori_mask_mode, int64_t cmp_mask_mode, int64_t ori_win_left,
  int64_t ori_win_right) {
  // Only is_defined()-style checks are safe here: they read the holder pointer without materializing
  // the tensor. Everything that needs a dtype or shape belongs in SparseFlashMlaGrad above or in
  // the Python wrapper (a lazy device tensor's repeated shape reads are not stable across the
  // engine's re-wrapping, so the empty-placeholder rejection lives in the Python wrapper only).
  if (!q.is_defined() || !dout.is_defined() || !attn_out.is_defined() || !softmax_lse.is_defined()) {
    MS_LOG(EXCEPTION) << "sparse_flash_mla_grad: q, dout, attn_out and softmax_lse must be defined Tensors.";
  }
  // Upstream parity (sparse_flash_mla_grad.cpp of the upstream torch bridge, metadata clearing):
  // outside the Ascend950 family the grad scheduler yields no schedule, so a user-supplied
  // metadata is cleared and the operator dispatches without one, exactly like the upstream bridge.
  std::optional<ms::Tensor> metadata_cleared = metadata;
  if (!IsAscend950Family() && metadata_cleared.has_value() && metadata_cleared->is_defined()) {
    metadata_cleared.reset();
  }
  return ms::pynative::PyboostRunner::Call<6>(
    SparseFlashMlaGrad, q, dout, attn_out, softmax_lse, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
    cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv, cmp_residual_kv,
    ori_topk_length, cmp_topk_length, sinks, metadata_cleared, layout_q, layout_kv, scale_value, cmp_ratio, ori_mask_mode,
    cmp_mask_mode, ori_win_left, ori_win_right);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterSparseFlashMlaGrad(pybind11::module_ &module) {
  module.def("sparse_flash_mla_grad", &PyboostSparseFlashMlaGrad, pybind11::arg("q"), pybind11::arg("dout"),
             pybind11::arg("attn_out"), pybind11::arg("softmax_lse"), pybind11::arg("ori_kv"), pybind11::arg("cmp_kv"),
             pybind11::arg("ori_sparse_indices"), pybind11::arg("cmp_sparse_indices"), pybind11::arg("cu_seqlens_q"),
             pybind11::arg("cu_seqlens_ori_kv"), pybind11::arg("cu_seqlens_cmp_kv"), pybind11::arg("seqused_q"),
             pybind11::arg("seqused_ori_kv"), pybind11::arg("seqused_cmp_kv"), pybind11::arg("cmp_residual_kv"),
             pybind11::arg("ori_topk_length"), pybind11::arg("cmp_topk_length"), pybind11::arg("sinks"),
             pybind11::arg("metadata"), pybind11::arg("layout_q"), pybind11::arg("layout_kv"),
             pybind11::arg("scale_value"), pybind11::arg("cmp_ratio"), pybind11::arg("ori_mask_mode"),
             pybind11::arg("cmp_mask_mode"), pybind11::arg("ori_win_left"), pybind11::arg("ori_win_right"));
}
}  // namespace mindspore::msa::cann_ops_transformer
