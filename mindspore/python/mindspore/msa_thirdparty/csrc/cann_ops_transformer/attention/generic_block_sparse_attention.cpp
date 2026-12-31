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

// Quant modes are frozen to the upstream cann_ops_transformer QuantMode / aclnn quantType.
constexpr int64_t kQuantNoQuant = 0;
constexpr int64_t kQuantFp4E2M1DynamicCx = 4;
constexpr int64_t kQuantQFp8KvFp4 = 8;

// ACLNN role order: (q, k, v, sparseBlockIdx, sparseBlockCount, metadata?, attnMask?, qDequantScale?,
// kDequantScale?, vDequantScale?, pQuantScale?, cuSeqLensQ?, cuSeqLensKv?, sequsedQ?, sequsedKv?, blockTable?),
// then outputs (attentionOut, softmaxLse?).
constexpr size_t kRoleQ = 0;
constexpr size_t kRoleK = 1;
constexpr size_t kRoleV = 2;
constexpr size_t kRoleQDequantScale = 7;
constexpr size_t kRoleKDequantScale = 8;
constexpr size_t kRoleVDequantScale = 9;
constexpr size_t kRoleCount = 16;

// An absent optional arrives as an undefined Tensor: PyboostRunner skips it when preparing device
// addresses and this helper turns it into a genuine nullptr descriptor, which is how the ACLNN layer
// expresses "not provided". Packed quantized storage (uint8) needs an explicit ACL interpretation:
// when `packed` is set and the tensor is uint8, the descriptor carries the packed dtype instead.
// For FP4 the descriptor must describe the LOGICAL E2M1 geometry, not the physical bytes: packed
// storage keeps two elements per byte, so the last dimension doubles, every outer stride doubles
// (one outer step crosses whole packed rows), the storage shape's last dimension doubles and the
// byte offset becomes an element offset. The nibble packing leaves no room for a sub-byte stride,
// so the last dimension must be contiguous. E8M0 scales keep one element per byte and need no
// geometry conversion.
std::shared_ptr<ascend::aclTensor> GbsaTensor(const ms::Tensor &tensor,
                                              const std::optional<aclDataType> &packed = std::nullopt) {
  if (!tensor.is_defined()) {
    return nullptr;
  }
  static const auto create = reinterpret_cast<ascend::_aclCreateTensor>(ascend::GetOpApiFunc("aclCreateTensor"));
  MS_EXCEPTION_IF_NULL(create);
  const auto original = ascend::AclConverter::ConvertType(tensor.data_type());
  auto dtype = original;
  if (packed.has_value() && dtype == ACL_UINT8) {
    dtype = *packed;
  }
  auto shape = tensor.shape();
  auto strides = tensor.stride();
  const auto &storage = tensor.tensor()->storage_info();
  auto storage_shape = storage ? storage->ori_shape : shape;
  auto offset = static_cast<int64_t>(tensor.storage_offset());
  if (dtype == ACL_FLOAT4_E2M1 && original == ACL_UINT8 && !shape.empty()) {
    if (strides.back() != 1) {
      MS_LOG(EXCEPTION) << "generic_block_sparse_attention: packed FP4 input requires a contiguous last dimension, "
                           "got last-axis stride " << strides.back() << " bytes.";
    }
    if (shape.back() % 2 != 0) {
      MS_LOG(EXCEPTION) << "generic_block_sparse_attention: packed FP4 last dimension must hold an even number of "
                           "bytes, got " << shape.back() << ".";
    }
    shape.back() *= 2;
    for (size_t dim = 0; dim + 1 < strides.size(); ++dim) {
      strides[dim] *= 2;
    }
    if (!storage_shape.empty()) {
      storage_shape.back() *= 2;
    }
    offset *= 2;
  }
  auto *descriptor = create(shape.data(), shape.size(), dtype, strides.data(), offset, ACL_FORMAT_ND,
                            storage_shape.data(), storage_shape.size(),
                            tensor.tensor()->device_address()->GetMutablePtr());
  MS_EXCEPTION_IF_NULL(descriptor);
  return {descriptor, [](ascend::aclTensor *value) { ascend::Release(value); }};
}

// Upstream resolves a missing attention_out_dtype only for the non-quantized path; quantized callers
// must name the output dtype explicitly. The ACLNN contract only accepts FP16 or BF16 outputs.
ms::TypeId ResolveOutputDtype(const ms::Tensor &query, int64_t quant_mode,
                              const std::optional<std::string> &out_dtype_name) {
  if (out_dtype_name.has_value() && !out_dtype_name->empty()) {
    if (*out_dtype_name == "float16") {
      return ms::TypeId::kNumberTypeFloat16;
    }
    if (*out_dtype_name == "bfloat16") {
      return ms::TypeId::kNumberTypeBFloat16;
    }
    MS_LOG(EXCEPTION) << "generic_block_sparse_attention: attention_out_dtype must be float16 or bfloat16, got "
                      << *out_dtype_name;
  }
  if (quant_mode == kQuantNoQuant) {
    return query.data_type();
  }
  MS_LOG(EXCEPTION) << "generic_block_sparse_attention: attention_out_dtype must be specified when quant_mode != "
                    << kQuantNoQuant << ".";
}

class GbsaRunner final : public ms::pynative::PyboostRunner {
 public:
  GbsaRunner(std::vector<int64_t> block_shape, std::string layout_q, std::string layout_kv,
             int64_t layout_sparse_pattern, double softmax_scale, int64_t mask_mode, int64_t quant_mode,
             double dst_type_max, int64_t softmax_precision, int64_t win_left, int64_t win_right,
             int64_t return_softmax_lse, int64_t residual_block_mode, bool is_consistent_topk)
      : PyboostRunner("GenericBlockSparseAttention"),
        block_shape_(std::move(block_shape)),
        layout_q_(std::move(layout_q)),
        layout_kv_(std::move(layout_kv)),
        layout_sparse_pattern_(layout_sparse_pattern),
        softmax_scale_(softmax_scale),
        mask_mode_(mask_mode),
        quant_mode_(quant_mode),
        dst_type_max_(dst_type_max),
        softmax_precision_(softmax_precision),
        win_left_(win_left),
        win_right_(win_right),
        return_softmax_lse_(return_softmax_lse),
        residual_block_mode_(residual_block_mode),
        is_consistent_topk_(is_consistent_topk) {}

  ~GbsaRunner() override {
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
    // Descriptors in ACLNN role order; uint8-packed quantized tensors carry their packed dtype.
    tensors_.reserve(kRoleCount + outputs().size());
    for (size_t role = 0; role < kRoleCount; ++role) {
      tensors_.push_back(GbsaTensor(inputs()[role], PackedDtype(role)));
    }
    (void)std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(tensors_),
                         [](const ms::Tensor &tensor) { return GbsaTensor(tensor); });
    static const auto create_array =
      reinterpret_cast<ascend::_aclCreateIntArray>(ascend::GetOpApiFunc("aclCreateIntArray"));
    MS_EXCEPTION_IF_NULL(create_array);
    block_shape_array_ = create_array(block_shape_.data(), static_cast<uint64_t>(block_shape_.size()));
    MS_EXCEPTION_IF_NULL(block_shape_array_);
    // Prototype copied from the installed aclnn/aclnn_generic_block_sparse_attention.h contract:
    // sixteen tensor inputs, the blockShape int array, the two char* layout attributes, ten scalar
    // attributes, two outputs, then the workspace/executor pair.
    using WorkspaceFunc = int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclIntArray *, char *, char *, int64_t,
                                  double, int64_t, int64_t, double, int64_t, int64_t, int64_t, int64_t, int64_t,
                                  bool, ascend::aclTensor *, ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnGenericBlockSparseAttentionGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnGenericBlockSparseAttentionGetWorkspaceSize is unavailable. Install a CANN release "
                           "whose built-in opapi library exports GenericBlockSparseAttention; the Python wrapping "
                           "wheel alone does not supply this kernel.";
    }
    const auto &t = tensors_;
    // char* is non-const in the ABI; the strings are runner members and outlive this call.
    char *layout_q_ptr = const_cast<char *>(layout_q_.c_str());
    char *layout_kv_ptr = const_cast<char *>(layout_kv_.c_str());
    auto status = query(t[0].get(), t[1].get(), t[2].get(), t[3].get(), t[4].get(), t[5].get(), t[6].get(), t[7].get(),
                        t[8].get(), t[9].get(), t[10].get(), t[11].get(), t[12].get(), t[13].get(), t[14].get(),
                        t[15].get(), block_shape_array_, layout_q_ptr, layout_kv_ptr, layout_sparse_pattern_,
                        softmax_scale_, mask_mode_, quant_mode_, dst_type_max_, softmax_precision_, win_left_,
                        win_right_, return_softmax_lse_, residual_block_mode_, is_consistent_topk_, t[16].get(),
                        t[17].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnGenericBlockSparseAttentionGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnGenericBlockSparseAttention";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  // Packed-storage interpretation for the quantized paths, mirroring the upstream bridge: A4C4
  // (quant_mode=4) reads uint8 Q/K/V as FP4 and their scales as E8M0; quant_mode=8 reads uint8 K/V
  // as FP4. Non-uint8 tensors keep their own dtype. GbsaTensor converts FP4 descriptors to the
  // logical element geometry; E8M0 scales stay byte-per-element.
  std::optional<aclDataType> PackedDtype(size_t role) const {
    if (quant_mode_ == kQuantFp4E2M1DynamicCx) {
      if (role == kRoleQ || role == kRoleK || role == kRoleV) {
        return ACL_FLOAT4_E2M1;
      }
      if (role == kRoleQDequantScale || role == kRoleKDequantScale || role == kRoleVDequantScale) {
        return ACL_FLOAT8_E8M0;
      }
    }
    if (quant_mode_ == kQuantQFp8KvFp4 && (role == kRoleK || role == kRoleV)) {
      return ACL_FLOAT4_E2M1;
    }
    return std::nullopt;
  }

  std::vector<int64_t> block_shape_;
  std::string layout_q_;
  std::string layout_kv_;
  int64_t layout_sparse_pattern_;
  double softmax_scale_;
  int64_t mask_mode_;
  int64_t quant_mode_;
  double dst_type_max_;
  int64_t softmax_precision_;
  int64_t win_left_;
  int64_t win_right_;
  int64_t return_softmax_lse_;
  int64_t residual_block_mode_;
  bool is_consistent_topk_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<std::shared_ptr<ascend::aclTensor>> tensors_;
  ascend::aclIntArray *block_shape_array_{nullptr};
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

std::vector<ms::Tensor> GenericBlockSparseAttention(
  const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &v, const ms::Tensor &sparse_block_idx,
  const ms::Tensor &sparse_block_count, std::vector<int64_t> block_shape, const std::optional<ms::Tensor> &metadata,
  const std::optional<ms::Tensor> &attn_mask, const std::optional<ms::Tensor> &q_dequant_scale,
  const std::optional<ms::Tensor> &k_dequant_scale, const std::optional<ms::Tensor> &v_dequant_scale,
  const std::optional<ms::Tensor> &p_quant_scale, const std::optional<ms::Tensor> &cu_seqlens_q,
  const std::optional<ms::Tensor> &cu_seqlens_kv, const std::optional<ms::Tensor> &seqused_q,
  const std::optional<ms::Tensor> &seqused_kv, const std::optional<ms::Tensor> &block_table,
  const std::string &layout_q, const std::string &layout_kv, int64_t layout_sparse_pattern, double softmax_scale,
  int64_t mask_mode, int64_t quant_mode, double dst_type_max, int64_t softmax_precision, int64_t win_left,
  int64_t win_right, bool return_softmax_lse, int64_t residual_block_mode, bool is_consistent_topk,
  const std::optional<std::string> &attention_out_dtype) {
  // This body runs after PyboostRunner materialized every stub node, so the tensor accessors below
  // are safe. Everything that needs a dtype or shape belongs here, not in the pybind wrapper.
  if (quant_mode == kQuantQFp8KvFp4) {
    if (k.data_type() != v.data_type()) {
      MS_LOG(EXCEPTION) << "generic_block_sparse_attention: quant_mode=8 requires K and V to have the same dtype.";
    }
    if (!k_dequant_scale.has_value() || !k_dequant_scale->is_defined() || !v_dequant_scale.has_value() ||
        !v_dequant_scale->is_defined()) {
      MS_LOG(EXCEPTION) << "generic_block_sparse_attention: quant_mode=8 requires k_dequant_scale and v_dequant_scale.";
    }
  }
  if (quant_mode == kQuantFp4E2M1DynamicCx) {
    const bool defined = q_dequant_scale.has_value() && q_dequant_scale->is_defined() &&
                         k_dequant_scale.has_value() && k_dequant_scale->is_defined() && v_dequant_scale.has_value() &&
                         v_dequant_scale->is_defined();
    if (!defined) {
      MS_LOG(EXCEPTION) << "generic_block_sparse_attention: quant_mode=" << quant_mode
                        << " requires q_dequant_scale, k_dequant_scale and v_dequant_scale.";
    }
  }

  auto out_shape = q.shape();
  if (quant_mode == kQuantFp4E2M1DynamicCx && !out_shape.empty()) {
    // Packed FP4 stores two logical elements per byte.
    out_shape.back() *= 2;
  }
  ms::Tensor attention_out(ResolveOutputDtype(q, quant_mode, attention_out_dtype), out_shape);
  const int64_t return_softmax_lse_flag = return_softmax_lse ? 1 : 0;
  ms::Tensor softmax_lse;
  if (return_softmax_lse) {
    const auto &q_shape = q.shape();
    if (layout_q == "TND") {
      if (q_shape.size() < 2) {
        MS_LOG(EXCEPTION) << "generic_block_sparse_attention: Q rank must be at least 2 to allocate softmax_lse.";
      }
      softmax_lse = ms::Tensor(ms::TypeId::kNumberTypeFloat32, ShapeVector{q_shape.at(0), q_shape.at(1), 1});
    } else if (layout_q == "BNSD") {
      if (q_shape.size() < 3) {
        MS_LOG(EXCEPTION) << "generic_block_sparse_attention: Q rank must be at least 3 to allocate softmax_lse.";
      }
      softmax_lse = ms::Tensor(ms::TypeId::kNumberTypeFloat32,
                               ShapeVector{q_shape.at(0), q_shape.at(1), q_shape.at(2), 1});
    } else {
      // BSND keeps the [B, N, S, 1] LSE layout.
      if (q_shape.size() < 3) {
        MS_LOG(EXCEPTION) << "generic_block_sparse_attention: Q rank must be at least 3 to allocate softmax_lse.";
      }
      softmax_lse = ms::Tensor(ms::TypeId::kNumberTypeFloat32,
                               ShapeVector{q_shape.at(0), q_shape.at(2), q_shape.at(1), 1});
    }
  } else {
    // Shape-[0] placeholder, matching the upstream bridge and the shipped sparse_flash_attention_grad
    // runner: the ACLNN layer receives an empty FP32 descriptor for the unrequested LSE slot.
    softmax_lse = ms::Tensor(ms::TypeId::kNumberTypeFloat32, ShapeVector{0});
  }

  auto runner = std::make_shared<GbsaRunner>(std::move(block_shape), layout_q, layout_kv, layout_sparse_pattern,
                                             softmax_scale, mask_mode, quant_mode, dst_type_max, softmax_precision,
                                             win_left, win_right, return_softmax_lse_flag, residual_block_mode,
                                             is_consistent_topk);
  // PyboostRunner::Run takes a flat input vector; unsupplied optionals stay undefined and become
  // nullptr ACLNN descriptors in CalcWorkspace.
  runner->Run({q, k, v, sparse_block_idx, sparse_block_count, metadata.value_or(ms::Tensor()),
               attn_mask.value_or(ms::Tensor()), q_dequant_scale.value_or(ms::Tensor()),
               k_dequant_scale.value_or(ms::Tensor()), v_dequant_scale.value_or(ms::Tensor()),
               p_quant_scale.value_or(ms::Tensor()), cu_seqlens_q.value_or(ms::Tensor()),
               cu_seqlens_kv.value_or(ms::Tensor()), seqused_q.value_or(ms::Tensor()),
               seqused_kv.value_or(ms::Tensor()), block_table.value_or(ms::Tensor())},
              {attention_out, softmax_lse});
  return {attention_out, softmax_lse};
}

auto PyboostGenericBlockSparseAttention(
  const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &v, const ms::Tensor &sparse_block_idx,
  const ms::Tensor &sparse_block_count, std::vector<int64_t> block_shape, const std::optional<ms::Tensor> &metadata,
  const std::optional<ms::Tensor> &attn_mask, const std::optional<ms::Tensor> &q_dequant_scale,
  const std::optional<ms::Tensor> &k_dequant_scale, const std::optional<ms::Tensor> &v_dequant_scale,
  const std::optional<ms::Tensor> &p_quant_scale, const std::optional<ms::Tensor> &cu_seqlens_q,
  const std::optional<ms::Tensor> &cu_seqlens_kv, const std::optional<ms::Tensor> &seqused_q,
  const std::optional<ms::Tensor> &seqused_kv, const std::optional<ms::Tensor> &block_table,
  const std::string &layout_q, const std::string &layout_kv, int64_t layout_sparse_pattern, double softmax_scale,
  int64_t mask_mode, int64_t quant_mode, double dst_type_max, int64_t softmax_precision, int64_t win_left,
  int64_t win_right, bool return_softmax_lse, int64_t residual_block_mode, bool is_consistent_topk,
  const std::optional<std::string> &attention_out_dtype) {
  // Only is_defined()-style checks are safe here: they read the holder pointer without materializing
  // the tensor. Everything that needs a dtype or shape belongs in GenericBlockSparseAttention above.
  if (!q.is_defined() || !k.is_defined() || !v.is_defined() || !sparse_block_idx.is_defined() ||
      !sparse_block_count.is_defined()) {
    MS_LOG(EXCEPTION) << "generic_block_sparse_attention: q, k, v, sparse_block_idx and sparse_block_count must be "
                         "defined Tensors.";
  }
  return ms::pynative::PyboostRunner::Call<2>(
    GenericBlockSparseAttention, q, k, v, sparse_block_idx, sparse_block_count, std::move(block_shape), metadata,
    attn_mask, q_dequant_scale, k_dequant_scale, v_dequant_scale, p_quant_scale, cu_seqlens_q, cu_seqlens_kv,
    seqused_q, seqused_kv, block_table, layout_q, layout_kv, layout_sparse_pattern, softmax_scale, mask_mode,
    quant_mode, dst_type_max, softmax_precision, win_left, win_right, return_softmax_lse, residual_block_mode,
    is_consistent_topk, attention_out_dtype);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterGenericBlockSparseAttention(pybind11::module_ &module) {
  module.def("generic_block_sparse_attention", &PyboostGenericBlockSparseAttention, pybind11::arg("q"),
             pybind11::arg("k"), pybind11::arg("v"), pybind11::arg("sparse_block_idx"),
             pybind11::arg("sparse_block_count"), pybind11::arg("block_shape"), pybind11::arg("metadata"),
             pybind11::arg("attn_mask"), pybind11::arg("q_dequant_scale"), pybind11::arg("k_dequant_scale"),
             pybind11::arg("v_dequant_scale"), pybind11::arg("p_quant_scale"), pybind11::arg("cu_seqlens_q"),
             pybind11::arg("cu_seqlens_kv"), pybind11::arg("seqused_q"), pybind11::arg("seqused_kv"),
             pybind11::arg("block_table"), pybind11::arg("layout_q"), pybind11::arg("layout_kv"),
             pybind11::arg("layout_sparse_pattern"), pybind11::arg("softmax_scale"), pybind11::arg("mask_mode"),
             pybind11::arg("quant_mode"), pybind11::arg("dst_type_max"), pybind11::arg("softmax_precision"),
             pybind11::arg("win_left"), pybind11::arg("win_right"), pybind11::arg("return_softmax_lse"),
             pybind11::arg("residual_block_mode"), pybind11::arg("is_consistent_topk"),
             pybind11::arg("attention_out_dtype"));
}
}  // namespace mindspore::msa::cann_ops_transformer
