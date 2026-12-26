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

#include <iterator>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "cann_ops_transformer/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;

constexpr int64_t kEmptyNumel = 0;

// The upstream ACLNN V2 contract takes ND descriptors and accepts non-contiguous
// inputs, so each tensor keeps its logical storage shape. An undefined Tensor is
// the MSAdapter spelling of a nullable optional and becomes a nullptr descriptor.
std::shared_ptr<ascend::aclTensor> SfaGradTensor(const ms::Tensor &tensor) {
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

std::string UpperLayout(const std::string &layout) {
  std::string upper = layout;
  std::transform(upper.begin(), upper.end(), upper.begin(),
                 [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return upper;
}

bool IsHalfPrecision(ms::TypeId dtype) {
  return dtype == ms::TypeId::kNumberTypeFloat16 || dtype == ms::TypeId::kNumberTypeBFloat16;
}

class SparseFlashAttentionGradRunner final : public ms::pynative::PyboostRunner {
 public:
  SparseFlashAttentionGradRunner(double scale_value, int64_t sparse_block_size, std::string layout, int64_t sparse_mode,
                                 int64_t win_left, int64_t win_right)
      : PyboostRunner("SparseFlashAttentionGrad"),
        scale_value_(scale_value),
        sparse_block_size_(sparse_block_size),
        layout_(std::move(layout)),
        sparse_mode_(sparse_mode),
        win_left_(win_left),
        win_right_(win_right) {}

  size_t CalcWorkspace() override {
    // Descriptor order follows the ACLNN V2 signature: sinks sits after softmax_sum
    // and the six outputs follow the attributes, with shape [0] placeholders for
    // optional outputs the caller did not request.
    tensors_.reserve(inputs().size() + outputs().size());
    (void)std::transform(inputs().cbegin(), inputs().cend(), std::back_inserter(tensors_), SfaGradTensor);
    (void)std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(tensors_), SfaGradTensor);

    using WorkspaceFunc = int (*)(
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, double, int64_t, char *, int64_t, int64_t, int64_t, bool, const ascend::aclTensor *,
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnSparseFlashAttentionGradV2GetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnSparseFlashAttentionGradV2GetWorkspaceSize is unavailable. Install a CANN package "
                           "whose ops-transformer component exports SparseFlashAttentionGradV2 "
                           "(libopapi_transformer.so or libopapi.so). The cann_ops_transformer Python wheel alone "
                           "does not supply this kernel.";
    }
    const auto &t = tensors_;
    // The ACLNN V2 prototype spells layoutOptional as char*; the upstream bridge
    // passes a non-const view of the same string for the duration of the query.
    char *layout_ptr = const_cast<char *>(layout_.c_str());
    auto status = query(t[0].get(), t[1].get(), t[2].get(), t[3].get(), t[4].get(), t[5].get(), t[6].get(), t[7].get(),
                        t[8].get(), t[9].get(), t[10].get(), t[11].get(), t[12].get(), scale_value_, sparse_block_size_,
                        layout_ptr, sparse_mode_, win_left_, win_right_,
                        /*deterministic=*/true, t[13].get(), t[14].get(), t[15].get(), t[16].get(), t[17].get(),
                        t[18].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnSparseFlashAttentionGradV2GetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnSparseFlashAttentionGradV2";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  double scale_value_;
  int64_t sparse_block_size_;
  std::string layout_;
  int64_t sparse_mode_;
  int64_t win_left_;
  int64_t win_right_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<std::shared_ptr<ascend::aclTensor>> tensors_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

std::vector<ms::Tensor> SparseFlashAttentionGrad(
  const ms::Tensor &query, const ms::Tensor &key, const std::optional<ms::Tensor> &value,
  const ms::Tensor &sparse_indices, const ms::Tensor &d_out, const ms::Tensor &out, const ms::Tensor &softmax_max,
  const ms::Tensor &softmax_sum, const std::optional<ms::Tensor> &sinks, double scale_value, int64_t sparse_block_size,
  const std::optional<ms::Tensor> &query_rope, const std::optional<ms::Tensor> &key_rope,
  const std::optional<ms::Tensor> &actual_seq_qlen, const std::optional<ms::Tensor> &actual_seq_kvlen,
  const std::string &layout, int64_t sparse_mode, int64_t win_left, int64_t win_right) {
  if (!IsHalfPrecision(query.data_type())) {
    MS_LOG(EXCEPTION) << "sparse_flash_attention_grad: query must be float16 or bfloat16.";
  }
  const auto upper_layout = UpperLayout(layout);
  if (upper_layout != "BSND" && upper_layout != "TND") {
    MS_LOG(EXCEPTION) << "sparse_flash_attention_grad: layout must be BSND or TND, got " << layout;
  }
  if (sparse_block_size != 1 && sparse_block_size != 8 && sparse_block_size != 16 && sparse_block_size != 32 &&
      sparse_block_size != 64) {
    MS_LOG(EXCEPTION) << "sparse_flash_attention_grad: sparse_block_size must be in {1,8,16,32,64}, got "
                      << sparse_block_size;
  }
  if (value.has_value() && value->data_type() != query.data_type()) {
    MS_LOG(EXCEPTION) << "sparse_flash_attention_grad: value dtype must match query.";
  }

  // KV merge (value absent) keeps dValue empty and lets dKey carry dK + dV, as upstream does.
  const bool kv_merge = !value.has_value();
  const auto half_dtype = query.data_type();
  const auto empty_half = ms::Tensor(half_dtype, {kEmptyNumel});
  auto d_query = ms::Tensor(query.data_type(), query.shape());
  auto d_key = ms::Tensor(key.data_type(), key.shape());
  auto d_value = kv_merge ? empty_half : ms::Tensor(value->data_type(), value->shape());
  auto d_query_rope = query_rope.has_value() ? ms::Tensor(query.data_type(), query_rope->shape()) : empty_half;
  auto d_key_rope = key_rope.has_value() ? ms::Tensor(key.data_type(), key_rope->shape()) : empty_half;
  auto d_sinks = sinks.has_value() ? ms::Tensor(ms::TypeId::kNumberTypeFloat32, sinks->shape())
                                   : ms::Tensor(ms::TypeId::kNumberTypeFloat32, {kEmptyNumel});

  // PyboostRunner::Run takes a flat input vector; optionals that were not supplied
  // stay undefined and become nullptr aclTensor descriptors in CalcWorkspace.
  auto runner = std::make_shared<SparseFlashAttentionGradRunner>(scale_value, sparse_block_size, upper_layout,
                                                                 sparse_mode, win_left, win_right);
  runner->Run(
    {query, key, value.value_or(ms::Tensor()), sparse_indices, d_out, out, softmax_max, softmax_sum,
     sinks.value_or(ms::Tensor()), actual_seq_qlen.value_or(ms::Tensor()), actual_seq_kvlen.value_or(ms::Tensor()),
     query_rope.value_or(ms::Tensor()), key_rope.value_or(ms::Tensor())},
    {d_query, d_key, d_value, d_query_rope, d_key_rope, d_sinks});
  return {d_query, d_key, d_value, d_query_rope, d_key_rope, d_sinks};
}

auto PyboostSparseFlashAttentionGrad(
  const ms::Tensor &query, const ms::Tensor &key, const std::optional<ms::Tensor> &value,
  const ms::Tensor &sparse_indices, const ms::Tensor &d_out, const ms::Tensor &out, const ms::Tensor &softmax_max,
  const ms::Tensor &softmax_sum, const std::optional<ms::Tensor> &sinks, double scale_value, int64_t sparse_block_size,
  const std::optional<ms::Tensor> &query_rope, const std::optional<ms::Tensor> &key_rope,
  const std::optional<ms::Tensor> &actual_seq_qlen, const std::optional<ms::Tensor> &actual_seq_kvlen,
  const std::string &layout, int64_t sparse_mode, int64_t win_left, int64_t win_right) {
  if (!query.is_defined()) {
    MS_LOG(EXCEPTION) << "sparse_flash_attention_grad: query must be a defined Tensor.";
  }
  return ms::pynative::PyboostRunner::Call<6>(SparseFlashAttentionGrad, query, key, value, sparse_indices, d_out, out,
                                              softmax_max, softmax_sum, sinks, scale_value, sparse_block_size,
                                              query_rope, key_rope, actual_seq_qlen, actual_seq_kvlen, layout,
                                              sparse_mode, win_left, win_right);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterSparseFlashAttentionGrad(pybind11::module_ &module) {
  module.def("sparse_flash_attention_grad", &PyboostSparseFlashAttentionGrad, pybind11::arg("query"),
             pybind11::arg("key"), pybind11::arg("value"), pybind11::arg("sparse_indices"), pybind11::arg("d_out"),
             pybind11::arg("out"), pybind11::arg("softmax_max"), pybind11::arg("softmax_sum"), pybind11::arg("sinks"),
             pybind11::arg("scale_value"), pybind11::arg("sparse_block_size"), pybind11::arg("query_rope"),
             pybind11::arg("key_rope"), pybind11::arg("actual_seq_qlen"), pybind11::arg("actual_seq_kvlen"),
             pybind11::arg("layout"), pybind11::arg("sparse_mode"), pybind11::arg("win_left"),
             pybind11::arg("win_right"));
}
}  // namespace mindspore::msa::cann_ops_transformer
