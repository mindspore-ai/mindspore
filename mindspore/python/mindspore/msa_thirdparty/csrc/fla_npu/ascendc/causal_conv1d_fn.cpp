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
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "fla_npu/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;
using HostInts = std::optional<std::vector<int64_t>>;

// The reference describes every argument with `ctx.tensor(...)`, which keeps
// the tensor's own strides and storage offset and uses a flat storage extent.
// Its format comes from torch_npu's measured layout: NCHW for rank 4, NCDHW for
// rank 5, and ND otherwise (the rank-3 NCL branch only runs without torch_npu,
// which is not a configuration this operator runs in).
aclFormat RankFormat(int64_t ndim) {
  switch (ndim) {
    case 4:
      return ACL_FORMAT_NCHW;
    case 5:
      return ACL_FORMAT_NCDHW;
    default:
      return ACL_FORMAT_ND;
  }
}

int64_t StorageNumel(const ms::Tensor &tensor) {
  // The reference passes a single flat storage extent; the recorded original
  // shape of a view (or the tensor's own shape when there is no view info) is
  // the storage extent the descriptor should describe.
  const auto &storage = tensor.tensor()->storage_info();
  const auto &shape = storage ? storage->ori_shape : tensor.shape();
  return std::accumulate(shape.begin(), shape.end(), static_cast<int64_t>(1), std::multiplies<int64_t>());
}

std::shared_ptr<ascend::aclTensor> TensorView(const ms::Tensor &tensor) {
  static const auto create = reinterpret_cast<ascend::_aclCreateTensor>(ascend::GetOpApiFunc("aclCreateTensor"));
  MS_EXCEPTION_IF_NULL(create);
  const auto &shape = tensor.shape();
  const auto strides = tensor.stride();
  // aclCreateTensor takes the storage base address plus a separate storage
  // offset, so a view describes the same buffer the caller passed.
  const int64_t storage_numel = StorageNumel(tensor);
  auto *descriptor = create(shape.data(), shape.size(), ascend::AclConverter::ConvertType(tensor.data_type()),
                            strides.data(), tensor.storage_offset(), RankFormat(static_cast<int64_t>(shape.size())),
                            &storage_numel, 1, tensor.tensor()->device_address()->GetMutablePtr());
  MS_EXCEPTION_IF_NULL(descriptor);
  return {descriptor, [](ascend::aclTensor *value) { ascend::Release(value); }};
}

std::shared_ptr<ascend::aclIntArray> HostIntsView(const HostInts &values) {
  if (!values.has_value()) {
    return nullptr;
  }
  static const auto create = reinterpret_cast<ascend::_aclCreateIntArray>(ascend::GetOpApiFunc("aclCreateIntArray"));
  MS_EXCEPTION_IF_NULL(create);
  auto *array = create(values->data(), static_cast<uint64_t>(values->size()));
  MS_EXCEPTION_IF_NULL(array);
  return {array, [](ascend::aclIntArray *value) { ascend::Release(value); }};
}

class CausalConv1dFnRunner final : public ms::pynative::PyboostRunner {
 public:
  CausalConv1dFnRunner(std::vector<ms::Tensor> tensors, std::string activation, int64_t pad_slot_id,
                       int64_t null_block_id, int64_t head_num, HostInts query_start_loc_cpu,
                       HostInts cache_indices_cpu, HostInts has_initial_state_cpu)
      : PyboostRunner("CausalConv1dFn"),
        tensors_(std::move(tensors)),
        activation_(std::move(activation)),
        pad_slot_id_(pad_slot_id),
        null_block_id_(null_block_id),
        head_num_(head_num),
        query_start_loc_cpu_(std::move(query_start_loc_cpu)),
        cache_indices_cpu_(std::move(cache_indices_cpu)),
        has_initial_state_cpu_(std::move(has_initial_state_cpu)) {}

  size_t CalcWorkspace() override {
    // tensors_ holds x, weight, bias, conv_states, query_start_loc,
    // cache_indices and has_initial_state; undefined entries stay null.
    constexpr size_t kTensorInputs = 7;
    descriptors_.clear();
    descriptors_.reserve(kTensorInputs + 1);
    std::transform(tensors_.begin(), tensors_.end(), std::back_inserter(descriptors_),
                   [](const ms::Tensor &tensor) -> std::shared_ptr<ascend::aclTensor> {
                     return tensor.is_defined() ? TensorView(tensor) : nullptr;
                   });
    descriptors_.push_back(TensorView(outputs()[0]));
    query_start_loc_cpu_descriptor_ = HostIntsView(query_start_loc_cpu_);
    cache_indices_cpu_descriptor_ = HostIntsView(cache_indices_cpu_);
    has_initial_state_cpu_descriptor_ = HostIntsView(has_initial_state_cpu_);
    // Argument order matches the installed aclnn_causal_conv1d.h prototype.
    using WorkspaceFunc =
      int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclIntArray *,
              const ascend::aclIntArray *, const ascend::aclIntArray *, const ascend::aclIntArray *, char *, int64_t,
              int64_t, int64_t, int64_t, int64_t, const ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnCausalConv1dGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnCausalConv1dGetWorkspaceSize is unavailable. Install a compatible fla_npu OPP "
                           "and configure ASCEND_CUSTOM_OPP_PATH before starting Python.";
    }
    char *activation = const_cast<char *>(activation_.c_str());
    auto status = query(descriptors_[0].get(), descriptors_[1].get(), descriptors_[2].get(), descriptors_[3].get(),
                        descriptors_[4].get(), descriptors_[5].get(), descriptors_[6].get(),
                        /*numAcceptedTokens=*/nullptr, query_start_loc_cpu_descriptor_.get(),
                        cache_indices_cpu_descriptor_.get(), has_initial_state_cpu_descriptor_.get(),
                        /*numAcceptedTokensCpu=*/nullptr, activation, pad_slot_id_, null_block_id_,
                        /*runMode=*/0, head_num_, /*maxQueryLen=*/-1, descriptors_[kTensorInputs].get(),
                        &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnCausalConv1dGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnCausalConv1d";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<ms::Tensor> tensors_;
  std::string activation_;
  int64_t pad_slot_id_;
  int64_t null_block_id_;
  int64_t head_num_;
  HostInts query_start_loc_cpu_;
  HostInts cache_indices_cpu_;
  HostInts has_initial_state_cpu_;
  std::vector<std::shared_ptr<ascend::aclTensor>> descriptors_;
  std::shared_ptr<ascend::aclIntArray> query_start_loc_cpu_descriptor_;
  std::shared_ptr<ascend::aclIntArray> cache_indices_cpu_descriptor_;
  std::shared_ptr<ascend::aclIntArray> has_initial_state_cpu_descriptor_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

// The installed ms::inner::SetPromise overload in pyboost_extension.h (the
// OUT_NUM > 0 Call path) accepts the callee's single output as std::vector<ms::Tensor>.
std::vector<ms::Tensor> CausalConv1dFn(
  const ms::Tensor &x, const ms::Tensor &weight, const std::optional<ms::Tensor> &bias,
  const std::optional<ms::Tensor> &conv_states, const std::optional<ms::Tensor> &query_start_loc,
  const std::optional<ms::Tensor> &cache_indices, const std::optional<ms::Tensor> &has_initial_state,
  const std::string &activation, int64_t pad_slot_id, int64_t null_block_id, int64_t head_num,
  const HostInts &query_start_loc_cpu, const HostInts &cache_indices_cpu, const HostInts &has_initial_state_cpu) {
  const auto &shape = x.shape();
  if (shape.size() != 2 && shape.size() != 3) {
    MS_LOG(EXCEPTION) << "causal_conv1d_fn: x must have shape (T, D) or (B, S, D), got rank " << shape.size();
  }
  ShapeVector output_shape = shape;
  if (head_num > 0) {
    const int64_t dim = shape.back();
    if (dim % head_num != 0) {
      MS_LOG(EXCEPTION) << "causal_conv1d_fn: head_num must divide the last dimension " << dim;
    }
    // Mirrors the upstream `_infer_causal_conv1d_y` head split for prefill.
    output_shape = shape.size() == 3 ? ShapeVector{shape[0], head_num, shape[1], dim / head_num}
                                     : ShapeVector{head_num, shape[0], dim / head_num};
  }
  auto output = ms::Tensor(x.data_type(), output_shape);
  // Always x/weight; the optional device tensors join only when defined, in the
  // ACLNN positional order, so Pyboost tracks their device addresses and stream
  // dependencies too. tensors_ keeps the full 7-slot argument order for
  // CalcWorkspace, where undefined slots stay null.
  std::vector<ms::Tensor> run_inputs{x, weight};
  std::vector<ms::Tensor> tensors{x, weight};
  for (const auto *item : {&bias, &conv_states, &query_start_loc, &cache_indices, &has_initial_state}) {
    if (item->has_value()) {
      run_inputs.push_back(item->value());
      tensors.push_back(item->value());
    } else {
      tensors.push_back(ms::Tensor());
    }
  }
  auto runner =
    std::make_shared<CausalConv1dFnRunner>(std::move(tensors), activation, pad_slot_id, null_block_id, head_num,
                                           query_start_loc_cpu, cache_indices_cpu, has_initial_state_cpu);
  runner->Run(run_inputs, {output});
  return std::vector<ms::Tensor>{output};
}

auto PyboostCausalConv1dFn(const ms::Tensor &x, const ms::Tensor &weight, const std::optional<ms::Tensor> &bias,
                           const std::optional<ms::Tensor> &conv_states,
                           const std::optional<ms::Tensor> &query_start_loc,
                           const std::optional<ms::Tensor> &cache_indices,
                           const std::optional<ms::Tensor> &has_initial_state, const std::string &activation,
                           int64_t pad_slot_id, int64_t null_block_id, int64_t head_num,
                           const HostInts &query_start_loc_cpu, const HostInts &cache_indices_cpu,
                           const HostInts &has_initial_state_cpu) {
  return ms::pynative::PyboostRunner::Call<1>(CausalConv1dFn, x, weight, bias, conv_states, query_start_loc,
                                              cache_indices, has_initial_state, activation, pad_slot_id, null_block_id,
                                              head_num, query_start_loc_cpu, cache_indices_cpu, has_initial_state_cpu);
}
}  // namespace

namespace mindspore::msa::fla_npu {
void RegisterCausalConv1dFn(pybind11::module_ &module) {
  module.def("causal_conv1d_fn", &PyboostCausalConv1dFn, pybind11::arg("x"), pybind11::arg("weight"),
             pybind11::arg("bias"), pybind11::arg("conv_states"), pybind11::arg("query_start_loc"),
             pybind11::arg("cache_indices"), pybind11::arg("has_initial_state"), pybind11::arg("activation"),
             pybind11::arg("pad_slot_id"), pybind11::arg("null_block_id"), pybind11::arg("head_num"),
             pybind11::arg("query_start_loc_cpu"), pybind11::arg("cache_indices_cpu"),
             pybind11::arg("has_initial_state_cpu"));
}
}  // namespace mindspore::msa::fla_npu
