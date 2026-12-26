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

constexpr aclFormat kAclFormatNd = ACL_FORMAT_ND;

// The backward operator always uses logical-layout ND descriptors for x/dx and
// ND for weight/db/state; only y/dy carry the physical BNSD/NTD layout, which is
// the caller's own tensor shape.
std::shared_ptr<ascend::aclTensor> NdTensor(const ms::Tensor &tensor) {
  static const auto create = reinterpret_cast<ascend::_aclCreateTensor>(ascend::GetOpApiFunc("aclCreateTensor"));
  MS_EXCEPTION_IF_NULL(create);
  const auto &shape = tensor.shape();
  const auto strides = tensor.stride();
  const auto &storage = tensor.tensor()->storage_info();
  const auto &storage_shape = storage ? storage->ori_shape : shape;
  auto *descriptor = create(shape.data(), shape.size(), ascend::AclConverter::ConvertType(tensor.data_type()),
                            strides.data(), tensor.storage_offset(), kAclFormatNd, storage_shape.data(),
                            storage_shape.size(), tensor.tensor()->device_address()->GetMutablePtr());
  MS_EXCEPTION_IF_NULL(descriptor);
  return {descriptor, [](ascend::aclTensor *value) { ascend::Release(value); }};
}

// Undefined optional inputs must stay null descriptors; defined ones use the same
// logical ND descriptor as the required inputs.
std::shared_ptr<ascend::aclTensor> OptionalNdTensor(const ms::Tensor &tensor) {
  return tensor.is_defined() ? NdTensor(tensor) : nullptr;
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

class CausalConv1dBwdRunner final : public ms::pynative::PyboostRunner {
 public:
  CausalConv1dBwdRunner(std::vector<ms::Tensor> tensors, int64_t activation, std::string input_layout,
                        HostInts query_start_loc)
      : PyboostRunner("CausalConv1dBwd"),
        tensors_(std::move(tensors)),
        activation_(activation),
        input_layout_(std::move(input_layout)),
        query_start_loc_(std::move(query_start_loc)) {}

  size_t CalcWorkspace() override {
    // tensors_ holds x, y, weight, dy, initial_state, dht; undefined entries stay null.
    constexpr size_t kTensorInputs = 6;
    descriptors_.reserve(kTensorInputs + 4);
    (void)std::transform(tensors_.cbegin(), tensors_.cend(), std::back_inserter(descriptors_), OptionalNdTensor);
    const auto &outs = outputs();
    (void)std::transform(outs.cbegin(), outs.cend(), std::back_inserter(descriptors_), NdTensor);
    query_start_loc_descriptor_ = HostIntsView(query_start_loc_);
    // Argument order matches the installed aclnn_causal_conv1d_bwd.h prototype.
    using WorkspaceFunc =
      int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclIntArray *, int64_t, char *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnCausalConv1dBwdGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnCausalConv1dBwdGetWorkspaceSize is unavailable. Install a compatible fla_npu OPP "
                           "and configure ASCEND_CUSTOM_OPP_PATH before starting Python.";
    }
    char *layout = const_cast<char *>(input_layout_.c_str());
    auto status = query(descriptors_[0].get(), descriptors_[1].get(), descriptors_[2].get(), descriptors_[3].get(),
                        descriptors_[4].get(), descriptors_[5].get(), query_start_loc_descriptor_.get(), activation_,
                        layout, descriptors_[6].get(), descriptors_[7].get(), descriptors_[8].get(),
                        descriptors_[9].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnCausalConv1dBwdGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnCausalConv1dBwd";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<ms::Tensor> tensors_;
  int64_t activation_;
  std::string input_layout_;
  HostInts query_start_loc_;
  std::vector<std::shared_ptr<ascend::aclTensor>> descriptors_;
  std::shared_ptr<ascend::aclIntArray> query_start_loc_descriptor_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

void CheckBackwardLayout(const std::optional<ms::Tensor> &y, int64_t activation, const std::string &input_layout) {
  if (input_layout != "BSND" && input_layout != "BSH" && input_layout != "BNSD" && input_layout != "TND" &&
      input_layout != "NTD") {
    MS_LOG(EXCEPTION) << "causal_conv1d_bwd: input_layout must be BSND, BSH, BNSD, TND or NTD, got " << input_layout;
  }
  if (activation != 0 && activation != 1 && activation != 2) {
    MS_LOG(EXCEPTION) << "causal_conv1d_bwd: activation must be 0, 1 or 2, got " << activation;
  }
  if (activation != 0 && !y.has_value()) {
    MS_LOG(EXCEPTION) << "causal_conv1d_bwd: y is required when activation is 1 or 2";
  }
}

std::vector<ms::Tensor> CausalConv1dBwd(const ms::Tensor &x, const std::optional<ms::Tensor> &y,
                                        const ms::Tensor &weight, const ms::Tensor &dy,
                                        const std::optional<ms::Tensor> &initial_state,
                                        const std::optional<ms::Tensor> &dht, int64_t activation,
                                        const std::string &input_layout, const HostInts &query_start_loc) {
  CheckBackwardLayout(y, activation, input_layout);
  const auto &x_shape = x.shape();
  const auto &weight_shape = weight.shape();
  if (weight_shape.size() != 2) {
    MS_LOG(EXCEPTION) << "causal_conv1d_bwd: weight must be rank 2 [W, D], got rank " << weight_shape.size();
  }
  const bool packed = input_layout == "TND" || input_layout == "NTD";
  if (packed && !query_start_loc.has_value()) {
    MS_LOG(EXCEPTION) << "causal_conv1d_bwd: query_start_loc is required for TND/NTD";
  }
  // TND/NTD carry one initial state per segment; the other layouts one per batch row.
  int64_t state_rows = packed ? static_cast<int64_t>(query_start_loc->size()) - 1 : x_shape[0];
  if (state_rows < 0) {
    MS_LOG(EXCEPTION) << "causal_conv1d_bwd: query_start_loc must hold at least one segment";
  }

  auto out_dx = ms::Tensor(x.data_type(), x_shape);
  auto out_dw = ms::Tensor(weight.data_type(), weight_shape);
  auto out_db = ms::Tensor(weight.data_type(), ShapeVector{weight_shape[1]});
  auto out_dh0 = ms::Tensor(x.data_type(), ShapeVector{state_rows, weight_shape[0], weight_shape[1]});
  // tensors_ keeps the full 6-slot ACLNN argument order (x, y, weight, dy,
  // initial_state, dht) for CalcWorkspace, where undefined slots stay null. The
  // Run inputs only carry the tensors that are actually defined so Pyboost
  // tracks their device addresses and stream dependencies.
  std::vector<ms::Tensor> run_inputs{x, weight, dy};
  std::vector<ms::Tensor> tensors{x, weight, dy};
  if (y.has_value()) {
    tensors.insert(tensors.begin() + 1, y.value());
    run_inputs.insert(run_inputs.begin() + 1, y.value());
  } else {
    tensors.insert(tensors.begin() + 1, ms::Tensor());
  }
  for (const auto *item : {&initial_state, &dht}) {
    if (item->has_value()) {
      run_inputs.push_back(item->value());
      tensors.push_back(item->value());
    } else {
      tensors.push_back(ms::Tensor());
    }
  }
  auto runner = std::make_shared<CausalConv1dBwdRunner>(std::move(tensors), activation, input_layout, query_start_loc);
  runner->Run(run_inputs, {out_dx, out_dw, out_db, out_dh0});
  return {out_dx, out_dw, out_db, out_dh0};
}

auto PyboostCausalConv1dBwd(const ms::Tensor &x, const std::optional<ms::Tensor> &y, const ms::Tensor &weight,
                            const ms::Tensor &dy, const std::optional<ms::Tensor> &initial_state,
                            const std::optional<ms::Tensor> &dht, int64_t activation, const std::string &input_layout,
                            const HostInts &query_start_loc) {
  return ms::pynative::PyboostRunner::Call<4>(CausalConv1dBwd, x, y, weight, dy, initial_state, dht, activation,
                                              input_layout, query_start_loc);
}
}  // namespace

namespace mindspore::msa::fla_npu {
void RegisterCausalConv1dBwd(pybind11::module_ &module) {
  module.def("causal_conv1d_bwd", &PyboostCausalConv1dBwd, pybind11::arg("x"), pybind11::arg("y"),
             pybind11::arg("weight"), pybind11::arg("dy"), pybind11::arg("initial_state"), pybind11::arg("dht"),
             pybind11::arg("activation"), pybind11::arg("input_layout"), pybind11::arg("query_start_loc"));
}
}  // namespace mindspore::msa::fla_npu
