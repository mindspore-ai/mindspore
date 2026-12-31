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
#include <cmath>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "cann_ops_transformer/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;

// TextGatedResidual is ND at every rank. Descriptors keep the logical view
// shape/stride plus an explicit storage shape, matching the other MHC bridges.
std::shared_ptr<ascend::aclTensor> TextGatedResidualTensor(const ms::Tensor &tensor) {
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

// Resolve an ACLNN entry point on first use and keep the original symbol name
// in the diagnostic so a missing OPP library is reported precisely.
template <typename Func>
Func ResolveAclnnApi(const char *name) {
  auto *func = reinterpret_cast<Func>(ascend::GetOpApiFunc(name));
  if (func == nullptr) {
    MS_LOG(EXCEPTION) << name
                      << " is unavailable. Install a compatible CANN ops-transformer package containing "
                         "TextGatedResidual; the Python wrapping wheel alone does not supply this kernel.";
  }
  return func;
}

void CheckAclnnStatus(const char *name, int status) {
  if (status != 0) {
    MS_LOG(EXCEPTION) << name << " failed: " << status;
  }
}

// ACLNN forward roles:
//   inputs:  x, wDown, wUp, wGateOptional, gammaOptional
//   outputs: mixed, injectOptional, invRmsOptional, downPreActOptional, upPreActOptional
constexpr size_t kFwdInputRoles = 5;
constexpr size_t kFwdOutputRoles = 5;
constexpr size_t kFwdWGateRole = 3;
constexpr size_t kFwdGammaRole = 4;
constexpr size_t kFwdInjectRole = 6;
constexpr size_t kFwdInvRmsRole = 7;

class TextGatedResidualRunner final : public ms::pynative::PyboostRunner {
 public:
  TextGatedResidualRunner(bool has_w_gate, bool has_gamma, int64_t channels, double eps, bool need_backward)
      : PyboostRunner("TextGatedResidual"),
        has_w_gate_(has_w_gate),
        has_gamma_(has_gamma),
        channels_(channels),
        eps_(eps),
        need_backward_(need_backward) {}

  size_t CalcWorkspace() override {
    descriptors_.clear();
    descriptors_.reserve(kFwdInputRoles + kFwdOutputRoles);
    // Only real tensors reach inputs(); optional roles keep a genuine nullptr
    // descriptor so the ACLNN layer can distinguish an absent tensor.
    size_t slot = 0;
    for (size_t role = 0; role < kFwdInputRoles; ++role) {
      const bool present = (role != kFwdWGateRole || has_w_gate_) && (role != kFwdGammaRole || has_gamma_);
      descriptors_.push_back(present ? TextGatedResidualTensor(inputs()[slot++])
                                     : std::shared_ptr<ascend::aclTensor>());
    }
    // Optional outputs stay genuine nullptr descriptors when absent. ACLNN
    // distinguishes nullptr from a descriptor over an empty [0] tensor and
    // requires injectOptional only when wGateOptional is present, plus the
    // three backward caches only when needBackward is true.
    for (size_t role = kFwdInputRoles; role < kFwdInputRoles + kFwdOutputRoles; ++role) {
      const bool present = (role != kFwdInjectRole || has_w_gate_) && (role < kFwdInvRmsRole || need_backward_);
      descriptors_.push_back(present ? TextGatedResidualTensor(outputs()[role - kFwdInputRoles])
                                     : std::shared_ptr<ascend::aclTensor>());
    }
    using WorkspaceFunc =
      int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, int64_t, double, bool, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query = ResolveAclnnApi<WorkspaceFunc>("aclnnTextGatedResidualGetWorkspaceSize");
    CheckAclnnStatus(
      "aclnnTextGatedResidualGetWorkspaceSize",
      query(descriptors_[0].get(), descriptors_[1].get(), descriptors_[2].get(), descriptors_[3].get(),
            descriptors_[4].get(), channels_, eps_, need_backward_, descriptors_[5].get(), descriptors_[6].get(),
            descriptors_[7].get(), descriptors_[8].get(), descriptors_[9].get(), &workspace_size_, &executor_));
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnTextGatedResidual";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  bool has_w_gate_;
  bool has_gamma_;
  int64_t channels_;
  double eps_;
  bool need_backward_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<std::shared_ptr<ascend::aclTensor>> descriptors_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

std::string FormatShape(const ShapeVector &shape) {
  std::string result = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) {
      result += ", ";
    }
    result += std::to_string(shape[i]);
  }
  return result + "]";
}

// Defensive checks for the raw bridge entry point, which is also reachable
// through _extension() without the Python wrapper's contract validation.
void ValidateTensorContract(const ms::Tensor &tensor, const char *op, const char *name,
                            const ShapeVector &expected_shape, mindspore::TypeId expected_dtype) {
  if (tensor.shape() != expected_shape) {
    MS_LOG(EXCEPTION) << op << ": " << name << " must have shape " << FormatShape(expected_shape) << ", but got "
                      << FormatShape(tensor.shape()) << ".";
  }
  if (tensor.data_type() != expected_dtype) {
    MS_LOG(EXCEPTION) << op << ": " << name << " has unexpected dtype " << tensor.data_type() << ".";
  }
}

void ValidateLowPrecisionDtype(const ms::Tensor &x, const char *op) {
  const auto dtype = x.data_type();
  if (dtype != mindspore::kNumberTypeFloat16 && dtype != mindspore::kNumberTypeBFloat16) {
    MS_LOG(EXCEPTION) << op << ": x dtype must be float16 or bfloat16.";
  }
}

void ValidateChannels(int64_t dim, int64_t channels, const char *op) {
  if (channels <= 0 || dim % channels != 0) {
    MS_LOG(EXCEPTION) << op << ": channels must be positive and D must be divisible by channels.";
  }
}

// Validate the forward contract before any ACLNN descriptor is built. Kept in
// its own function so the runner body stays within the repository complexity
// gate (CCN <= 19, NLOC <= 100).
void ValidateForwardShapes(const ms::Tensor &x, const ms::Tensor &w_down, const ms::Tensor &w_up,
                           const std::optional<ms::Tensor> &w_gate, int64_t channels,
                           const std::optional<ms::Tensor> &gamma, bool has_w_gate, bool has_gamma, double eps) {
  const char *op = "text_gated_residual";
  const auto &x_shape = x.shape();
  if (x_shape.size() != 3 || channels <= 0 || x_shape[2] % channels != 0) {
    MS_LOG(EXCEPTION) << op
                      << ": x must be rank-3 [B,S,D], channels must be positive and D must be "
                         "divisible by channels.";
  }
  if (!std::isfinite(eps) || eps < 0.0 || eps > static_cast<double>(std::numeric_limits<float>::max())) {
    MS_LOG(EXCEPTION) << op << ": eps must be a finite non-negative float32-representable number.";
  }
  ValidateLowPrecisionDtype(x, op);
  if (w_down.shape().size() != 2 || w_up.shape().size() != 2) {
    MS_LOG(EXCEPTION) << op << ": w_down and w_up must be rank-2.";
  }
  const int64_t dim = x_shape[2];
  const int64_t rank = w_down.shape()[0];
  const auto dtype = x.data_type();
  ValidateTensorContract(w_down, op, "w_down", {rank, dim}, dtype);
  ValidateTensorContract(w_up, op, "w_up", {dim, rank}, dtype);
  if (has_w_gate) {
    ValidateTensorContract(*w_gate, op, "w_gate", {channels, dim}, dtype);
  }
  if (has_gamma) {
    ValidateTensorContract(*gamma, op, "gamma", {dim}, mindspore::kNumberTypeFloat32);
  }
}

std::vector<ms::Tensor> TextGatedResidual(const ms::Tensor &x, const ms::Tensor &w_down, const ms::Tensor &w_up,
                                          const std::optional<ms::Tensor> &w_gate, int64_t channels,
                                          const std::optional<ms::Tensor> &gamma, double eps, bool need_backward) {
  // Tensor accessors are safe here: PyboostRunner has materialized every stub.
  const bool has_w_gate = w_gate.has_value() && w_gate->is_defined();
  const bool has_gamma = gamma.has_value() && gamma->is_defined();
  ValidateForwardShapes(x, w_down, w_up, w_gate, channels, gamma, has_w_gate, has_gamma, eps);
  const auto &x_shape = x.shape();
  const int64_t batch = x_shape[0];
  const int64_t seq = x_shape[1];
  const int64_t dim = x_shape[2];
  const int64_t hidden = dim / channels;
  const int64_t rank = w_down.shape()[0];
  const auto dtype = x.data_type();

  // The runner always receives five output slots; absent optional outputs are
  // zero-sized placeholders whose ACLNN descriptors stay nullptr in CalcWorkspace.
  auto mixed = ms::Tensor(dtype, ShapeVector{batch, seq, hidden});
  auto inject = ms::Tensor(dtype, has_w_gate ? ShapeVector{batch, seq, channels} : ShapeVector{0});
  auto inv_rms =
    ms::Tensor(mindspore::kNumberTypeFloat32, need_backward ? ShapeVector{batch, seq, channels} : ShapeVector{0});
  auto down_pre_act = ms::Tensor(dtype, need_backward ? ShapeVector{batch, seq, rank} : ShapeVector{0});
  auto up_pre_act = ms::Tensor(dtype, need_backward ? x_shape : ShapeVector{0});

  std::vector<ms::Tensor> inputs = {x, w_down, w_up};
  if (has_w_gate) {
    inputs.push_back(w_gate.value());
  }
  if (has_gamma) {
    inputs.push_back(gamma.value());
  }
  auto runner = std::make_shared<TextGatedResidualRunner>(has_w_gate, has_gamma, channels, eps, need_backward);
  runner->Run(inputs, {mixed, inject, inv_rms, down_pre_act, up_pre_act});
  return {mixed, inject, inv_rms, down_pre_act, up_pre_act};
}

auto PyboostTextGatedResidual(const ms::Tensor &x, const ms::Tensor &w_down, const ms::Tensor &w_up,
                              const std::optional<ms::Tensor> &w_gate, int64_t channels,
                              const std::optional<ms::Tensor> &gamma, double eps, bool need_backward) {
  if (!x.is_defined() || !w_down.is_defined() || !w_up.is_defined()) {
    MS_LOG(EXCEPTION) << "text_gated_residual: x, w_down and w_up must be defined Tensors.";
  }
  return ms::pynative::PyboostRunner::Call<5>(TextGatedResidual, x, w_down, w_up, w_gate, channels, gamma, eps,
                                              need_backward);
}

// ACLNN backward roles:
//   inputs:  gradMixed, x, wDown, wUp, invRms, downPreAct, up,
//            gradInjectOptional, wGateOptional, gammaOptional, injectOptional
//   outputs: dx, dwDown, dwUp, dwGateOptional, dgammaOptional
constexpr size_t kBwdInputRoles = 11;
constexpr size_t kBwdOutputRoles = 5;
constexpr size_t kBwdGradInjectRole = 7;
constexpr size_t kBwdWGateRole = 8;
constexpr size_t kBwdGammaRole = 9;
constexpr size_t kBwdInjectRole = 10;
constexpr size_t kBwdDWGateRole = 3;
constexpr size_t kBwdDGammaRole = 4;

class TextGatedResidualBackwardRunner final : public ms::pynative::PyboostRunner {
 public:
  TextGatedResidualBackwardRunner(bool has_w_gate, bool has_gamma, int64_t channels)
      : PyboostRunner("TextGatedResidualBackward"),
        has_w_gate_(has_w_gate),
        has_gamma_(has_gamma),
        channels_(channels) {}

  size_t CalcWorkspace() override {
    descriptors_.clear();
    descriptors_.reserve(kBwdInputRoles + kBwdOutputRoles);
    // grad_inject, w_gate and inject are present or omitted together, matching
    // the upstream C++ bridge's contract.
    size_t slot = 0;
    for (size_t role = 0; role < kBwdInputRoles; ++role) {
      const bool present =
        ((role != kBwdGradInjectRole && role != kBwdWGateRole && role != kBwdInjectRole) || has_w_gate_) &&
        (role != kBwdGammaRole || has_gamma_);
      descriptors_.push_back(present ? TextGatedResidualTensor(inputs()[slot++])
                                     : std::shared_ptr<ascend::aclTensor>());
    }
    // Optional output gradients stay genuine nullptr descriptors when their
    // corresponding inputs are absent, matching the upstream C++ bridge.
    // The runner always receives all five preallocated outputs, so role maps
    // directly to outputs()[role].
    for (size_t role = 0; role < kBwdOutputRoles; ++role) {
      const bool present = (role != kBwdDWGateRole || has_w_gate_) && (role != kBwdDGammaRole || has_gamma_);
      descriptors_.push_back(present ? TextGatedResidualTensor(outputs()[role]) : std::shared_ptr<ascend::aclTensor>());
    }
    using WorkspaceFunc =
      int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, int64_t, ascend::aclTensor *, ascend::aclTensor *,
              ascend::aclTensor *, ascend::aclTensor *, ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query = ResolveAclnnApi<WorkspaceFunc>("aclnnTextGatedResidualGradGetWorkspaceSize");
    CheckAclnnStatus("aclnnTextGatedResidualGradGetWorkspaceSize",
                     query(descriptors_[0].get(), descriptors_[1].get(), descriptors_[2].get(), descriptors_[3].get(),
                           descriptors_[4].get(), descriptors_[5].get(), descriptors_[6].get(), descriptors_[7].get(),
                           descriptors_[8].get(), descriptors_[9].get(), descriptors_[10].get(), channels_,
                           descriptors_[11].get(), descriptors_[12].get(), descriptors_[13].get(),
                           descriptors_[14].get(), descriptors_[15].get(), &workspace_size_, &executor_));
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnTextGatedResidualGrad";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  bool has_w_gate_;
  bool has_gamma_;
  int64_t channels_;
  std::vector<std::shared_ptr<ascend::aclTensor>> descriptors_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

void ValidateBackwardShapes(const ms::Tensor &grad_mixed, const std::optional<ms::Tensor> &grad_inject,
                            const ms::Tensor &x, const ms::Tensor &w_down, const ms::Tensor &w_up,
                            const std::optional<ms::Tensor> &w_gate, const std::optional<ms::Tensor> &gamma,
                            const ms::Tensor &inv_rms, const std::optional<ms::Tensor> &inject,
                            const ms::Tensor &down_pre_act, const ms::Tensor &up, int64_t channels, bool has_w_gate,
                            bool has_gamma) {
  const char *op = "text_gated_residual_backward";
  const auto &x_shape = x.shape();
  if (x_shape.size() != 3) {
    MS_LOG(EXCEPTION) << op << ": x must be rank-3 [B,S,D].";
  }
  ValidateChannels(x_shape[2], channels, op);
  if (w_down.shape().size() != 2 || w_up.shape().size() != 2) {
    MS_LOG(EXCEPTION) << op << ": w_down and w_up must be rank-2.";
  }
  ValidateLowPrecisionDtype(x, op);
  const int64_t batch = x_shape[0];
  const int64_t seq = x_shape[1];
  const int64_t dim = x_shape[2];
  const int64_t hidden = dim / channels;
  const int64_t rank = w_down.shape()[0];
  const auto dtype = x.data_type();
  ValidateTensorContract(grad_mixed, op, "grad_mixed", {batch, seq, hidden}, dtype);
  ValidateTensorContract(w_down, op, "w_down", {rank, dim}, dtype);
  ValidateTensorContract(w_up, op, "w_up", {dim, rank}, dtype);
  ValidateTensorContract(inv_rms, op, "inv_rms", {batch, seq, channels}, mindspore::kNumberTypeFloat32);
  ValidateTensorContract(down_pre_act, op, "down_pre_act", {batch, seq, rank}, dtype);
  ValidateTensorContract(up, op, "up", x_shape, dtype);
  if (has_w_gate) {
    ValidateTensorContract(*grad_inject, op, "grad_inject", {batch, seq, channels}, dtype);
    ValidateTensorContract(*w_gate, op, "w_gate", {channels, dim}, dtype);
    ValidateTensorContract(*inject, op, "inject", {batch, seq, channels}, dtype);
  }
  if (has_gamma) {
    ValidateTensorContract(*gamma, op, "gamma", {dim}, mindspore::kNumberTypeFloat32);
  }
}

std::vector<ms::Tensor> TextGatedResidualBackward(
  const ms::Tensor &grad_mixed, const std::optional<ms::Tensor> &grad_inject, const ms::Tensor &x,
  const ms::Tensor &w_down, const ms::Tensor &w_up, const std::optional<ms::Tensor> &w_gate,
  const std::optional<ms::Tensor> &gamma, const ms::Tensor &inv_rms, const std::optional<ms::Tensor> &inject,
  const ms::Tensor &down_pre_act, const ms::Tensor &up, int64_t channels) {
  const bool has_grad_inject = grad_inject.has_value() && grad_inject->is_defined();
  const bool has_w_gate = w_gate.has_value() && w_gate->is_defined();
  const bool has_gamma = gamma.has_value() && gamma->is_defined();
  const bool has_inject = inject.has_value() && inject->is_defined();
  if (has_grad_inject != has_w_gate || has_inject != has_w_gate) {
    MS_LOG(EXCEPTION) << "text_gated_residual_backward: grad_inject, w_gate and inject must be provided or "
                         "omitted together.";
  }
  ValidateBackwardShapes(grad_mixed, grad_inject, x, w_down, w_up, w_gate, gamma, inv_rms, inject, down_pre_act, up,
                         channels, has_w_gate, has_gamma);
  const auto &x_shape = x.shape();
  const auto dtype = x.data_type();

  auto dx = ms::Tensor(dtype, x_shape);
  auto dw_down = ms::Tensor(dtype, w_down.shape());
  auto dw_up = ms::Tensor(dtype, w_up.shape());
  // Empty placeholders are returned for absent optional gradients; the Python
  // layer consumes them only when the corresponding input is present.
  // dw_gate follows w_gate's dtype (and dgamma follows gamma's FP32 dtype),
  // matching the ACLNN contract and the upstream empty_like allocations.
  auto dw_gate = ms::Tensor(has_w_gate ? w_gate->data_type() : dtype, has_w_gate ? w_gate->shape() : ShapeVector{0});
  auto dgamma = ms::Tensor(mindspore::kNumberTypeFloat32, has_gamma ? gamma->shape() : ShapeVector{0});

  std::vector<ms::Tensor> inputs = {grad_mixed, x, w_down, w_up, inv_rms, down_pre_act, up};
  if (has_grad_inject) {
    inputs.push_back(grad_inject.value());
  }
  if (has_w_gate) {
    inputs.push_back(w_gate.value());
  }
  if (has_gamma) {
    inputs.push_back(gamma.value());
  }
  if (has_inject) {
    inputs.push_back(inject.value());
  }
  auto runner = std::make_shared<TextGatedResidualBackwardRunner>(has_w_gate, has_gamma, channels);
  runner->Run(inputs, {dx, dw_down, dw_up, dw_gate, dgamma});
  return {dx, dw_down, dw_up, dw_gate, dgamma};
}

auto PyboostTextGatedResidualBackward(const ms::Tensor &grad_mixed, const std::optional<ms::Tensor> &grad_inject,
                                      const ms::Tensor &x, const ms::Tensor &w_down, const ms::Tensor &w_up,
                                      const std::optional<ms::Tensor> &w_gate, const std::optional<ms::Tensor> &gamma,
                                      const ms::Tensor &inv_rms, const std::optional<ms::Tensor> &inject,
                                      const ms::Tensor &down_pre_act, const ms::Tensor &up, int64_t channels) {
  if (!grad_mixed.is_defined() || !x.is_defined() || !w_down.is_defined() || !w_up.is_defined() ||
      !inv_rms.is_defined() || !down_pre_act.is_defined() || !up.is_defined()) {
    MS_LOG(EXCEPTION) << "text_gated_residual_backward: required tensors must be defined.";
  }
  return ms::pynative::PyboostRunner::Call<5>(TextGatedResidualBackward, grad_mixed, grad_inject, x, w_down, w_up,
                                              w_gate, gamma, inv_rms, inject, down_pre_act, up, channels);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterTextGatedResidual(pybind11::module_ &module) {
  module.def("text_gated_residual", &PyboostTextGatedResidual, pybind11::arg("x"), pybind11::arg("w_down"),
             pybind11::arg("w_up"), pybind11::arg("w_gate") = pybind11::none(), pybind11::arg("channels"),
             pybind11::arg("gamma") = pybind11::none(), pybind11::arg("eps"), pybind11::arg("need_backward"));
  module.def("text_gated_residual_backward", &PyboostTextGatedResidualBackward, pybind11::arg("grad_mixed"),
             pybind11::arg("grad_inject") = pybind11::none(), pybind11::arg("x"), pybind11::arg("w_down"),
             pybind11::arg("w_up"), pybind11::arg("w_gate") = pybind11::none(),
             pybind11::arg("gamma") = pybind11::none(), pybind11::arg("inv_rms"),
             pybind11::arg("inject") = pybind11::none(), pybind11::arg("down_pre_act"), pybind11::arg("up"),
             pybind11::arg("channels"));
}
}  // namespace mindspore::msa::cann_ops_transformer
