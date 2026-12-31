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

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public MindSpore SDK header
#include "omni_training_custom_ops/bindings.h"

namespace mindspore::msa::omni_training_custom_ops {
namespace {
constexpr auto kFloat = ms::TypeId::kNumberTypeFloat32;

bool HasPreGradV2() {
  using device::ascend::GetOpApiFunc;
  static const bool available =
    GetOpApiFunc("aclnnAiInfraManifoldConstrainedHyperConnectionPreGradV2GetWorkspaceSize") != nullptr &&
    GetOpApiFunc("aclnnAiInfraManifoldConstrainedHyperConnectionPreGradV2") != nullptr;
  if (!available) {
    static const bool has_v1 =
      GetOpApiFunc("aclnnAiInfraManifoldConstrainedHyperConnectionPreGradGetWorkspaceSize") != nullptr &&
      GetOpApiFunc("aclnnAiInfraManifoldConstrainedHyperConnectionPreGrad") != nullptr;
    if (!has_v1) {
      MS_LOG(EXCEPTION) << "Missing aclnnAiInfraManifoldConstrainedHyperConnectionPreGrad and PreGradV2 API pairs. "
                        << "Install the Omni training OPP and set ASCEND_CUSTOM_OPP_PATH before starting Python.";
    }
  }
  return available;
}

std::vector<ms::Tensor> MhcPreGrad(const ms::Tensor &x, const ms::Tensor &phi, const ms::Tensor &alpha,
                                   const ms::Tensor &h_in_grad, const ms::Tensor &h_post_grad,
                                   const ms::Tensor &h_comb_before_grad, const ms::Tensor &inv_rms,
                                   const ms::Tensor &mm_res, const ms::Tensor &h_pre, const ms::Tensor &h_post,
                                   const std::optional<ms::Tensor> &gamma, double hc_eps,
                                   const std::optional<ms::Tensor> &grad_x_post) {
  std::vector<ms::Tensor> inputs{x,       phi,    alpha, h_in_grad, h_post_grad, h_comb_before_grad,
                                 inv_rms, mm_res, h_pre, h_post};
  for (const auto &tensor : inputs) {
    if (tensor.numel() == 0) {
      MS_LOG(EXCEPTION) << "mHC pre backward requires nonempty input tensors.";
    }
  }
  const auto &in_shape = h_in_grad.shape();
  const auto &post_shape = h_post_grad.shape();
  if ((in_shape.size() != 2 && in_shape.size() != 3) || post_shape.size() != in_shape.size()) {
    MS_LOG(EXCEPTION) << "h_in_grad and h_post_grad must both have rank 2 or both have rank 3.";
  }
  const auto n = post_shape.back();
  const auto d = in_shape.back();
  if ((n != 4 && n != 6 && n != 8) || d > 65535 / n) {
    MS_LOG(EXCEPTION) << "mHC pre backward expects 4, 6 or 8 residual streams and N * D < 65536.";
  }
  const auto rows = n * (n + 2);
  ShapeVector dx_shape = in_shape;
  dx_shape.insert(dx_shape.end() - 1, n);
  ms::Tensor dx(h_in_grad.data_type(), dx_shape);
  ms::Tensor dphi(kFloat, {rows, n * d});
  ms::Tensor dalpha(kFloat, {3});
  ms::Tensor dbias(kFloat, {rows});
  ms::Tensor dgamma(kFloat, {n, d});
  if (gamma.has_value()) {
    inputs.push_back(*gamma);
  }
  auto runner = std::make_shared<ms::pynative::AclnnOpRunner>("AiInfraManifoldConstrainedHyperConnectionPreGrad");
  // Omni 1.5 passes the residual gradient only when both V2 entry points are present.
  if (HasPreGradV2()) {
    if (grad_x_post.has_value()) {
      inputs.push_back(*grad_x_post);
    }
    runner->SetLaunchFunc(LAUNCH_ACLNN_FUNC(aclnnAiInfraManifoldConstrainedHyperConnectionPreGradV2, x, phi, alpha,
                                            h_in_grad, h_post_grad, h_comb_before_grad, inv_rms, mm_res, h_pre, h_post,
                                            gamma, grad_x_post, hc_eps, dx, dphi, dalpha, dbias, dgamma));
  } else {
    runner->SetLaunchFunc(LAUNCH_ACLNN_FUNC(aclnnAiInfraManifoldConstrainedHyperConnectionPreGrad, x, phi, alpha,
                                            h_in_grad, h_post_grad, h_comb_before_grad, inv_rms, mm_res, h_pre, h_post,
                                            gamma, hc_eps, dx, dphi, dalpha, dbias, dgamma));
  }
  std::vector<ms::Tensor> outputs{dx, dphi, dalpha, dbias, dgamma};
  runner->Run(inputs, outputs);
  return outputs;
}
}  // namespace

void RegisterMhcPreGrad(pybind11::module_ &module) {
  module.def("npu_manifold_constrained_hyper_connection_pre_grad", PYBOOST_CALLER(5, MhcPreGrad));
}
}  // namespace mindspore::msa::omni_training_custom_ops
