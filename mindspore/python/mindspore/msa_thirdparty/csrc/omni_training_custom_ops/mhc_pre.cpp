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

ShapeVector Append(ShapeVector prefix, int64_t dim) {
  prefix.push_back(dim);
  return prefix;
}

void CheckPreApi() {
  using device::ascend::GetOpApiFunc;
  static const bool available =
    GetOpApiFunc("aclnnAiInfraManifoldConstrainedHyperConnectionPreGetWorkspaceSize") != nullptr &&
    GetOpApiFunc("aclnnAiInfraManifoldConstrainedHyperConnectionPre") != nullptr;
  if (!available) {
    MS_LOG(EXCEPTION) << "aclnnAiInfraManifoldConstrainedHyperConnectionPre or its GetWorkspaceSize API is missing. "
                      << "Install the Omni training OPP and set ASCEND_CUSTOM_OPP_PATH before starting Python.";
  }
}

std::vector<ms::Tensor> MhcPre(const ms::Tensor &x, const ms::Tensor &phi, const ms::Tensor &alpha,
                               const ms::Tensor &bias, const std::optional<ms::Tensor> &gamma, int64_t out_flag,
                               double norm_eps, double hc_eps) {
  if (x.numel() == 0 || phi.numel() == 0 || alpha.numel() == 0 || bias.numel() == 0) {
    MS_LOG(EXCEPTION) << "mHC pre requires nonempty x, phi, alpha and bias.";
  }
  const auto &shape = x.shape();
  if ((shape.size() != 3 && shape.size() != 4) || phi.shape().size() != 2) {
    MS_LOG(EXCEPTION) << "mHC pre requires x in TND or BSND format and a rank-2 projection matrix.";
  }
  const ShapeVector prefix(shape.begin(), shape.end() - 2);
  const auto n = shape[shape.size() - 2];
  if ((n != 4 && n != 6 && n != 8) || shape.back() > 65535 / n) {
    MS_LOG(EXCEPTION) << "mHC pre expects 4, 6 or 8 residual streams and N * D < 65536.";
  }
  const auto gates = Append(prefix, n);
  ms::Tensor h_in(x.data_type(), Append(prefix, shape.back()));
  ms::Tensor h_post(kFloat, gates);
  ms::Tensor h_comb_before(kFloat, Append(gates, n));
  // The device ABI requires all six output buffers, including for inference (out_flag == 0).
  ms::Tensor inv_rms(kFloat, prefix);
  ms::Tensor mm_res(kFloat, Append(prefix, phi.shape().front()));
  ms::Tensor h_pre(kFloat, gates);

  CheckPreApi();
  auto runner = std::make_shared<ms::pynative::AclnnOpRunner>("AiInfraManifoldConstrainedHyperConnectionPre");
  runner->SetLaunchFunc(LAUNCH_ACLNN_FUNC(aclnnAiInfraManifoldConstrainedHyperConnectionPre, x, phi, alpha, bias, gamma,
                                          out_flag, norm_eps, hc_eps, h_in, h_post, h_comb_before, inv_rms, mm_res,
                                          h_pre));
  std::vector<ms::Tensor> outputs{h_in, h_post, h_comb_before, inv_rms, mm_res, h_pre};
  std::vector<ms::Tensor> inputs{x, phi, alpha, bias};
  if (gamma.has_value()) {
    inputs.push_back(*gamma);
  }
  runner->Run(inputs, outputs);
  return outputs;
}
}  // namespace

void RegisterMhcPre(pybind11::module_ &module) {
  module.def("npu_manifold_constrained_hyper_connection_pre", PYBOOST_CALLER(6, MhcPre));
}
}  // namespace mindspore::msa::omni_training_custom_ops
