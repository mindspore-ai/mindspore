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

#include <memory>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public MindSpore SDK header
#include "omni_training_custom_ops/bindings.h"

namespace mindspore::msa::omni_training_custom_ops {
namespace {
ms::Tensor MhcPost(const ms::Tensor &x, const ms::Tensor &h_res, const ms::Tensor &h_out, const ms::Tensor &h_post) {
  ms::Tensor output(x.data_type(), x.shape());
  auto runner = std::make_shared<ms::pynative::AclnnOpRunner>("aclnnAiInfraManifoldConstrainedHyperConnectionPost");
  runner->SetLaunchFunc(
    LAUNCH_ACLNN_FUNC(aclnnAiInfraManifoldConstrainedHyperConnectionPost, x, h_res, h_out, h_post, output));
  runner->Run({x, h_res, h_out, h_post}, {output});
  return output;
}
}  // namespace

void RegisterMhcPost(pybind11::module_ &module) {
  module.def("npu_ai_infra_manifold_constrained_hyper_connection_post", PYBOOST_CALLER(1, MhcPost));
}
}  // namespace mindspore::msa::omni_training_custom_ops
