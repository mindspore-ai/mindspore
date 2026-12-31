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
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public MindSpore SDK header
#include "omni_training_custom_ops/bindings.h"

namespace mindspore::msa::omni_training_custom_ops {
namespace {
std::vector<ms::Tensor> MhcPostGrad(const ms::Tensor &grad_output, const ms::Tensor &x, const ms::Tensor &h_res,
                                    const ms::Tensor &h_out, const ms::Tensor &h_post) {
  const auto &shape = x.shape();
  if (shape.size() != 3 && shape.size() != 4) {
    MS_LOG(EXCEPTION) << "npu_ai_infra_mhc_post_grad expects x in TND or BSND layout.";
  }
  // Omni derives all four output shapes from x, even for the matrix and vector gradients.
  auto res_shape = shape;
  res_shape.back() = shape[shape.size() - 2];
  auto out_shape = shape;
  out_shape.erase(out_shape.end() - 2);
  auto post_shape = shape;
  post_shape.pop_back();

  ms::Tensor grad_x(x.data_type(), shape);
  ms::Tensor grad_res(h_res.data_type(), res_shape);
  ms::Tensor grad_out(h_out.data_type(), out_shape);
  ms::Tensor grad_post(h_post.data_type(), post_shape);
  auto runner = std::make_shared<ms::pynative::AclnnOpRunner>("aclnnAiInfraMhcPostGrad");
  runner->SetLaunchFunc(LAUNCH_ACLNN_FUNC(aclnnAiInfraMhcPostGrad, grad_output, x, h_res, h_out, h_post, grad_x,
                                          grad_res, grad_out, grad_post));
  runner->Run({grad_output, x, h_res, h_out, h_post}, {grad_x, grad_res, grad_out, grad_post});
  return {grad_x, grad_res, grad_out, grad_post};
}
}  // namespace

void RegisterMhcPostGrad(pybind11::module_ &module) {
  module.def("npu_ai_infra_mhc_post_grad", PYBOOST_CALLER(4, MhcPostGrad));
}
}  // namespace mindspore::msa::omni_training_custom_ops
