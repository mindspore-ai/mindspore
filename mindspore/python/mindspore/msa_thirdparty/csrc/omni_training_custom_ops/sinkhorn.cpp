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
#include <limits>
#include <memory>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- installed MindSpore SDK
#include "omni_training_custom_ops/bindings.h"

namespace mindspore::msa::omni_training_custom_ops {
namespace {
std::vector<ms::Tensor> Sinkhorn(const ms::Tensor &x, int64_t out_flag, double eps, int64_t num_iters) {
  const auto &shape = x.shape();
  if ((shape.size() != 3 && shape.size() != 4) || x.numel() == 0) {
    MS_LOG(EXCEPTION) << "npu_sinkhorn expects a nonempty [T, N, N] or [B, S, N, N] input";
  }
  const int64_t n = shape.back();
  if (n != shape[shape.size() - 2] || num_iters <= 0 || num_iters > std::numeric_limits<int64_t>::max() / 2) {
    MS_LOG(EXCEPTION) << "npu_sinkhorn requires square matrices and a positive, representable iteration count";
  }
  ShapeVector norm_shape{0};
  ShapeVector sum_shape{0};
  if (out_flag != 0) {
    // Iteration-major caches store the token dimensions last, unlike the result.
    norm_shape = {2 * num_iters, n, n};
    sum_shape = {2 * num_iters, n};
    norm_shape.insert(norm_shape.end(), shape.begin(), shape.end() - 2);
    sum_shape.insert(sum_shape.end(), shape.begin(), shape.end() - 2);
  }
  ms::Tensor output(x.data_type(), shape);
  ms::Tensor norm(x.data_type(), norm_shape);
  ms::Tensor sum(x.data_type(), sum_shape);
  auto runner = std::make_shared<ms::pynative::AclnnOpRunner>("aclnnManifoldConstrainedHyperConnectionSinkhornEnhance");
  runner->SetLaunchFunc(LAUNCH_ACLNN_FUNC(aclnnManifoldConstrainedHyperConnectionSinkhornEnhance, x, out_flag, eps,
                                          num_iters, output, norm, sum));
  runner->Run({x}, {output, norm, sum});
  return {output, norm, sum};
}
}  // namespace

void RegisterSinkhorn(pybind11::module_ &module) { module.def("npu_sinkhorn", PYBOOST_CALLER(3, Sinkhorn)); }
}  // namespace mindspore::msa::omni_training_custom_ops
