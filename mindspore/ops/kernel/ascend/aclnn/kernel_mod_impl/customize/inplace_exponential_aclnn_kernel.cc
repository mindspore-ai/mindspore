/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "kernel/ascend/aclnn/kernel_mod_impl/customize/inplace_exponential_aclnn_kernel.h"
#include <cmath>
#include <functional>
#include <numeric>
#include <limits>
#include "kernel/ascend/aclnn/random_generator_kernel.h"
#include "utils/value_utils.h"
#include "mindspore/ops/ops_utils/op_utils.h"
namespace mindspore::kernel {
bool InplaceExponentialAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                      const std::vector<KernelTensor *> &workspace,
                                      const std::vector<KernelTensor *> &outputs, void *stream) {
  auto x = inputs.at(0);
  auto scalar = device::ascend::ConvertKernelTensor<ScalarPtr>(inputs.at(1));
  auto lambda = GetScalarCastValue<double>("InplaceExponential", ops::FetchRealScalar(scalar));
  if (!(lambda > 0.0)) MS_EXCEPTION(ValueError) << "exponential_ expects lambd > 0.";
  if (std::isinf(lambda)) {
    LAUNCH_RANDOM_OP("aclnnInplaceZero", device_context_, stream, x);
    return true;
  }
  auto gen = KernelGenerator(inputs.at(2), device_context_->device_context_key().device_id_);
  const bool use_sim_thread = ascend_soc::IsAclnnOnly() && x->dtype_id() != kNumberTypeFloat64;
  if (!use_sim_thread) EnsurePytorchRandomModeInitialized();
  auto state = gen->PhiloxEngineInputs(RandomIncrement(x));
  if (use_sim_thread) {
    const auto shape = x->GetShapeVector();
    const auto count = std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>());
    LAUNCH_RANDOM_OP("aclnnSimThreadExponential", device_context_, stream, x, count, lambda, state.seed, state.offset);
    return true;
  }
  auto number = [](double value) -> ScalarPtr { return std::make_shared<FP64Imm>(value); };
  LAUNCH_RANDOM_OP("aclnnInplaceUniform", device_context_, stream, x, 0.0, 1.0, state.seed, state.offset);
  bool double_type = x->dtype_id() == kNumberTypeFloat64;
  if (double_type) {
    LAUNCH_RANDOM_OP("aclnnInplaceAdds", device_context_, stream, x, number(-1.), number(1.));
    LAUNCH_RANDOM_OP("aclnnInplaceMuls", device_context_, stream, x, number(-1.));
  } else {
    LAUNCH_RANDOM_OP("aclnnInplaceMuls", device_context_, stream, x, number(-1.));
    LAUNCH_RANDOM_OP("aclnnInplaceAdds", device_context_, stream, x, number(1.), number(1.));
    double eps;
    switch (x->dtype_id()) {
      case kNumberTypeFloat16:
        eps = 0x1p-11;
        break;
      case kNumberTypeBFloat16:
        eps = 0x1p-8;
        break;
      case kNumberTypeFloat32:
        eps = 0x1p-24;
        break;
      default:
        MS_EXCEPTION(TypeError) << "exponential_ requires a floating point tensor.";
    }
    LAUNCH_RANDOM_OP("aclnnInplaceClampMax", device_context_, stream, x, number(1. - eps));
  }
  LAUNCH_RANDOM_OP("aclnnInplaceLog", device_context_, stream, x);
  if (double_type) {
    LAUNCH_RANDOM_OP("aclnnInplaceDivs", device_context_, stream, x, number(-lambda));
    LAUNCH_RANDOM_OP("aclnnInplaceAdds", device_context_, stream, x, number(std::numeric_limits<double>::min()),
                     number(1.));
  } else {
    LAUNCH_RANDOM_OP("aclnnInplaceMuls", device_context_, stream, x, number(-1. / lambda));
  }
  return true;
}
MS_ACLNN_KERNEL_FACTORY_REG(InplaceExponential, InplaceExponentialAscend);
}  // namespace mindspore::kernel
