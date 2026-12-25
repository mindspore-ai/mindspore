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

#include "kernel/ascend/aclnn/kernel_mod_impl/customize/inplace_random_aclnn_kernel.h"
#include "kernel/ascend/aclnn/random_generator_kernel.h"
#include "kernel/ascend/aclnn/inplace_random_utils.h"
namespace mindspore::kernel {
namespace {
bool LaunchBoundedRandom(KernelTensor *input, int64_t from, int64_t to, KernelTensor *generator,
                         const device::DeviceContext *context, void *stream) {
  CheckRandomBounds(input->dtype_id(), from, to);
  auto gen = KernelGenerator(generator, context->device_context_key().device_id_);
  EnsurePytorchRandomModeInitialized();
  auto increment = RandomIncrement(input, static_cast<uint64_t>(to) - static_cast<uint64_t>(from));
  auto state = gen->PhiloxEngineInputs(increment);
  LAUNCH_RANDOM_OP("aclnnInplaceRandom", context, stream, input, from, to, state.seed, state.offset);
  return true;
}
}  // namespace

bool InplaceRandomAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                 const std::vector<KernelTensor *> &workspace,
                                 const std::vector<KernelTensor *> &outputs, void *stream) {
  auto input = inputs.at(0);
  auto from = inputs.at(1)->GetValueWithCheck<int64_t>();
  auto to = inputs.at(2)->GetValue()->isa<None>() ? RandomUpperBound(input->dtype_id())
                                                  : inputs.at(2)->GetValueWithCheck<int64_t>();
  return LaunchBoundedRandom(input, from, to, inputs.at(3), device_context_, stream);
}

bool InplaceRandomToAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &workspace,
                                   const std::vector<KernelTensor *> &outputs, void *stream) {
  return LaunchBoundedRandom(inputs.at(0), 0, inputs.at(1)->GetValueWithCheck<int64_t>(), inputs.at(2), device_context_,
                             stream);
}

bool InplaceRandomDefaultAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                        const std::vector<KernelTensor *> &workspace,
                                        const std::vector<KernelTensor *> &outputs, void *stream) {
  auto input = inputs.at(0);
  if (ascend_soc::IsAclnnOnly() && input->dtype_id() != kNumberTypeFloat64) {
    auto gen = KernelGenerator(inputs.at(1), device_context_->device_context_key().device_id_);
    auto state = gen->PhiloxEngineInputs(RandomIncrement(input));
    LAUNCH_RANDOM_OP("aclnnInplaceRandomWithoutFromTo", device_context_, stream, input, state.seed, state.offset);
    return true;
  }
  return LaunchBoundedRandom(input, 0, RandomUpperBound(input->dtype_id()), inputs.at(1), device_context_, stream);
}
MS_ACLNN_KERNEL_FACTORY_REG(InplaceRandom, InplaceRandomAscend);
MS_ACLNN_KERNEL_FACTORY_REG(InplaceRandomFrom, InplaceRandomFromAscend);
MS_ACLNN_KERNEL_FACTORY_REG(InplaceRandomTo, InplaceRandomToAscend);
MS_ACLNN_KERNEL_FACTORY_REG(InplaceRandomDefault, InplaceRandomDefaultAscend);
}  // namespace mindspore::kernel
