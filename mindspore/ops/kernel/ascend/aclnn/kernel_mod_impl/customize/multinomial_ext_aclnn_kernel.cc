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
#include "kernel/ascend/aclnn/kernel_mod_impl/customize/multinomial_ext_aclnn_kernel.h"
#include "kernel/ascend/aclnn/random_generator.h"

namespace mindspore::kernel {
bool MultinomialExtAscend::Launch(const std::vector<KernelTensor *> &inputs,
                                  const std::vector<KernelTensor *> &workspace,
                                  const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  const auto samples = inputs.at(1)->GetValueWithCheck<int64_t>();
  const auto replacement = inputs.at(2)->GetValueWithCheck<bool>();
  auto handle = inputs.at(3)->GetValue();
  std::optional<random::GeneratorPtr> generator;
  if (!handle->isa<None>()) {
    generator = handle->cast<random::GeneratorPtr>();
  }
  MS_EXCEPTION_IF_NULL(device_context_);
  auto gen = ResolveAscendGenerator(generator, device_context_->device_context_key().device_id_);
  auto increment = MultinomialIncrement(inputs.at(0)->GetShapeVector(), samples, replacement);
  auto state = gen->PhiloxEngineInputs(increment);
  // Create the executor with the state reserved for this execution, including static graphs.
  uint64_t hash_id = 0;
  auto [size, executor, release, hash, cache] =
    GEN_EXECUTOR_BOOST(op_type_, hash_id, inputs.at(0), samples, replacement, state.seed, state.offset, outputs.at(0));
  if (size == 0) {
    RUN_OP_API_ASYNC(op_type_, nullptr, 0, executor, stream_ptr, release);
  } else {
    auto *workspace_context =
      device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(device_context_->device_context_key());
    auto memory = std::make_shared<kernel::MemBlock>(workspace_context, size, stream_ptr);
    RUN_OP_API_ASYNC(op_type_, memory->ptr_, size, executor, stream_ptr, release);
  }
  return true;
}
MS_ACLNN_KERNEL_FACTORY_REG(MultinomialExt, MultinomialExtAscend);
}  // namespace mindspore::kernel
