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

#ifndef MINDSPORE_ASCEND_ACLNN_RANDOM_GENERATOR_KERNEL_H_
#define MINDSPORE_ASCEND_ACLNN_RANDOM_GENERATOR_KERNEL_H_
#include "kernel/ascend/aclnn/random_generator.h"
#include "kernel/ascend/aclnn/kernel_mod_impl/aclnn_kernel_mod.h"

namespace mindspore::kernel {
inline std::shared_ptr<device::ascend::AscendGeneratorImpl> KernelGenerator(KernelTensor *input, uint32_t device_id) {
  auto value = input->GetValue();
  MS_EXCEPTION_IF_NULL(value);
  std::optional<random::GeneratorPtr> generator;
  if (!value->isa<None>()) generator = value->cast<random::GeneratorPtr>();
  return ResolveAscendGenerator(generator, device_id);
}
inline uint64_t RandomIncrement(KernelTensor *tensor, std::optional<uint64_t> range = std::nullopt) {
  auto shape = tensor->GetShapeVector();
  auto storage = tensor->tensor_storage_info();
  ShapeVector strides(shape.size(), 1);
  if (storage != nullptr) {
    strides = storage->strides;
  } else {
    for (size_t i = shape.size(); i > 1; --i) strides[i - 2] = strides[i - 1] * shape[i - 1];
  }
  return RandomIncrement(shape, strides, tensor->dtype_id(), range);
}
// RNG state is an execution input. Create the executor after reserving state,
// including on repeated launches of a statically compiled graph.
// Keep a distinct ACLNN function cache at each call site, including kernels
// with the same C++ argument types but different ACLNN entry points.
#define LAUNCH_RANDOM_OP(op, context, stream, ...)                                                       \
  [](const std::string &api, const device::DeviceContext *ctx, void *stream_ptr, const auto &...args) {  \
    MS_EXCEPTION_IF_NULL(stream_ptr);                                                                    \
    uint64_t hash_id = 0;                                                                                \
    auto [size, executor, release, hash, cache] = GEN_EXECUTOR_BOOST(api, hash_id, args...);             \
    if (size == 0) {                                                                                     \
      RUN_OP_API_ASYNC(api, nullptr, 0, executor, stream_ptr, release);                                  \
    } else {                                                                                             \
      auto *mutable_context =                                                                            \
        device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(ctx->device_context_key()); \
      auto memory = std::make_shared<kernel::MemBlock>(mutable_context, size, stream_ptr);               \
      RUN_OP_API_ASYNC(api, memory->ptr_, size, executor, stream_ptr, release);                          \
    }                                                                                                    \
  }(op, context, stream, __VA_ARGS__)
}  // namespace mindspore::kernel
#endif
