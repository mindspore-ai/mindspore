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

#include <cstring>
#include "kernel/cpu/cpu_kernel.h"
#include "include/runtime/hardware_abstract/kernel_base/ms_factory.h"
#include "ir/generator.h"

namespace mindspore::kernel {
class GeneratorSetStateCpuKernelMod : public NativeCpuKernelMod {
 public:
  bool Init(const std::vector<KernelTensor *> &, const std::vector<KernelTensor *> &) override { return true; }
  std::vector<KernelAttr> GetOpSupport() override { return {KernelAttr().AddSkipCheckAttr(true)}; }
  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &,
              const std::vector<KernelTensor *> &outputs) override {
    auto value = inputs.at(0)->GetValue();
    MS_EXCEPTION_IF_NULL(value);
    auto generator = value->cast<random::GeneratorPtr>();
    MS_EXCEPTION_IF_NULL(generator);
    auto state = std::make_shared<tensor::Tensor>(kNumberTypeUInt8, inputs.at(1)->GetShapeVector());
    if (state->Size() != inputs[1]->size()) MS_EXCEPTION(ValueError) << "Invalid Generator state size.";
    if (state->Size() != 0) std::memcpy(state->data_c(), inputs[1]->device_ptr(), state->Size());
    generator->impl()->SetState(state);
    *GetDeviceAddress<int64_t>(outputs, 0) = 0;
    return true;
  }
};
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, GeneratorSetState, GeneratorSetStateCpuKernelMod);
}  // namespace mindspore::kernel
