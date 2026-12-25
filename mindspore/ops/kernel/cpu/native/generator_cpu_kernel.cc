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

#include "kernel/cpu/native/generator_cpu_kernel.h"
#include <cstring>
#include "ir/generator.h"

namespace mindspore::kernel::generator_cpu {
bool GeneratorCpuKernelMod::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &,
                                   const std::vector<KernelTensor *> &outputs) {
  if (inputs.size() != 2 || outputs.size() != 2 || inputs[1]->size() != sizeof(int64_t)) {
    MS_EXCEPTION(ValueError) << "Generator step requires a Generator and a scalar int64 step.";
  }
  auto value = inputs[0]->GetValue();
  MS_EXCEPTION_IF_NULL(value);
  auto generator = value->cast<random::GeneratorPtr>();
  MS_EXCEPTION_IF_NULL(generator);
  auto increment = *GetDeviceAddress<int64_t>(inputs, 1);
  if (increment < 0) MS_EXCEPTION(ValueError) << "Generator step must be non-negative.";
  auto [seed, offset] = random::StepLegacyGenerator(generator, static_cast<uint64_t>(increment));
  std::memcpy(GetDeviceAddress<int64_t>(outputs, 0), &seed, sizeof(seed));
  std::memcpy(GetDeviceAddress<int64_t>(outputs, 1), &offset, sizeof(offset));
  return true;
}
std::vector<KernelAttr> GeneratorCpuKernelMod::GetOpSupport() { return {KernelAttr().AddSkipCheckAttr(true)}; }
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, Generator, GeneratorCpuKernelMod);
}  // namespace mindspore::kernel::generator_cpu
