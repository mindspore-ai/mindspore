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

#ifndef MINDSPORE_INPLACE_RANDOM_GENERATOR_KERNEL_H_
#define MINDSPORE_INPLACE_RANDOM_GENERATOR_KERNEL_H_
#include "kernel/ascend/aclnn/kernel_mod_impl/aclnn_kernel_mod.h"
namespace mindspore::kernel {
class InplaceRandomAscend : public AclnnKernelMod {
 public:
  InplaceRandomAscend() : AclnnKernelMod("aclnnInplaceRandom") {}
  void GetWorkSpaceInfo(const std::vector<KernelTensor *> &, const std::vector<KernelTensor *> &) override {}
  std::vector<size_t> GetLaunchIgnoredInputAddressIdx() const override { return {3}; }
  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream) override;
};
class InplaceRandomDefaultAscend : public AclnnKernelMod {
 public:
  InplaceRandomDefaultAscend() : AclnnKernelMod("aclnnInplaceRandom") {}
  void GetWorkSpaceInfo(const std::vector<KernelTensor *> &, const std::vector<KernelTensor *> &) override {}
  std::vector<size_t> GetLaunchIgnoredInputAddressIdx() const override { return {1}; }
  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream) override;
};
class InplaceRandomToAscend : public AclnnKernelMod {
 public:
  InplaceRandomToAscend() : AclnnKernelMod("aclnnInplaceRandom") {}
  void GetWorkSpaceInfo(const std::vector<KernelTensor *> &, const std::vector<KernelTensor *> &) override {}
  std::vector<size_t> GetLaunchIgnoredInputAddressIdx() const override { return {2}; }
  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream) override;
};
using InplaceRandomFromAscend = InplaceRandomAscend;
}  // namespace mindspore::kernel
#endif
