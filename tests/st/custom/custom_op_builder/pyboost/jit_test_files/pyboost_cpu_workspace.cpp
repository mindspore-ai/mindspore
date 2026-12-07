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
#include <memory>
#include <stdexcept>
#include "ms_extension/api.h"
#include "include/runtime/hardware_abstract/device_context/device_context.h"

class WorkspaceLifetime : public ms::pynative::PyboostRunner {
 public:
  using PyboostRunner::PyboostRunner;

  size_t CalcWorkspace() override { return 4096; }

  void ProcessWithWorkspace() override { *static_cast<int32_t *>(workspace_ptr()) = 123; }

  void LaunchKernel() override {
    auto manager = _device_context_->device_res_manager_.get();
    auto other = static_cast<int32_t *>(manager->AllocateMemory(CalcWorkspace(), stream_id()));
    if (other == nullptr) {
      throw std::runtime_error("Failed to allocate competing buffer");
    }

    // A separate live allocation must not overwrite the workspace prepared before launch.
    *other = 456;
    auto result = static_cast<int32_t *>(outputs()[0].GetDataPtr());
    result[0] = other == workspace_ptr();
    result[1] = *static_cast<int32_t *>(workspace_ptr());
    manager->FreeMemory(other);
  }
};

ms::Tensor probe_workspace() {
  auto output = ms::Tensor(ms::TypeId::kNumberTypeInt32, {2});
  std::make_shared<WorkspaceLifetime>("WorkspaceLifetime")->Run({}, {output});
  return output;
}

PYBIND11_MODULE(MS_EXTENSION_NAME, m) {
  m.def("probe", []() { return ms::pynative::PyboostRunner::Call<1>(probe_workspace); });
}
