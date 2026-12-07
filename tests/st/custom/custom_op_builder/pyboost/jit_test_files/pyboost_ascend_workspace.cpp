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

#include <chrono>
#include <future>
#include <memory>
#include <stdexcept>
#include <thread>
#include "acl/acl.h"
#include "ms_extension/api.h"

namespace {
class WorkspaceFill : public ms::pynative::PyboostRunner {
 public:
  WorkspaceFill() : PyboostRunner("WorkspaceFill") {}
  size_t CalcWorkspace() override { return kWorkspaceBytes; }

  void WaitForPreparationOf(WorkspaceFill &next) { next_prepared_ = next.prepared_.get_future(); }

  void ProcessWithWorkspace() override {
    backend_thread_ = std::this_thread::get_id();
    prepared_.set_value();
  }

  void LaunchKernel() override {
    // In async mode, keep this launch off the stream until the next workspace is allocated.
    if (next_prepared_.valid() && std::this_thread::get_id() != backend_thread_ &&
        next_prepared_.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
      throw std::runtime_error("Backend did not prepare the next workspace while this launch was pending");
    }
    if (aclrtMemsetAsync(workspace_ptr(), kWorkspaceBytes, 0, kWorkspaceBytes, stream()) != ACL_SUCCESS) {
      throw std::runtime_error("Failed to fill the workspace on the runner stream");
    }
  }

 private:
  static constexpr size_t kWorkspaceBytes = 4 * 1024 * 1024;
  std::thread::id backend_thread_;
  std::promise<void> prepared_;
  std::future<void> next_prepared_;
};
}  // namespace

PYBIND11_MODULE(MS_EXTENSION_NAME, m) {
  pybind11::class_<WorkspaceFill, std::shared_ptr<WorkspaceFill>>(m, "WorkspaceFill")
    .def(pybind11::init<>())
    .def("wait_for_preparation_of", &WorkspaceFill::WaitForPreparationOf)
    .def("submit", [](const std::shared_ptr<WorkspaceFill> &runner) {
      return ms::pynative::PyboostRunner::Call<0>([runner]() { runner->Run({}, {}); });
    });
}
