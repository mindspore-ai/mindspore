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
#include <functional>
#include <memory>
#include <string>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "cann_ops_nn/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;

// SituGlu accepts ND descriptors at every rank, including non-contiguous views.
std::shared_ptr<ascend::aclTensor> SituTensor(const ms::Tensor &tensor) {
  static const auto create = reinterpret_cast<ascend::_aclCreateTensor>(ascend::GetOpApiFunc("aclCreateTensor"));
  MS_EXCEPTION_IF_NULL(create);
  const auto &shape = tensor.shape();
  const auto strides = tensor.stride();
  const auto &storage = tensor.tensor()->storage_info();
  const auto &storage_shape = storage ? storage->ori_shape : shape;
  auto *descriptor = create(shape.data(), shape.size(), ascend::AclConverter::ConvertType(tensor.data_type()),
                            strides.data(), tensor.storage_offset(), ACL_FORMAT_ND, storage_shape.data(),
                            storage_shape.size(), tensor.tensor()->device_address()->GetMutablePtr());
  MS_EXCEPTION_IF_NULL(descriptor);
  return {descriptor, [](ascend::aclTensor *value) { ascend::Release(value); }};
}

class SituGluRunner final : public ms::pynative::PyboostRunner {
 public:
  SituGluRunner(int64_t dim, double beta, double linear_beta, bool activate_left)
      : PyboostRunner("SituGlu"), dim_(dim), beta_(beta), linear_beta_(linear_beta), activate_left_(activate_left) {}

  size_t CalcWorkspace() override {
    input_ = SituTensor(inputs()[0]);
    output_ = SituTensor(outputs()[0]);
    // Matches the generated ops-nn aclnn_situ_glu.h ABI (double, not float).
    using WorkspaceFunc = int (*)(const ascend::aclTensor *, int64_t, double, double, bool, const ascend::aclTensor *,
                                  uint64_t *, ascend::aclOpExecutor **);
    static const auto query = reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnSituGluGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnSituGluGetWorkspaceSize is unavailable. Install a compatible CANN ops-nn native "
                           "package containing SituGlu. For a custom OPP, configure ASCEND_CUSTOM_OPP_PATH "
                           "before starting Python; the cann_ops_nn Python wheel alone does not supply this kernel.";
    }
    auto status =
      query(input_.get(), dim_, beta_, linear_beta_, activate_left_, output_.get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnSituGluGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnSituGlu";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  int64_t dim_;
  double beta_;
  double linear_beta_;
  bool activate_left_;
  std::shared_ptr<ascend::aclTensor> input_;
  std::shared_ptr<ascend::aclTensor> output_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

ms::Tensor SituGlu(const ms::Tensor &x, int64_t dim, double beta, double linear_beta, bool activate_left) {
  auto shape = x.shape();
  const auto rank = static_cast<int64_t>(shape.size());
  if (rank < 1 || rank > 8) {
    MS_LOG(EXCEPTION) << "situ_glu: x rank must be in [1, 8].";
  }
  if (dim < -rank || dim >= rank) {
    MS_LOG(EXCEPTION) << "situ_glu: dim must be in [" << -rank << ", " << rank - 1 << "], got " << dim;
  }
  const auto axis = static_cast<size_t>(dim < 0 ? dim + rank : dim);
  if (shape[axis] % 2 != 0) {
    MS_LOG(EXCEPTION) << "situ_glu: x size at dim " << axis << " must be even, got " << shape[axis];
  }
  shape[axis] /= 2;
  auto output = ms::Tensor(x.data_type(), shape);
  auto runner = std::make_shared<SituGluRunner>(dim, beta, linear_beta, activate_left);
  runner->Run({x}, {output});
  return output;
}

auto PyboostSituGlu(const ms::Tensor &x, int64_t dim, double beta, double linear_beta, bool activate_left) {
  if (!x.is_defined()) {
    MS_LOG(EXCEPTION) << "situ_glu: x must be a defined Tensor.";
  }
  return ms::pynative::PyboostRunner::Call<1>(SituGlu, x, dim, beta, linear_beta, activate_left);
}
}  // namespace

namespace mindspore::msa::cann_ops_nn {
void RegisterSituGlu(pybind11::module_ &module) {
  module.def("situ_glu", &PyboostSituGlu, pybind11::arg("x"), pybind11::arg("dim"), pybind11::arg("beta"),
             pybind11::arg("linear_beta"), pybind11::arg("activate_left"));
}
}  // namespace mindspore::msa::cann_ops_nn
