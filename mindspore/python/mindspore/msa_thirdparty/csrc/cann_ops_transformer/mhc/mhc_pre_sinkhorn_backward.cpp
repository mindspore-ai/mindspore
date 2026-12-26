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

#include <algorithm>
#include <iterator>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <tuple>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "cann_ops_transformer/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;

// MhcPreSinkhornBackward accepts ND descriptors at every rank. The ACLNN layer
// itself inserts Contiguous for all twelve inputs, so the bridge only has to
// describe the caller's logical storage shape, strides and offset truthfully.
std::shared_ptr<ascend::aclTensor> MhcPsbTensor(const ms::Tensor &tensor) {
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

// Twelve inputs then four outputs, all required and non-null in this ABI.
constexpr size_t kNumInputs = 12;
constexpr size_t kNumOutputs = 4;

class MhcPreSinkhornBackwardRunner final : public ms::pynative::PyboostRunner {
 public:
  explicit MhcPreSinkhornBackwardRunner(double hc_eps) : PyboostRunner("MhcPreSinkhornBackward"), hc_eps_(hc_eps) {}

  size_t CalcWorkspace() override {
    descriptors_.reserve(kNumInputs + kNumOutputs);
    (void)std::transform(inputs().cbegin(), inputs().cend(), std::back_inserter(descriptors_), MhcPsbTensor);
    (void)std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(descriptors_), MhcPsbTensor);
    // The ACLNN prototype takes hcEps as double while the OpDef attribute is a
    // float; the op_api forwards static_cast<float>(hcEps) to the kernel.
    using WorkspaceFunc = int (*)(
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      double, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnMhcPreSinkhornBackwardGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnMhcPreSinkhornBackwardGetWorkspaceSize is unavailable. Install a compatible CANN "
                           "ops_transformer native package that contains MhcPreSinkhornBackward. The "
                           "cann_ops_transformer Python wheel alone does not supply this kernel.";
    }
    auto status = query(descriptors_[0].get(), descriptors_[1].get(), descriptors_[2].get(), descriptors_[3].get(),
                        descriptors_[4].get(), descriptors_[5].get(), descriptors_[6].get(), descriptors_[7].get(),
                        descriptors_[8].get(), descriptors_[9].get(), descriptors_[10].get(), descriptors_[11].get(),
                        hc_eps_, descriptors_[12].get(), descriptors_[13].get(), descriptors_[14].get(),
                        descriptors_[15].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnMhcPreSinkhornBackwardGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnMhcPreSinkhornBackward";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  double hc_eps_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<std::shared_ptr<ascend::aclTensor>> descriptors_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

std::vector<ms::Tensor> MhcPreSinkhornBackward(const ms::Tensor &grad_hin, const ms::Tensor &grad_h_post,
                                               const ms::Tensor &grad_h_res, const ms::Tensor &x, const ms::Tensor &phi,
                                               const ms::Tensor &alpha, const ms::Tensor &bias, const ms::Tensor &h_pre,
                                               const ms::Tensor &hc_before_norm, const ms::Tensor &inv_rms,
                                               const ms::Tensor &sum_out, const ms::Tensor &norm_out, double hc_eps) {
  // Output shapes follow the documented contract: gradX mirrors x, gradPhi
  // mirrors phi, gradAlpha is (3,) and gradBias is (2N+N^2,) like bias.
  auto grad_x = ms::Tensor(x.data_type(), x.shape());
  auto grad_phi = ms::Tensor(phi.data_type(), phi.shape());
  auto grad_alpha = ms::Tensor(alpha.data_type(), alpha.shape());
  auto grad_bias = ms::Tensor(bias.data_type(), bias.shape());
  auto runner = std::make_shared<MhcPreSinkhornBackwardRunner>(hc_eps);
  runner->Run(
    {grad_hin, grad_h_post, grad_h_res, x, phi, alpha, bias, h_pre, hc_before_norm, inv_rms, sum_out, norm_out},
    {grad_x, grad_phi, grad_alpha, grad_bias});
  return {grad_x, grad_phi, grad_alpha, grad_bias};
}

auto PyboostMhcPreSinkhornBackward(const ms::Tensor &grad_hin, const ms::Tensor &grad_h_post,
                                   const ms::Tensor &grad_h_res, const ms::Tensor &x, const ms::Tensor &phi,
                                   const ms::Tensor &alpha, const ms::Tensor &bias, const ms::Tensor &h_pre,
                                   const ms::Tensor &hc_before_norm, const ms::Tensor &inv_rms,
                                   const ms::Tensor &sum_out, const ms::Tensor &norm_out, double hc_eps) {
  return ms::pynative::PyboostRunner::Call<4>(MhcPreSinkhornBackward, grad_hin, grad_h_post, grad_h_res, x, phi, alpha,
                                              bias, h_pre, hc_before_norm, inv_rms, sum_out, norm_out, hc_eps);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterMhcPreSinkhornBackward(pybind11::module_ &module) {
  module.def("mhc_pre_sinkhorn_backward", &PyboostMhcPreSinkhornBackward, pybind11::arg("grad_hin"),
             pybind11::arg("grad_h_post"), pybind11::arg("grad_h_res"), pybind11::arg("x"), pybind11::arg("phi"),
             pybind11::arg("alpha"), pybind11::arg("bias"), pybind11::arg("h_pre"), pybind11::arg("hc_before_norm"),
             pybind11::arg("inv_rms"), pybind11::arg("sum_out"), pybind11::arg("norm_out"), pybind11::arg("hc_eps"));
}
}  // namespace mindspore::msa::cann_ops_transformer
