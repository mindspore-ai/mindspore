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
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "cann_ops_transformer/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;

// ACLNN role order is (grad_output, x, h_res, h_out, h_post); h_res is the only
// input that may be absent.
constexpr size_t kHResRole = 2;
constexpr size_t kInputCount = 5;

// MhcPostBackward is ND at every rank. The descriptors keep the logical shape
// and an explicit storage shape because the ACLNN layer copies the four results
// back into the caller-provided outputs with l0op::ViewCopy.
std::shared_ptr<ascend::aclTensor> MhcPostBackwardTensor(const ms::Tensor &tensor) {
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

class MhcPostBackwardRunner final : public ms::pynative::PyboostRunner {
 public:
  explicit MhcPostBackwardRunner(bool has_h_res) : PyboostRunner("MhcPostBackward"), has_h_res_(has_h_res) {}

  size_t CalcWorkspace() override {
    descriptors_.reserve(kInputCount + outputs().size());
    // Only real tensors reach the runner input list: when h_res is absent the
    // inputs are (grad_output, x, h_out, h_post), so h_res needs its own slot to
    // stay a genuine nullptr for the ACLNN layer.
    size_t slot = 0;
    for (size_t role = 0; role < kInputCount; ++role) {
      if (role == kHResRole && !has_h_res_) {
        descriptors_.push_back(std::shared_ptr<ascend::aclTensor>());
        continue;
      }
      descriptors_.push_back(MhcPostBackwardTensor(inputs()[slot++]));
    }
    // cppcheck: the output descriptors are a pure mapping; express it as std::transform.
    const auto &output_tensors = outputs();
    std::transform(output_tensors.begin(), output_tensors.end(), std::back_inserter(descriptors_),
                   [](const ms::Tensor &output) { return MhcPostBackwardTensor(output); });
    // Five inputs (hRes may be nullptr), then the four preallocated outputs,
    // then workspaceSize/executor. This ACLNN carries no scalar attribute.
    using WorkspaceFunc =
      int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, ascend::aclTensor *, ascend::aclTensor *,
              ascend::aclTensor *, ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnMhcPostBackwardGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnMhcPostBackwardGetWorkspaceSize is unavailable. Install a compatible CANN "
                           "ops-transformer package containing MhcPostBackward; the Python wrapping wheel alone "
                           "does not supply this kernel.";
    }
    auto status = query(descriptors_[0].get(), descriptors_[1].get(), descriptors_[2].get(), descriptors_[3].get(),
                        descriptors_[4].get(), descriptors_[5].get(), descriptors_[6].get(), descriptors_[7].get(),
                        descriptors_[8].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnMhcPostBackwardGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnMhcPostBackward";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  bool has_h_res_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<std::shared_ptr<ascend::aclTensor>> descriptors_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

std::vector<ms::Tensor> MhcPostBackward(const ms::Tensor &grad_output, const ms::Tensor &x,
                                        const std::optional<ms::Tensor> &h_res, const ms::Tensor &h_out,
                                        const ms::Tensor &h_post) {
  // The tensors are materialized before this runs, so numel() is safe here.
  const bool has_h_res = h_res.has_value() && h_res->is_defined() && h_res->numel() > 0;
  if (has_h_res && h_res->data_type() != mindspore::kNumberTypeFloat32) {
    MS_LOG(EXCEPTION) << "mhc_post_backward: h_res dtype must be float32.";
  }
  const auto &x_shape = x.shape();
  const int64_t rank = static_cast<int64_t>(x_shape.size());
  if (rank < 2) {
    MS_LOG(EXCEPTION) << "mhc_post_backward: x must be a 3D (TND) or 4D (BSND) tensor, got rank " << rank;
  }
  const int64_t n = x_shape[rank - 2];
  // grad_h_res is always float32: the provider accumulates it in float32 and
  // rejects any other dtype even when h_res itself is absent.
  ShapeVector grad_h_res_shape = x_shape;
  grad_h_res_shape[rank - 1] = n;
  auto grad_x = ms::Tensor(x.data_type(), x_shape);
  auto grad_h_res = ms::Tensor(mindspore::kNumberTypeFloat32, grad_h_res_shape);
  auto grad_h_out = ms::Tensor(h_out.data_type(), h_out.shape());
  auto grad_h_post = ms::Tensor(h_post.data_type(), h_post.shape());
  auto runner = std::make_shared<MhcPostBackwardRunner>(has_h_res);
  // The absent optional input is left out of the runner input list entirely; the
  // runner reserves its ACLNN role slot as a genuine nullptr descriptor.
  std::vector<ms::Tensor> inputs = {grad_output, x, h_out, h_post};
  if (has_h_res) {
    inputs.insert(inputs.begin() + static_cast<std::ptrdiff_t>(kHResRole), h_res.value());
  }
  runner->Run(inputs, {grad_x, grad_h_res, grad_h_out, grad_h_post});
  return {grad_x, grad_h_res, grad_h_out, grad_h_post};
}

auto PyboostMhcPostBackward(const ms::Tensor &grad_output, const ms::Tensor &x, const std::optional<ms::Tensor> &h_res,
                            const ms::Tensor &h_out, const ms::Tensor &h_post) {
  if (!grad_output.is_defined() || !x.is_defined() || !h_out.is_defined() || !h_post.is_defined()) {
    MS_LOG(EXCEPTION) << "mhc_post_backward: grad_output, x, h_out and h_post must be defined Tensors.";
  }
  // h_res dtype is validated after PyBoost materializes the stub inputs inside
  // Call; reading data_type() here would dereference an unrealized optional.
  return ms::pynative::PyboostRunner::Call<4>(MhcPostBackward, grad_output, x, h_res, h_out, h_post);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterMhcPostBackward(pybind11::module_ &module) {
  module.def("mhc_post_backward", &PyboostMhcPostBackward, pybind11::arg("grad_output"), pybind11::arg("x"),
             pybind11::arg("h_res") = pybind11::none(), pybind11::arg("h_out"), pybind11::arg("h_post"));
}
}  // namespace mindspore::msa::cann_ops_transformer
