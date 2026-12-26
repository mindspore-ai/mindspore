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

// ACLNN role order is (x, hRes, hOut, hPost); hRes is the only optional input.
constexpr size_t kHResRole = 1;
constexpr size_t kInputCount = 4;

// MhcPost is ND at every rank and the ACLNN layer copies its single result into
// the caller-provided output with l0op::ViewCopy, so the descriptors carry the
// logical view shape plus an explicit storage shape.
std::shared_ptr<ascend::aclTensor> MhcPostTensor(const ms::Tensor &tensor) {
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

class MhcPostRunner final : public ms::pynative::PyboostRunner {
 public:
  explicit MhcPostRunner(bool has_h_res) : PyboostRunner("MhcPost"), has_h_res_(has_h_res) {}

  size_t CalcWorkspace() override {
    descriptors_.reserve(kInputCount + outputs().size());
    // Only real tensors reach the runner input list. When h_res is absent the
    // inputs are (x, h_out, h_post) and the h_res slot stays a genuine nullptr
    // for the ACLNN layer, which distinguishes it from a descriptor over an
    // undefined Tensor.
    size_t slot = 0;
    for (size_t role = 0; role < kInputCount; ++role) {
      if (role == kHResRole && !has_h_res_) {
        descriptors_.push_back(std::shared_ptr<ascend::aclTensor>());
        continue;
      }
      descriptors_.push_back(MhcPostTensor(inputs()[slot++]));
    }
    (void)std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(descriptors_), MhcPostTensor);
    // Four inputs (hRes may be nullptr), then the preallocated output, then
    // workspaceSize/executor. This ACLNN carries no scalar attribute.
    using WorkspaceFunc = int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query = reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnMhcPostGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnMhcPostGetWorkspaceSize is unavailable. Install a compatible CANN "
                           "ops-transformer package containing MhcPost; the Python wrapping wheel alone does "
                           "not supply this kernel.";
    }
    auto status = query(descriptors_[0].get(), descriptors_[1].get(), descriptors_[2].get(), descriptors_[3].get(),
                        descriptors_[4].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnMhcPostGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnMhcPost";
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

ms::Tensor MhcPost(const ms::Tensor &x, const std::optional<ms::Tensor> &h_res, const ms::Tensor &h_out,
                   const ms::Tensor &h_post) {
  // This body runs after PyboostRunner materialized every stub node, so the
  // tensor accessors below are safe. Calling data_type()/shape() on an argument
  // before this point dereferences a not-yet-realized holder and aborts.
  const bool has_h_res = h_res.has_value() && h_res->is_defined();
  if (has_h_res && h_res->data_type() != mindspore::kNumberTypeFloat32) {
    MS_LOG(EXCEPTION) << "mhc_post: h_res dtype must be float32.";
  }
  auto output = ms::Tensor(x.data_type(), x.shape());
  auto runner = std::make_shared<MhcPostRunner>(has_h_res);
  if (has_h_res) {
    runner->Run({x, h_res.value(), h_out, h_post}, {output});
  } else {
    runner->Run({x, h_out, h_post}, {output});
  }
  return output;
}

auto PyboostMhcPost(const ms::Tensor &x, const std::optional<ms::Tensor> &h_res, const ms::Tensor &h_out,
                    const ms::Tensor &h_post) {
  // Only is_defined()-style checks are safe here: they read the holder pointer
  // without materializing the tensor. Everything that needs a dtype or shape
  // (including the optional h_res) belongs in MhcPost above.
  if (!x.is_defined() || !h_out.is_defined() || !h_post.is_defined()) {
    MS_LOG(EXCEPTION) << "mhc_post: x, h_out and h_post must be defined Tensors.";
  }
  return ms::pynative::PyboostRunner::Call<1>(MhcPost, x, h_res, h_out, h_post);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterMhcPost(pybind11::module_ &module) {
  module.def("mhc_post", &PyboostMhcPost, pybind11::arg("x"), pybind11::arg("h_res") = pybind11::none(),
             pybind11::arg("h_out"), pybind11::arg("h_post"));
}
}  // namespace mindspore::msa::cann_ops_transformer
