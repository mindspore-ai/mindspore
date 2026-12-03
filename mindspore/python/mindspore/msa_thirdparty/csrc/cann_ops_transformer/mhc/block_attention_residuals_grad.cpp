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
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "cann_ops_transformer/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;

// Every BlockAttentionResidualsGrad input and output is ND. The descriptors keep
// the logical shape and an explicit storage shape because the ACLNN layer copies
// the four results back with l0op::ViewCopy.
std::shared_ptr<ascend::aclTensor> GradTensor(const ms::Tensor &tensor) {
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

class BlockAttentionResidualsGradRunner final : public ms::pynative::PyboostRunner {
 public:
  explicit BlockAttentionResidualsGradRunner(int64_t valid_block_num)
      : PyboostRunner("BlockAttentionResidualsGrad"), valid_block_num_(valid_block_num) {}

  size_t CalcWorkspace() override {
    descriptors_.reserve(inputs().size() + outputs().size());
    (void)std::transform(inputs().cbegin(), inputs().cend(), std::back_inserter(descriptors_), GradTensor);
    (void)std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(descriptors_), GradTensor);
    // Seven inputs, the int64 attribute, then the four explicit outputs.
    using WorkspaceFunc =
      int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, int64_t, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnBlockAttentionResidualsGradGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnBlockAttentionResidualsGradGetWorkspaceSize is unavailable. Install a compatible "
                           "CANN ops-transformer package containing BlockAttentionResidualsGrad; the Python wrapping "
                           "wheel alone does not supply this kernel.";
    }
    auto status = query(descriptors_[0].get(), descriptors_[1].get(), descriptors_[2].get(), descriptors_[3].get(),
                        descriptors_[4].get(), descriptors_[5].get(), descriptors_[6].get(), valid_block_num_,
                        descriptors_[7].get(), descriptors_[8].get(), descriptors_[9].get(), descriptors_[10].get(),
                        &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnBlockAttentionResidualsGradGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnBlockAttentionResidualsGrad";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  int64_t valid_block_num_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<std::shared_ptr<ascend::aclTensor>> descriptors_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

std::vector<ms::Tensor> BlockAttentionResidualsGrad(const ms::Tensor &partial_block, const ms::Tensor &block_res,
                                                    const ms::Tensor &proj_weight, const ms::Tensor &norm_weight,
                                                    const ms::Tensor &grad_hidden_states, const ms::Tensor &inv_norm,
                                                    const ms::Tensor &probs, int64_t valid_block_num) {
  // Rank and cross-shape validation is the upstream wrapper's contract; the
  // ACLNN layer re-checks dtype, rank, shape and valid_block_num again. A cheap
  // rank guard here keeps a direct pybind call from indexing a short shape.
  if (partial_block.shape().size() < 2 || block_res.shape().size() < 3) {
    MS_LOG(EXCEPTION) << "block_attention_residuals_backward: partial_block needs rank 2 and block_res rank 3.";
  }
  const int64_t token_num = partial_block.shape()[0];
  const int64_t hidden_size = partial_block.shape()[1];
  const int64_t block_num = block_res.shape()[1];
  if (valid_block_num != -1 && valid_block_num != block_num) {
    MS_LOG(EXCEPTION) << "block_attention_residuals_backward: valid_block_num must be -1 or block_res.shape[1], got "
                      << valid_block_num;
  }
  auto grad_partial_block = ms::Tensor(partial_block.data_type(), {token_num, hidden_size});
  auto grad_block_res = ms::Tensor(block_res.data_type(), {token_num, block_num, hidden_size});
  auto grad_proj_weight = ms::Tensor(proj_weight.data_type(), {1, hidden_size});
  auto grad_norm_weight = ms::Tensor(norm_weight.data_type(), {hidden_size});
  auto runner = std::make_shared<BlockAttentionResidualsGradRunner>(valid_block_num);
  runner->Run({partial_block, block_res, proj_weight, norm_weight, grad_hidden_states, inv_norm, probs},
              {grad_partial_block, grad_block_res, grad_proj_weight, grad_norm_weight});
  return {grad_partial_block, grad_block_res, grad_proj_weight, grad_norm_weight};
}

auto PyboostBlockAttentionResidualsGrad(const ms::Tensor &partial_block, const ms::Tensor &block_res,
                                        const ms::Tensor &proj_weight, const ms::Tensor &norm_weight,
                                        const ms::Tensor &grad_hidden_states, const ms::Tensor &inv_norm,
                                        const ms::Tensor &probs, int64_t valid_block_num) {
  if (!partial_block.is_defined() || !block_res.is_defined() || !proj_weight.is_defined() ||
      !norm_weight.is_defined() || !grad_hidden_states.is_defined() || !inv_norm.is_defined() || !probs.is_defined()) {
    MS_LOG(EXCEPTION) << "block_attention_residuals_backward: every input must be a defined Tensor.";
  }
  return ms::pynative::PyboostRunner::Call<4>(BlockAttentionResidualsGrad, partial_block, block_res, proj_weight,
                                              norm_weight, grad_hidden_states, inv_norm, probs, valid_block_num);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterBlockAttentionResidualsBackward(pybind11::module_ &module) {
  module.def("block_attention_residuals_backward", &PyboostBlockAttentionResidualsGrad, pybind11::arg("partial_block"),
             pybind11::arg("block_res"), pybind11::arg("proj_weight"), pybind11::arg("norm_weight"),
             pybind11::arg("grad_hidden_states"), pybind11::arg("inv_norm"), pybind11::arg("probs"),
             pybind11::arg("valid_block_num"));
}
}  // namespace mindspore::msa::cann_ops_transformer
