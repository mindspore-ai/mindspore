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

#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "cann_ops_transformer/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;

constexpr int64_t kPartialBlockRank = 2;
constexpr int64_t kBlockResRank = 3;
constexpr int64_t kNormWeightRank = 1;
constexpr int64_t kProjWeightRank2D = 2;
constexpr int64_t kProjWeightLeadingOnes = 1;
constexpr int64_t kMinBlockNum = 1;
constexpr int64_t kMaxBlockNum = 100;
constexpr int64_t kHiddenSizeAxis = 1;
constexpr int64_t kBlockResHiddenAxis = 2;

// The ACLNN contract uses ND descriptors for every rank, including [T,H] and [T,N,H].
std::shared_ptr<ascend::aclTensor> ResidualTensor(const ms::Tensor &tensor) {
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

class BlockAttentionResidualsRunner final : public ms::pynative::PyboostRunner {
 public:
  BlockAttentionResidualsRunner(int64_t valid_block_num, double norm_eps)
      : PyboostRunner("BlockAttentionResiduals"), valid_block_num_(valid_block_num), norm_eps_(norm_eps) {}

  size_t CalcWorkspace() override {
    // Idempotent: a reused runner must not append descriptors from a previous call.
    descriptors_.clear();
    descriptors_.push_back(ResidualTensor(inputs()[0]));
    descriptors_.push_back(ResidualTensor(inputs()[1]));
    descriptors_.push_back(ResidualTensor(inputs()[2]));
    descriptors_.push_back(ResidualTensor(inputs()[3]));
    descriptors_.push_back(ResidualTensor(outputs()[0]));
    const bool training = outputs().size() == 3;
    if (training) {
      descriptors_.push_back(ResidualTensor(outputs()[1]));
      descriptors_.push_back(ResidualTensor(outputs()[2]));
    }
    // Exact installed ABI: int64_t validBlockNum, double normEps, bool needBackward,
    // then three output tensors and the workspace/executor out-parameters.
    using WorkspaceFunc = int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, int64_t, double, bool, ascend::aclTensor *,
                                  ascend::aclTensor *, ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnBlockAttentionResidualsGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION)
        << "aclnnBlockAttentionResidualsGetWorkspaceSize is unavailable. Install a compatible CANN "
           "component exporting BlockAttentionResiduals (libopapi_transformer.so) or configure a custom "
           "OPP on ASCEND_CUSTOM_OPP_PATH before starting Python; the cann_ops_transformer Python wheel "
           "alone does not supply this kernel.";
    }
    auto status =
      query(descriptors_[0].get(), descriptors_[1].get(), descriptors_[2].get(), descriptors_[3].get(),
            valid_block_num_, norm_eps_, training, descriptors_[4].get(), training ? descriptors_[5].get() : nullptr,
            training ? descriptors_[6].get() : nullptr, &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnBlockAttentionResidualsGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnBlockAttentionResiduals";
    // This provider keeps the executor returned by GetWorkspaceSize alive
    // internally: calling aclDestroyAclOpExecutor on it aborts the process with
    // "free(): double free detected in tcache 2" at the next stream synchronize.
    // The two earlier bridges on this branch also pass nullptr here, so the
    // shared pattern is to let the provider own the executor.
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  int64_t valid_block_num_;
  double norm_eps_;
  std::vector<std::shared_ptr<ascend::aclTensor>> descriptors_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

void CheckResidualRanks(const ShapeVector &partial_shape, const ShapeVector &block_shape, const ShapeVector &proj_shape,
                        const ShapeVector &norm_shape) {
  if (static_cast<int64_t>(partial_shape.size()) != kPartialBlockRank ||
      static_cast<int64_t>(block_shape.size()) != kBlockResRank ||
      static_cast<int64_t>(norm_shape.size()) != kNormWeightRank ||
      !(static_cast<int64_t>(proj_shape.size()) == 1 ||
        (static_cast<int64_t>(proj_shape.size()) == kProjWeightRank2D && proj_shape[0] == kProjWeightLeadingOnes))) {
    MS_LOG(EXCEPTION) << "block_attention_residuals: expected partial_block [T,H], block_res [T,N,H], proj_weight [H] "
                         "or [1,H] and norm_weight [H].";
  }
}

void CheckResidualDtypes(const ms::Tensor &partial_block, const ms::Tensor &block_res, const ms::Tensor &proj_weight,
                         const ms::Tensor &norm_weight) {
  if (partial_block.data_type() != block_res.data_type() || partial_block.data_type() != proj_weight.data_type() ||
      partial_block.data_type() != norm_weight.data_type()) {
    MS_LOG(EXCEPTION) << "block_attention_residuals: block_res, proj_weight and norm_weight dtype must match "
                         "partial_block; no implicit cast is performed.";
  }
  // Only the three dtypes the installed A2 OPP declares are accepted; anything else
  // is a contract error here rather than an opaque native rejection.
  const auto dtype = partial_block.data_type();
  if (dtype != ms::TypeId::kNumberTypeFloat16 && dtype != ms::TypeId::kNumberTypeBFloat16 &&
      dtype != ms::TypeId::kNumberTypeFloat32) {
    MS_LOG(EXCEPTION) << "block_attention_residuals: dtype must be float16, bfloat16 or float32, got "
                      << static_cast<int>(dtype);
  }
}

template <bool Training>
auto BlockAttentionResiduals(const ms::Tensor &partial_block, const ms::Tensor &block_res,
                             const ms::Tensor &proj_weight, const ms::Tensor &norm_weight,
                             int64_t valid_block_num, double norm_eps) {
  const auto partial_shape = partial_block.shape();
  const auto block_shape = block_res.shape();
  const auto proj_shape = proj_weight.shape();
  const auto norm_shape = norm_weight.shape();
  CheckResidualRanks(partial_shape, block_shape, proj_shape, norm_shape);
  const auto tokens = partial_shape[0];
  const auto hidden_size = partial_shape[kHiddenSizeAxis];
  const auto block_num = block_shape[1];
  if (tokens < 0 || hidden_size < 1 || block_num < kMinBlockNum || block_num > kMaxBlockNum) {
    MS_LOG(EXCEPTION) << "block_attention_residuals: shape range requires T>=0, H>=1 and 1<=N<=" << kMaxBlockNum
                      << ", got T=" << tokens << ", H=" << hidden_size << ", N=" << block_num;
  }
  if (block_shape[0] != tokens || block_shape[kBlockResHiddenAxis] != hidden_size ||
      proj_shape[proj_shape.size() - 1] != hidden_size || norm_shape[0] != hidden_size) {
    MS_LOG(EXCEPTION) << "block_attention_residuals: block_res must be [T,N,H], proj_weight last dim and "
                         "norm_weight must equal H="
                      << hidden_size << ".";
  }
  if (valid_block_num != -1 && valid_block_num != block_num) {
    MS_LOG(EXCEPTION) << "block_attention_residuals: valid_block_num must be -1 or N=" << block_num << ", got "
                      << valid_block_num;
  }
  CheckResidualDtypes(partial_block, block_res, proj_weight, norm_weight);
  if (!std::isfinite(norm_eps) || norm_eps <= 0.0) {
    MS_LOG(EXCEPTION) << "block_attention_residuals: norm_eps must be finite and greater than zero, got " << norm_eps;
  }
  // hidden_states keeps the input dtype; the instance is always the [T,H] fused result.
  auto output = ms::Tensor(partial_block.data_type(), ShapeVector{tokens, hidden_size});
  auto runner = std::make_shared<BlockAttentionResidualsRunner>(valid_block_num, norm_eps);
  if constexpr (Training) {
    const ShapeVector aux_shape{tokens, block_num + 1};
    auto inv_norm = ms::Tensor(ms::TypeId::kNumberTypeFloat32, aux_shape);
    auto probs = ms::Tensor(ms::TypeId::kNumberTypeFloat32, aux_shape);
    runner->Run({partial_block, block_res, proj_weight, norm_weight}, {output, inv_norm, probs});
    return std::vector<ms::Tensor>{output, inv_norm, probs};
  } else {
    runner->Run({partial_block, block_res, proj_weight, norm_weight}, {output});
    return output;
  }
}

template <bool Training>
auto PyboostBlockAttentionResiduals(const ms::Tensor &partial_block, const ms::Tensor &block_res,
                                    const ms::Tensor &proj_weight, const ms::Tensor &norm_weight,
                                    int64_t valid_block_num, double norm_eps) {
  if (!partial_block.is_defined() || !block_res.is_defined() || !proj_weight.is_defined() ||
      !norm_weight.is_defined()) {
    MS_LOG(EXCEPTION) << "block_attention_residuals: all four input Tensors must be defined.";
  }
  return ms::pynative::PyboostRunner::Call<Training ? 3 : 1>(
    BlockAttentionResiduals<Training>, partial_block, block_res, proj_weight, norm_weight, valid_block_num, norm_eps);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterBlockAttentionResiduals(pybind11::module_ &module) {
  module.def("_block_attention_residuals_train", &PyboostBlockAttentionResiduals<true>);
  module.def("block_attention_residuals", &PyboostBlockAttentionResiduals<false>, pybind11::arg("partial_block"),
             pybind11::arg("block_res"), pybind11::arg("proj_weight"), pybind11::arg("norm_weight"),
             pybind11::arg("valid_block_num"), pybind11::arg("norm_eps"));
}
}  // namespace mindspore::msa::cann_ops_transformer
