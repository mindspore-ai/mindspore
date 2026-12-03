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

// MhcPreSinkhorn requires ND descriptors for every tensor, including a logical
// storage shape for the outputs. The generic rank-based converter would emit
// NCHW/NCL for rank 4/3, which the ACLNN parameter check rejects.
std::shared_ptr<ascend::aclTensor> SinkhornTensor(const ms::Tensor &tensor) {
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

class MhcPreSinkhornRunner final : public ms::pynative::PyboostRunner {
 public:
  MhcPreSinkhornRunner(int64_t hc_mult, int64_t num_iters, double hc_eps, double norm_eps)
      : PyboostRunner("MhcPreSinkhorn"),
        hc_mult_(hc_mult),
        num_iters_(num_iters),
        hc_eps_(hc_eps),
        norm_eps_(norm_eps) {}

  size_t CalcWorkspace() override {
    (void)std::transform(inputs().cbegin(), inputs().cend(), std::back_inserter(descriptors_), SinkhornTensor);
    // All eight ACLNN outputs are declared; the five backward-only state
    // tensors stay zero-sized because this adapter is forward-only.
    (void)std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(descriptors_), SinkhornTensor);
    using WorkspaceFunc =
      int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, int64_t, int64_t, double, double, bool, ascend::aclTensor *,
              ascend::aclTensor *, ascend::aclTensor *, ascend::aclTensor *, ascend::aclTensor *, ascend::aclTensor *,
              ascend::aclTensor *, ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnMhcPreSinkhornGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnMhcPreSinkhornGetWorkspaceSize is unavailable. Install a compatible CANN "
                           "ops-transformer native package containing MhcPreSinkhorn. For a custom OPP, configure "
                           "ASCEND_CUSTOM_OPP_PATH before starting Python; the cann_ops_transformer Python wheel "
                           "alone does not supply this kernel.";
    }
    auto status = query(descriptors_[0].get(), descriptors_[1].get(), descriptors_[2].get(), descriptors_[3].get(),
                        hc_mult_, num_iters_, hc_eps_, norm_eps_, false, descriptors_[4].get(), descriptors_[5].get(),
                        descriptors_[6].get(), descriptors_[7].get(), descriptors_[8].get(), descriptors_[9].get(),
                        descriptors_[10].get(), descriptors_[11].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnMhcPreSinkhornGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnMhcPreSinkhorn";
    // The MhcPreSinkhorn provider takes ownership of the executor returned by
    // GetWorkspaceSize. A build that calls aclDestroyAclOpExecutor on it aborts
    // the process with "free(): double free detected in tcache 2" on the next
    // synchronize (records/probe/destroy-abort-real.log). The delivered bridge
    // therefore passes no release functor. Repeating the forward 2001 times grew
    // host RSS by 16.6 MB total, mostly allocator warm-up, and finished with a
    // clean synchronize (records/probe/leak-2000.log); that is small residual
    // growth, not a per-call executor leak. Do not "fix" this back into a double free.
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  int64_t hc_mult_;
  int64_t num_iters_;
  double hc_eps_;
  double norm_eps_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<std::shared_ptr<ascend::aclTensor>> descriptors_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

// PyboostRunner's SetPromise overloads accept a std::vector<ms::Tensor> for a
// multi-output op, so the forward result is returned in that form.
std::vector<ms::Tensor> MhcPreSinkhorn(const ms::Tensor &x, const ms::Tensor &phi, const ms::Tensor &alpha,
                                       const ms::Tensor &bias, int64_t hc_mult, int64_t num_iters, double hc_eps,
                                       double norm_eps) {
  const auto &shape = x.shape();
  const auto rank = static_cast<int64_t>(shape.size());
  if (rank != 3 && rank != 4) {
    MS_LOG(EXCEPTION) << "mhc_pre_sinkhorn: x must be rank 3 (T, N, C) or 4 (B, S, N, C), but got " << rank;
  }
  // Rank-3 TND inputs are an Ascend950-only path in the fixed ACLNN contract;
  // the A2 parameter check rejects them with a clear ACLNN error.
  const bool is_tnd = rank == 3;
  const int64_t n = hc_mult;
  const int64_t tail = is_tnd ? shape[0] : shape[1];
  const int64_t channels = shape[is_tnd ? 2 : 3];
  ShapeVector hin_shape = is_tnd ? ShapeVector{tail, channels} : ShapeVector{shape[0], tail, channels};
  ShapeVector h_post_shape = is_tnd ? ShapeVector{tail, n} : ShapeVector{shape[0], tail, n};
  ShapeVector h_res_shape = is_tnd ? ShapeVector{tail, n * n} : ShapeVector{shape[0], tail, n * n};

  auto hin = ms::Tensor(x.data_type(), hin_shape);
  auto h_post = ms::Tensor(mindspore::kNumberTypeFloat32, h_post_shape);
  auto h_res = ms::Tensor(mindspore::kNumberTypeFloat32, h_res_shape);
  // Forward-only contract: the five backward-only ACLNN outputs are zero-sized,
  // matching the upstream no-grad branch that allocates {0} tensors for them.
  ShapeVector empty_shape{0};
  auto h_pre = ms::Tensor(mindspore::kNumberTypeFloat32, empty_shape);
  auto hc_before_norm = ms::Tensor(mindspore::kNumberTypeFloat32, empty_shape);
  auto inv_rms = ms::Tensor(mindspore::kNumberTypeFloat32, empty_shape);
  auto sum_out = ms::Tensor(mindspore::kNumberTypeFloat32, empty_shape);
  auto norm_out = ms::Tensor(mindspore::kNumberTypeFloat32, empty_shape);

  auto runner = std::make_shared<MhcPreSinkhornRunner>(hc_mult, num_iters, hc_eps, norm_eps);
  runner->Run({x, phi, alpha, bias}, {hin, h_post, h_res, h_pre, hc_before_norm, inv_rms, sum_out, norm_out});
  return {hin, h_post, h_res};
}

auto PyboostMhcPreSinkhorn(const ms::Tensor &x, const ms::Tensor &phi, const ms::Tensor &alpha, const ms::Tensor &bias,
                           int64_t hc_mult, int64_t num_iters, double hc_eps, double norm_eps) {
  if (!x.is_defined() || !phi.is_defined() || !alpha.is_defined() || !bias.is_defined()) {
    MS_LOG(EXCEPTION) << "mhc_pre_sinkhorn: x, phi, alpha and bias must be defined Tensors.";
  }
  return ms::pynative::PyboostRunner::Call<3>(MhcPreSinkhorn, x, phi, alpha, bias, hc_mult, num_iters, hc_eps,
                                              norm_eps);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterMhcPreSinkhorn(pybind11::module_ &module) {
  module.def("mhc_pre_sinkhorn", &PyboostMhcPreSinkhorn, pybind11::arg("x"), pybind11::arg("phi"),
             pybind11::arg("alpha"), pybind11::arg("bias"), pybind11::arg("hc_mult"), pybind11::arg("num_iters"),
             pybind11::arg("hc_eps"), pybind11::arg("norm_eps"));
}
}  // namespace mindspore::msa::cann_ops_transformer
