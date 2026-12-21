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
#include <string>
#include <vector>
#include "mindspore/include/custom_op_api.h"

namespace {
namespace cmhc_acl = mindspore::device::ascend;
using Tensor = ms::Tensor;
using Tensors = std::vector<Tensor>;
using Input = const cmhc_acl::aclTensor *;
using Output = cmhc_acl::aclTensor *;
using Executor = cmhc_acl::aclOpExecutor **;
using ForwardQuery = int (*)(Input, Input, Input, Input, Input, Input, double, double, Output, Output, Output, Output,
                            Output, Output, Output, uint64_t *, Executor);
using BackwardQuery = int (*)(Input, Input, Input, Input, Input, Input, Input, Input, Input, Input, Input, Input, Input,
                             float, Input, Input, Input, Input, Input, uint64_t *, Executor);

// The fused kernels expect ND even for rank-three and rank-four tensors.
std::shared_ptr<cmhc_acl::aclTensor> MakeDescriptor(const Tensor &tensor) {
  static const auto create = reinterpret_cast<cmhc_acl::_aclCreateTensor>(cmhc_acl::GetOpApiFunc("aclCreateTensor"));
  MS_EXCEPTION_IF_NULL(create);
  const auto &shape = tensor.shape();
  const auto stride = tensor.stride();
  const auto &storage = tensor.tensor()->storage_info();
  const auto &original = storage ? storage->ori_shape : shape;
  auto *desc = create(shape.data(), shape.size(), cmhc_acl::AclConverter::ConvertType(tensor.data_type()),
                      stride.data(), tensor.storage_offset(), ACL_FORMAT_ND, original.data(), original.size(),
                      tensor.tensor()->device_address()->GetMutablePtr());
  MS_EXCEPTION_IF_NULL(desc);
  return {desc, [](Output value) { cmhc_acl::Release(value); }};
}

class CmhcPreRunner final : public ms::pynative::PyboostRunner {
 public:
  CmhcPreRunner(bool backward, double norm_eps, double hc_eps)
      : PyboostRunner(backward ? "MhcPreCmhcBackward" : "MhcPreCmhc"),
        api_(backward ? "aclnnMhcPreCmhcBackward" : "aclnnMhcPreCmhc"),
        backward_(backward),
        norm_eps_(norm_eps),
        hc_eps_(hc_eps) {}

  size_t CalcWorkspace() override {
    const auto query = api_ + "GetWorkspaceSize";
    auto address = cmhc_acl::GetOpApiFunc(query.c_str());
    if (address == nullptr || cmhc_acl::GetOpApiFunc(api_.c_str()) == nullptr) {
      MS_LOG(EXCEPTION) << "Cannot resolve " << api_ << ". Install the CANN cMHC operators and load their environment.";
    }
    const auto &args = inputs();
    const auto &results = outputs();
    inputs_nd_.reserve(args.size());
    outputs_nd_.reserve(results.size());
    std::transform(args.begin(), args.end(), std::back_inserter(inputs_nd_), MakeDescriptor);
    std::transform(results.begin(), results.end(), std::back_inserter(outputs_nd_), MakeDescriptor);
    const auto in = [this](size_t i) { return inputs_nd_.at(i).get(); };
    const auto out = [this](size_t i) { return i < outputs_nd_.size() ? outputs_nd_[i].get() : nullptr; };
    // Unweighted RMSNorm has neither gamma nor grad_gamma. Inference omits the four saved intermediates.
    int status;
    if (backward_) {
      status = reinterpret_cast<BackwardQuery>(address)(
        in(0), in(1), in(2), in(3), in(4), in(5), in(6), in(7), in(8), in(9), nullptr, in(10), in(11),
        static_cast<float>(hc_eps_), out(0), out(1), out(2), out(3), nullptr, &workspace_size_, &executor_);
    } else {
      status = reinterpret_cast<ForwardQuery>(address)(
        in(0), in(1), in(2), in(3), nullptr, in(4), norm_eps_, hc_eps_, out(0), out(1), out(2), out(3), out(4), out(5),
        out(6), &workspace_size_, &executor_);
    }
    if (status != 0) {
      MS_LOG(EXCEPTION) << query << " failed with status " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api_, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  std::string api_;
  bool backward_;
  double norm_eps_;
  double hc_eps_;
  std::vector<std::shared_ptr<cmhc_acl::aclTensor>> inputs_nd_;
  std::vector<std::shared_ptr<cmhc_acl::aclTensor>> outputs_nd_;
  uint64_t workspace_size_{0};
  cmhc_acl::aclOpExecutor *executor_{nullptr};
};

template <bool training>
Tensors Forward(const Tensor &x, const Tensor &phi, const Tensor &alpha, const Tensor &bias, const Tensor &perm,
                double norm_eps, double hc_eps) {
  const auto &shape = x.shape();
  if ((shape.size() != 3 && shape.size() != 4) || shape[shape.size() - 2] != 4) {
    MS_LOG(EXCEPTION) << "mhc_pre_cmhc expects [T, 4, D] or [B, S, 4, D].";
  }
  const ShapeVector tokens(shape.begin(), shape.end() - 2);
  const auto allocate = [&tokens](int64_t width, mindspore::TypeId dtype) {
    auto dims = tokens;
    dims.push_back(width);
    return Tensor(dtype, dims);
  };
  constexpr auto fp32 = mindspore::kNumberTypeFloat32;
  Tensors result{allocate(shape.back(), x.data_type()), allocate(4, fp32), allocate(16, fp32)};
  if constexpr (training) {
    result.emplace_back(fp32, tokens);
    result.push_back(allocate(32, fp32));
    result.push_back(allocate(4, fp32));
    result.push_back(allocate(24, fp32));
  }
  auto runner = std::make_shared<CmhcPreRunner>(false, norm_eps, hc_eps);
  runner->Run({x, phi, alpha, bias, perm}, result);
  return result;
}

Tensors Backward(const Tensor &x, const Tensor &phi, const Tensor &alpha, const Tensor &dh, const Tensor &dp,
                 const Tensor &dr, const Tensor &inv, const Tensor &mix, const Tensor &pre, const Tensor &post,
                 const Tensor &perm, const Tensor &coeff, double hc_eps) {
  Tensors result{Tensor(x.data_type(), x.shape()), Tensor(phi.data_type(), phi.shape()),
                 Tensor(alpha.data_type(), alpha.shape()), Tensor(mindspore::kNumberTypeFloat32, ShapeVector{32})};
  auto runner = std::make_shared<CmhcPreRunner>(true, 0.0, hc_eps);
  runner->Run({x, phi, alpha, dh, dp, dr, inv, mix, pre, post, perm, coeff}, result);
  return result;
}

template <bool training>
auto RunForward(const Tensor &x, const Tensor &phi, const Tensor &alpha, const Tensor &bias, const Tensor &perm,
                double norm_eps, double hc_eps) {
  return ms::pynative::PyboostRunner::Call<training ? 7 : 3>(Forward<training>, x, phi, alpha, bias, perm, norm_eps,
                                                          hc_eps);
}

auto RunBackward(const Tensor &x, const Tensor &phi, const Tensor &alpha, const Tensor &dh, const Tensor &dp,
                 const Tensor &dr, const Tensor &inv, const Tensor &mix, const Tensor &pre, const Tensor &post,
                 const Tensor &perm, const Tensor &coeff, double hc_eps) {
  return ms::pynative::PyboostRunner::Call<4>(Backward, x, phi, alpha, dh, dp, dr, inv, mix, pre, post, perm, coeff,
                                             hc_eps);
}
}  // namespace

PYBIND11_MODULE(_cmhc_pre, module) {
  module.def("forward", &RunForward<true>);
  module.def("inference", &RunForward<false>);
  module.def("backward", &RunBackward);
}
