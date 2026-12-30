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
#include <utility>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "fla_npu/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;
using HostInts = std::optional<std::vector<int64_t>>;

// The OPP declares ND descriptors for every tensor and takes the tensor's own
// rank-4/5 logical shape as its storage shape; the generic rank-based
// converter would pick NCHW/NCDHW for those ranks instead.
std::shared_ptr<ascend::aclTensor> StateTensor(const ms::Tensor &tensor) {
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
  return {descriptor, [](ascend::aclTensor *value) {
            if (value != nullptr) {
              ascend::Release(value);
            }
          }};
}

using Desc = const ascend::aclTensor *;
using Seq = const ascend::aclIntArray *;
using Executor = ascend::aclOpExecutor;
using FwdQuery = int (*)(Desc, Desc, Desc, Desc, Desc, Desc, Desc, Seq, int64_t, Desc, uint64_t *, Executor **);
using BwdQuery = int (*)(Desc, Desc, Desc, Desc, Desc, Desc, Desc, Seq, double, int64_t, Desc, uint64_t *, Executor **);
using MergeQuery = int (*)(Desc, Desc, int64_t, int64_t, bool, bool, uint64_t *, Executor **);

class StateRunner final : public ms::pynative::PyboostRunner {
 public:
  StateRunner(bool backward, bool key_gate, HostInts offsets, double scale)
      : PyboostRunner("KdaStateSummary"),
        api_(backward ? "aclnnPreProcessBwdKernelMerged" : "aclnnPreProcessFwdKernelMerged"),
        backward_(backward), key_gate_(key_gate), offsets_(std::move(offsets)), scale_(scale) {}

  StateRunner(int64_t count, int64_t rank, bool forward, bool value_first)
      : PyboostRunner("KdaStateMerge"), api_("aclnnMergeFwdBwdKernel"), merge_(true),
        count_(count), rank_(rank), forward_(forward), value_first_(value_first) {}

  size_t CalcWorkspace() override {
    // Keep descriptors alive until the asynchronous launch has consumed the executor.
    std::transform(inputs().begin(), inputs().end(), std::back_inserter(tensors_), StateTensor);
    output_ = StateTensor(outputs()[0]);
    const auto name = api_ + "GetWorkspaceSize";
    auto query = ascend::GetOpApiFunc(name.c_str());
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << name << " is not available. Check the fla_npu OPP installation.";
    }
    int status;
    if (merge_) {
      status = reinterpret_cast<MergeQuery>(query)(output_.get(), Input(0), count_, rank_, forward_, value_first_,
                                                    &bytes_, &executor_);
    } else {
      offsets_desc_ = {ascend::ConvertType(offsets_), [](ascend::aclIntArray *ptr) {
                         if (ptr != nullptr) {
                           ascend::Release(ptr);
                         }
                       }};
      auto gate = tensors_.back().get();
      Desc g = key_gate_ ? nullptr : gate;
      Desc gk = key_gate_ ? gate : nullptr;
      if (backward_) {
        status = reinterpret_cast<BwdQuery>(query)(Input(0), Input(1), Input(2), Input(3), Input(4), g, gk,
                                                  offsets_desc_.get(), scale_, 64, output_.get(), &bytes_, &executor_);
      } else {
        status = reinterpret_cast<FwdQuery>(query)(Input(0), Input(1), Input(2), g, gk, nullptr, nullptr,
                                                    offsets_desc_.get(), 64, output_.get(), &bytes_, &executor_);
      }
    }
    if (status != 0) {
      MS_LOG(EXCEPTION) << name << " failed: " << status;
    }
    return bytes_;
  }

  void LaunchKernel() override {
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api_, workspace_ptr(), bytes_, executor_, stream(), release);
  }

 private:
  Desc Input(size_t index) const { return tensors_.at(index).get(); }

  std::string api_;
  bool backward_{false};
  bool key_gate_{false};
  HostInts offsets_;
  double scale_{1.0};
  bool merge_{false};
  int64_t count_{0};
  int64_t rank_{0};
  bool forward_{true};
  bool value_first_{false};
  std::vector<std::shared_ptr<ascend::aclTensor>> tensors_;
  std::shared_ptr<ascend::aclTensor> output_;
  std::shared_ptr<ascend::aclIntArray> offsets_desc_;
  uint64_t bytes_{0};
  Executor *executor_{nullptr};
};

std::vector<ms::Tensor> StateSummary(const std::vector<ms::Tensor> &args, const std::vector<int64_t> &offsets,
                                     bool backward, bool key_gate, double scale) {
  if (args.size() != (backward ? 6 : 4) || offsets.size() < 2 || (backward && offsets.size() != 2)) {
    MS_LOG(EXCEPTION) << "Invalid KDA state summary arguments.";
  }
  const auto dtype = args.front().data_type();
  if (dtype != ms::TypeId::kNumberTypeBFloat16 && !(backward && dtype == ms::TypeId::kNumberTypeFloat16)) {
    MS_LOG(EXCEPTION) << "KDA requires BF16 inputs. The backward operation also accepts FP16.";
  }
  for (size_t i = 1; i + 1 < args.size(); ++i) {
    if (args[i].data_type() != dtype) {
      MS_LOG(EXCEPTION) << "All non-gate KDA inputs must have the same dtype.";
    }
  }
  const auto &shape = args[backward ? 3 : 2].shape();
  if (shape.size() != 4 || shape[0] != 1 || shape[3] != 128) {
    MS_LOG(EXCEPTION) << "Expected packed BNSD values with B=1 and D=128.";
  }
  ShapeVector result{shape[1], 128, 256};
  if (!backward) {
    result.insert(result.begin(), static_cast<int64_t>(offsets.size() - 1));
  }
  auto output = ms::Tensor(ms::TypeId::kNumberTypeFloat32, result);
  auto runner = std::make_shared<StateRunner>(backward, key_gate, HostInts(offsets), scale);
  runner->Run(args, {output});
  return {output};
}

std::vector<ms::Tensor> StateMerge(const ms::Tensor &maps, int64_t count, int64_t rank, bool forward,
                                   bool value_first) {
  const auto &shape = maps.shape();
  if (maps.data_type() != ms::TypeId::kNumberTypeFloat32 && maps.data_type() != ms::TypeId::kNumberTypeBFloat16) {
    MS_LOG(EXCEPTION) << "Expected FP32 or BF16 state maps.";
  }
  if (shape.size() != 4 || shape[2] != 128 || shape[3] != 256 || count < 1 || rank < 0 || rank >= shape[0] ||
      count > shape[0] || (shape[0] != 1 && (forward ? count > rank : count >= shape[0] - rank))) {
    MS_LOG(EXCEPTION) << "Invalid KDA state merge shape or rank interval.";
  }
  auto output = ms::Tensor(maps.data_type(), ShapeVector{shape[1], 128, 128});
  auto runner = std::make_shared<StateRunner>(count, rank, forward, value_first);
  runner->Run({maps}, {output});
  return {output};
}

pybind11::object RunSummary(const std::vector<ms::Tensor> &args, const std::vector<int64_t> &offsets,
                            bool backward, bool key_gate, double scale) {
  return ms::pynative::PyboostRunner::Call<1>(StateSummary, args, offsets, backward, key_gate, scale);
}

pybind11::object RunMerge(const ms::Tensor &maps, int64_t count, int64_t rank, bool forward, bool value_first) {
  return ms::pynative::PyboostRunner::Call<1>(StateMerge, maps, count, rank, forward, value_first);
}
}  // namespace

namespace mindspore::msa::fla_npu {
void RegisterKdaState(pybind11::module_ &module) {
  module.def("kda_state_summary", &RunSummary);
  module.def("kda_state_merge", &RunMerge);
}
}  // namespace mindspore::msa::fla_npu
