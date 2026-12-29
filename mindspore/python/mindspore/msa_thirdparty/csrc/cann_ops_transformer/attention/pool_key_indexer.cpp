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
#include <array>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- installed SDK
#include "cann_ops_transformer/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;
using Tensor = ascend::aclTensor;
using IntArray = ascend::aclIntArray;
using Inputs = std::vector<std::optional<ms::Tensor>>;
using HostValues = std::array<std::optional<std::vector<int64_t>>, 3>;
constexpr size_t kInputCount = 9;

struct IndexerOptions {
  std::string layout_q;
  std::string layout_k;
  int64_t topk;
  int64_t pool_size;
  int64_t mask_mode;
  int64_t quant_mode;
  bool return_value;
  int64_t key_stride;
  int64_t scale_stride;
};

std::shared_ptr<Tensor> Describe(const ms::Tensor &tensor) {
  if (!tensor.is_defined() || tensor.tensor() == nullptr) {
    return nullptr;
  }
  static const auto create = reinterpret_cast<ascend::_aclCreateTensor>(ascend::GetOpApiFunc("aclCreateTensor"));
  MS_EXCEPTION_IF_NULL(create);
  const auto &shape = tensor.shape();
  const auto strides = tensor.stride();
  const auto &storage = tensor.tensor()->storage_info();
  const auto &base = storage ? storage->ori_shape : shape;
  auto *desc = create(shape.data(), shape.size(), ascend::AclConverter::ConvertType(tensor.data_type()), strides.data(),
                      tensor.storage_offset(), ACL_FORMAT_ND, base.data(), base.size(),
                      tensor.tensor()->device_address()->GetMutablePtr());
  MS_EXCEPTION_IF_NULL(desc);
  return {desc, [](Tensor *value) { ascend::Release(value); }};
}

std::shared_ptr<IntArray> Describe(const std::optional<std::vector<int64_t>> &values) {
  if (!values) {
    return nullptr;
  }
  static const auto create = reinterpret_cast<ascend::_aclCreateIntArray>(ascend::GetOpApiFunc("aclCreateIntArray"));
  MS_EXCEPTION_IF_NULL(create);
  auto *desc = create(values->data(), values->size());
  MS_EXCEPTION_IF_NULL(desc);
  return {desc, [](IntArray *value) { ascend::Release(value); }};
}

class PoolKeyIndexerRunner final : public ms::pynative::PyboostRunner {
 public:
  PoolKeyIndexerRunner(IndexerOptions options, HostValues host)
      : PyboostRunner("PoolKeyIndexer"), options_(std::move(options)), host_(std::move(host)) {}

  size_t CalcWorkspace() override {
    for (size_t i = 0; i < inputs().size(); ++i) {
      descriptors_[i] = Describe(inputs()[i]);
    }
    indices_ = Describe(outputs()[0]);
    scores_ = Describe(outputs()[1]);
    // The three sequence inputs always share one ABI, selected by pool_tail_k.
    if (host_[0]) {
      for (size_t i = 0; i < host_.size(); ++i) {
        arrays_[i] = Describe(host_[i]);
      }
      Query("aclnnPoolKeyIndexerGetWorkspaceSize", arrays_[0].get(), arrays_[1].get(), arrays_[2].get());
    } else {
      Query("aclnnPoolKeyIndexerTensorGetWorkspaceSize", Input(3), Input(4), Input(5));
    }
    return bytes_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnPoolKeyIndexer";
    std::function<void()> release;
    static const auto destroy =
      reinterpret_cast<ascend::_aclDestroyAclOpExecutor>(ascend::GetOpApiFunc("aclDestroyAclOpExecutor"));
    if (destroy != nullptr && executor_ != nullptr) {
      release = [executor = executor_]() { (void)destroy(executor); };
    }
    RUN_OP_API_ASYNC(api, workspace_ptr(), bytes_, executor_, stream(), release);
  }

 private:
  const Tensor *Input(size_t index) const { return descriptors_[index].get(); }

  template <typename Sequence>
  void Query(const char *name, const Sequence *tail, const Sequence *seq_q, const Sequence *seq_k) {
    using Workspace =
      int (*)(const Tensor *, const Tensor *, const Tensor *, const Sequence *, const Sequence *, const Sequence *,
              const Tensor *, const Tensor *, const Tensor *, int64_t, int64_t, char *, char *, int64_t, int64_t, bool,
              int64_t, int64_t, const Tensor *, const Tensor *, uint64_t *, ascend::aclOpExecutor **);
    auto query = reinterpret_cast<Workspace>(ascend::GetOpApiFunc(name));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << name << " is unavailable. Check the installed CANN libopapi_transformer.so.";
    }
    auto &opt = options_;
    auto status =
      query(Input(0), Input(1), Input(2), tail, seq_q, seq_k, Input(6), Input(7), Input(8), opt.topk, opt.pool_size,
            opt.layout_q.data(), opt.layout_k.data(), opt.mask_mode, opt.quant_mode, opt.return_value, opt.key_stride,
            opt.scale_stride, indices_.get(), scores_.get(), &bytes_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << name << " failed: " << status;
    }
  }

  IndexerOptions options_;
  HostValues host_;
  std::array<std::shared_ptr<IntArray>, 3> arrays_;
  std::array<std::shared_ptr<Tensor>, kInputCount> descriptors_;
  std::shared_ptr<Tensor> indices_;
  std::shared_ptr<Tensor> scores_;
  uint64_t bytes_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

std::vector<ms::Tensor> PoolKeyIndexer(const Inputs &inputs, const HostValues &host, const IndexerOptions &opt) {
  if (inputs.size() != kInputCount || !inputs[0] || !inputs[1] || !inputs[2] || (!inputs[3] && !host[0])) {
    MS_LOG(EXCEPTION) << "pool_key_indexer requires query, pool_key, weights and pool_tail_k.";
  }
  const auto &shape = inputs[0]->shape();
  const bool batched = opt.layout_q == "BSND";
  if ((batched && shape.size() != 4) || (!batched && (opt.layout_q != "TND" || shape.size() != 3))) {
    MS_LOG(EXCEPTION) << "pool_key_indexer requires rank 4 for BSND or rank 3 for TND.";
  }
  if (opt.topk <= 0 || opt.topk > 8192 || opt.pool_size <= 0 || opt.pool_size > 128 || opt.topk % opt.pool_size != 0) {
    MS_LOG(EXCEPTION) << "Invalid pool_key_indexer topk or pool_size.";
  }
  ShapeVector indices_shape(shape.begin(), shape.end() - 2);
  ShapeVector scores_shape = indices_shape;
  indices_shape.push_back(opt.topk + opt.pool_size - 1);
  scores_shape.push_back(opt.topk / opt.pool_size);
  std::vector<ms::Tensor> outputs{
    ms::Tensor(ms::TypeId::kNumberTypeInt32, indices_shape),
    ms::Tensor(ms::TypeId::kNumberTypeFloat32, opt.return_value ? scores_shape : ShapeVector{0})};
  std::vector<ms::Tensor> tensors;
  tensors.reserve(inputs.size());
  (void)std::transform(inputs.begin(), inputs.end(), std::back_inserter(tensors),
                       [](const auto &tensor) { return tensor.value_or(ms::Tensor{}); });
  auto runner = std::make_shared<PoolKeyIndexerRunner>(opt, host);
  runner->Run(tensors, outputs);
  return outputs;
}

auto PyboostPoolKeyIndexer(const Inputs &inputs, const HostValues &host, const std::string &layout_q,
                           const std::string &layout_k, int64_t topk, int64_t pool_size, int64_t mask_mode,
                           int64_t quant_mode, bool return_value, int64_t key_stride, int64_t scale_stride) {
  IndexerOptions options{layout_q,   layout_k,     topk,       pool_size,   mask_mode,
                         quant_mode, return_value, key_stride, scale_stride};
  return ms::pynative::PyboostRunner::Call<2>(PoolKeyIndexer, inputs, host, options);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterPoolKeyIndexer(pybind11::module_ &module) { module.def("pool_key_indexer", &PyboostPoolKeyIndexer); }
}  // namespace mindspore::msa::cann_ops_transformer
