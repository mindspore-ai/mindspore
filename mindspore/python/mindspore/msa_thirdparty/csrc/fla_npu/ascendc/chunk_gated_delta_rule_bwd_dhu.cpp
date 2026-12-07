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
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "fla_npu/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;
using HostInts = std::optional<std::vector<int64_t>>;

// The wheel's `chunk_gated_delta_rule_bwd_dhu` reference describes every tensor
// with the logical storage shape and lets the tensor's rank pick the ACL
// format (`logical_tensor` in the upstream Stable-ABI adapter): 4-D NCHW,
// 5-D NCDHW, otherwise ND.  The reference keeps that logical storage shape for
// a contiguous tensor and falls back to a flat extent only for a view; when it
// does, the extent is the *whole* backing storage (`meta.storage_numel`), not
// the view's numel: a strided view over a padded buffer needs the larger
// extent or the tiling rejects the descriptor with 161002 "ViewShape overlap".
std::shared_ptr<ascend::aclTensor> BwdDhuTensor(const ms::Tensor &tensor) {
  static const auto create = reinterpret_cast<ascend::_aclCreateTensor>(ascend::GetOpApiFunc("aclCreateTensor"));
  MS_EXCEPTION_IF_NULL(create);
  const auto &shape = tensor.shape();
  const auto strides = tensor.stride();
  const auto &storage = tensor.tensor()->storage_info();
  aclFormat format = ACL_FORMAT_ND;
  if (shape.size() == 4) {
    format = ACL_FORMAT_NCHW;
  } else if (shape.size() == 5) {
    format = ACL_FORMAT_NCDHW;
  }
  std::vector<int64_t> flat;
  const std::vector<int64_t> *storage_shape = &shape;
  uint64_t storage_rank = shape.size();
  if (storage != nullptr && !storage->is_contiguous) {
    const auto &extent = storage->ori_shape.empty() ? shape : storage->ori_shape;
    flat.assign(1, std::accumulate(extent.begin(), extent.end(), static_cast<int64_t>(1), std::multiplies<int64_t>()));
    storage_shape = &flat;
    storage_rank = 1;
  }
  auto *descriptor = create(shape.data(), shape.size(), ascend::AclConverter::ConvertType(tensor.data_type()),
                            strides.data(), tensor.storage_offset(), format, storage_shape->data(), storage_rank,
                            tensor.tensor()->device_address()->GetMutablePtr());
  MS_EXCEPTION_IF_NULL(descriptor);
  return {descriptor, [](ascend::aclTensor *value) { ascend::Release(value); }};
}

struct BwdDhuArgs {
  ms::Tensor q;
  ms::Tensor k;
  ms::Tensor w;
  ms::Tensor d_o;
  ms::Tensor dv;
  ms::Tensor g;
  ms::Tensor g_k;
  ms::Tensor h0;
  ms::Tensor dht;
  HostInts cu_seqlens;
  HostInts chunk_indices;
  double scale{1.0};
  int64_t chunk_size{64};
  bool use_exp2{false};
  bool state_v_first{false};
};

class BwdDhuRunner final : public ms::pynative::PyboostRunner {
 public:
  explicit BwdDhuRunner(const BwdDhuArgs &args) : PyboostRunner("ChunkGatedDeltaRuleBwdDhu"), args_(args) {}

  size_t CalcWorkspace() override {
    descriptors_.push_back(BwdDhuTensor(args_.q));
    descriptors_.push_back(BwdDhuTensor(args_.k));
    descriptors_.push_back(BwdDhuTensor(args_.w));
    descriptors_.push_back(BwdDhuTensor(args_.d_o));
    descriptors_.push_back(BwdDhuTensor(args_.dv));
    // Optional inputs stay null aclTensor descriptors when absent, which is
    // what the reference's optional_tensor does.
    const bool has_g = args_.g.is_defined();
    const bool has_gk = args_.g_k.is_defined();
    const bool has_h0 = args_.h0.is_defined();
    const bool has_dht = args_.dht.is_defined();
    descriptors_.push_back(has_g ? BwdDhuTensor(args_.g) : nullptr);
    descriptors_.push_back(has_gk ? BwdDhuTensor(args_.g_k) : nullptr);
    descriptors_.push_back(has_h0 ? BwdDhuTensor(args_.h0) : nullptr);
    descriptors_.push_back(has_dht ? BwdDhuTensor(args_.dht) : nullptr);
    cu_descriptor_ = {ascend::ConvertType(args_.cu_seqlens),
                      [](ascend::aclIntArray *value) { ascend::Release(value); }};
    indices_descriptor_ = {ascend::ConvertType(args_.chunk_indices),
                           [](ascend::aclIntArray *value) { ascend::Release(value); }};
    const size_t count = outputs().size();
    descriptors_.push_back(BwdDhuTensor(outputs()[0]));
    descriptors_.push_back(has_h0 ? BwdDhuTensor(outputs()[1]) : nullptr);
    descriptors_.push_back(BwdDhuTensor(outputs()[count - 1]));
    using WorkspaceFunc = int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclIntArray *, const ascend::aclIntArray *, double, int64_t, bool, bool,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnChunkGatedDeltaRuleBwdDhuGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnChunkGatedDeltaRuleBwdDhuGetWorkspaceSize is unavailable. Install a compatible "
                           "fla_npu OPP wheel and configure ASCEND_CUSTOM_OPP_PATH before starting Python.";
    }
    // Argument order follows the installed aclnn declaration: q, k, w, dO, dv,
    // gOptional, gkOptional, h0Optional, dhtOptional, cuSeqlens, chunkIndices,
    // scale, chunkSize, useExp2, stateVFirst, dhOut, dh0Out, dv2Out.
    auto status = query(descriptors_[0].get(), descriptors_[1].get(), descriptors_[2].get(), descriptors_[3].get(),
                        descriptors_[4].get(), descriptors_[5].get(), descriptors_[6].get(), descriptors_[7].get(),
                        descriptors_[8].get(), cu_descriptor_.get(), indices_descriptor_.get(), args_.scale,
                        args_.chunk_size, args_.use_exp2, args_.state_v_first, descriptors_[9].get(),
                        descriptors_[10].get(), descriptors_[11].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnChunkGatedDeltaRuleBwdDhuGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnChunkGatedDeltaRuleBwdDhu";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  BwdDhuArgs args_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op,
  // and the descriptors must outlive the launch, not only the workspace query.
  std::vector<std::shared_ptr<ascend::aclTensor>> descriptors_;
  std::shared_ptr<ascend::aclIntArray> cu_descriptor_;
  std::shared_ptr<ascend::aclIntArray> indices_descriptor_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

std::vector<int64_t> DhShape(const BwdDhuArgs &args) {
  const auto &q = args.q.shape();
  const auto &dv = args.dv.shape();
  int64_t chunks = 0;
  if (args.chunk_indices.has_value()) {
    chunks = static_cast<int64_t>(args.chunk_indices->size()) / 2;
  } else {
    chunks = (q[2] + args.chunk_size - 1) / args.chunk_size;
  }
  return {q[0], chunks, dv[1], q[3], dv[3]};
}

std::vector<int64_t> Dh0Shape(const BwdDhuArgs &args) {
  const auto &q = args.q.shape();
  const auto &dv = args.dv.shape();
  const int64_t sequences = args.cu_seqlens.has_value() ? static_cast<int64_t>(args.cu_seqlens->size()) - 1 : q[0];
  // `transpose_state_layout` is the operator's `stateVFirst`: it swaps the two
  // state axes, so the tail is (V, K) instead of (K, V).
  if (args.state_v_first) {
    return {sequences, dv[1], dv[3], q[3]};
  }
  return {sequences, dv[1], q[3], dv[3]};
}

void RunBwdDhu(const BwdDhuArgs &args, const std::vector<ms::Tensor> &inputs, const std::vector<ms::Tensor> &outputs) {
  auto runner = std::make_shared<BwdDhuRunner>(args);
  runner->Run(inputs, outputs);
}

void CheckDefinedInputs(const BwdDhuArgs &args) {
  if (!args.q.is_defined() || !args.k.is_defined() || !args.w.is_defined() || !args.d_o.is_defined() ||
      !args.dv.is_defined()) {
    MS_LOG(EXCEPTION) << "chunk_gated_delta_rule_bwd_dhu: q, k, w, d_o and dv must be defined Tensors.";
  }
  if (args.g.is_defined() == args.g_k.is_defined()) {
    MS_LOG(EXCEPTION) << "chunk_gated_delta_rule_bwd_dhu: exactly one of g and gK must be provided.";
  }
  if (args.g_k.is_defined() && !args.use_exp2) {
    MS_LOG(EXCEPTION) << "chunk_gated_delta_rule_bwd_dhu: use_exp2 must be true when gK is provided.";
  }
}

void CheckArguments(const BwdDhuArgs &args) {
  CheckDefinedInputs(args);
  const auto &q = args.q.shape();
  if (q.size() != 4 || args.k.shape().size() != 4 || args.w.shape().size() != 4 || args.d_o.shape().size() != 4 ||
      args.dv.shape().size() != 4) {
    MS_LOG(EXCEPTION) << "chunk_gated_delta_rule_bwd_dhu: q/k/w/d_o/dv must be 4-D.";
  }
  if (args.h0.is_defined() && args.h0.shape().size() != 4) {
    MS_LOG(EXCEPTION) << "chunk_gated_delta_rule_bwd_dhu: h0 must be 4-D.";
  }
  if (args.dht.is_defined() && args.dht.shape().size() != 4) {
    MS_LOG(EXCEPTION) << "chunk_gated_delta_rule_bwd_dhu: dht must be 4-D.";
  }
  if (args.chunk_size != 64 && args.chunk_size != 128) {
    MS_LOG(EXCEPTION) << "chunk_gated_delta_rule_bwd_dhu: chunk_size must be 64 or 128, got " << args.chunk_size;
  }
  const auto gated = args.g.is_defined() ? args.g.shape().size() == 3 : args.g_k.shape().size() == 4;
  if (!gated) {
    MS_LOG(EXCEPTION) << "chunk_gated_delta_rule_bwd_dhu: g must be 3-D and gK must be 4-D.";
  }
}

ms::Tensor MakeTensor(const ms::Tensor &like, const std::vector<int64_t> &shape) {
  return ms::Tensor(like.data_type(), shape);
}

// A None from Python binds to std::optional, never to const ms::Tensor&. Fold an
// absent optional back to an undefined Tensor so the descriptor and validation
// code below keeps one representation, the way lcal_coc.cpp does for biasOpt.
ms::Tensor OrUndefined(const std::optional<ms::Tensor> &value) {
  return value.has_value() ? value.value() : ms::Tensor();
}

// The optional tensors are copied into the struct by value, so binding them to
// `const ms::Tensor&` parameters that own a temporary (from OrUndefined or the
// default construction) would dangle; take them by value to make the copy
// explicit and keep the aggregate initialisation free of temporary references.
BwdDhuArgs MakeArgs(const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &w, const ms::Tensor &d_o,
                    const ms::Tensor &dv, ms::Tensor g, ms::Tensor g_k, ms::Tensor h0, ms::Tensor dht,
                    const HostInts &cu_seqlens, const HostInts &chunk_indices, double scale, int64_t chunk_size,
                    bool use_exp2, bool state_v_first) {
  return BwdDhuArgs{q,     k,          w,        d_o,          dv, g, g_k, h0, dht, cu_seqlens, chunk_indices,
                    scale, chunk_size, use_exp2, state_v_first};
}

std::vector<ms::Tensor> DeviceInputs(const BwdDhuArgs &args) {
  // Named locals keep the candidates alive while the optional tensors are
  // filtered into the input list.
  const std::vector<ms::Tensor> optional{args.g, args.g_k, args.h0, args.dht};
  std::vector<ms::Tensor> inputs{args.q, args.k, args.w, args.d_o, args.dv};
  std::copy_if(optional.cbegin(), optional.cend(), std::back_inserter(inputs),
               [](const ms::Tensor &value) { return value.is_defined(); });
  return inputs;
}

// The installed ms::inner::SetPromise overload takes the callee's result as
// std::vector<ms::Tensor> (pyboost_extension.h, the OUT_NUM > 0 Call path), so
// these launch functions return a vector rather than a std::tuple.
std::vector<ms::Tensor> ChunkGatedDeltaRuleBwdDhu(const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &w,
                                                  const ms::Tensor &d_o, const ms::Tensor &dv,
                                                  const std::optional<ms::Tensor> &g,
                                                  const std::optional<ms::Tensor> &g_k,
                                                  const std::optional<ms::Tensor> &dht, const HostInts &cu_seqlens,
                                                  const HostInts &chunk_indices, double scale, int64_t chunk_size,
                                                  bool use_exp2, bool state_v_first) {
  const BwdDhuArgs args = MakeArgs(q, k, w, d_o, dv, OrUndefined(g), OrUndefined(g_k), ms::Tensor(), OrUndefined(dht),
                                   cu_seqlens, chunk_indices, scale, chunk_size, use_exp2, state_v_first);
  CheckArguments(args);
  auto dh = MakeTensor(q, DhShape(args));
  auto dv2 = MakeTensor(dv, dv.shape());
  const std::vector<ms::Tensor> outputs{dh, dv2};
  RunBwdDhu(args, DeviceInputs(args), outputs);
  return std::vector<ms::Tensor>{dh, dv2};
}

std::vector<ms::Tensor> ChunkGatedDeltaRuleBwdDhuWithH0(
  const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &w, const ms::Tensor &d_o, const ms::Tensor &dv,
  const std::optional<ms::Tensor> &g, const std::optional<ms::Tensor> &g_k, const ms::Tensor &h0,
  const std::optional<ms::Tensor> &dht, const HostInts &cu_seqlens, const HostInts &chunk_indices, double scale,
  int64_t chunk_size, bool use_exp2, bool state_v_first) {
  const BwdDhuArgs args = MakeArgs(q, k, w, d_o, dv, OrUndefined(g), OrUndefined(g_k), h0, OrUndefined(dht), cu_seqlens,
                                   chunk_indices, scale, chunk_size, use_exp2, state_v_first);
  CheckArguments(args);
  auto dh = MakeTensor(q, DhShape(args));
  auto dh0 = MakeTensor(q, Dh0Shape(args));
  auto dv2 = MakeTensor(dv, dv.shape());
  const std::vector<ms::Tensor> outputs{dh, dh0, dv2};
  RunBwdDhu(args, DeviceInputs(args), outputs);
  return std::vector<ms::Tensor>{dh, dh0, dv2};
}

auto PyboostChunkGatedDeltaRuleBwdDhu(const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &w,
                                      const ms::Tensor &d_o, const ms::Tensor &dv, const std::optional<ms::Tensor> &g,
                                      const std::optional<ms::Tensor> &g_k, const std::optional<ms::Tensor> &dht,
                                      const HostInts &cu_seqlens, const HostInts &chunk_indices, double scale,
                                      int64_t chunk_size, bool use_exp2, bool state_v_first) {
  return ms::pynative::PyboostRunner::Call<2>(ChunkGatedDeltaRuleBwdDhu, q, k, w, d_o, dv, g, g_k, dht, cu_seqlens,
                                              chunk_indices, scale, chunk_size, use_exp2, state_v_first);
}

auto PyboostChunkGatedDeltaRuleBwdDhuWithH0(const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &w,
                                            const ms::Tensor &d_o, const ms::Tensor &dv,
                                            const std::optional<ms::Tensor> &g, const std::optional<ms::Tensor> &g_k,
                                            const ms::Tensor &h0, const std::optional<ms::Tensor> &dht,
                                            const HostInts &cu_seqlens, const HostInts &chunk_indices, double scale,
                                            int64_t chunk_size, bool use_exp2, bool state_v_first) {
  return ms::pynative::PyboostRunner::Call<3>(ChunkGatedDeltaRuleBwdDhuWithH0, q, k, w, d_o, dv, g, g_k, h0, dht,
                                              cu_seqlens, chunk_indices, scale, chunk_size, use_exp2, state_v_first);
}
}  // namespace

namespace mindspore::msa::fla_npu {
void RegisterChunkGatedDeltaRuleBwdDhu(pybind11::module_ &module) {
  module.def("chunk_gated_delta_rule_bwd_dhu", &PyboostChunkGatedDeltaRuleBwdDhu, pybind11::arg("q"),
             pybind11::arg("k"), pybind11::arg("w"), pybind11::arg("d_o"), pybind11::arg("dv"), pybind11::arg("g"),
             pybind11::arg("g_k"), pybind11::arg("dht"), pybind11::arg("cu_seqlens"), pybind11::arg("chunk_indices"),
             pybind11::arg("scale"), pybind11::arg("chunk_size"), pybind11::arg("use_exp2"),
             pybind11::arg("state_v_first"));
  module.def("chunk_gated_delta_rule_bwd_dhu_with_h0", &PyboostChunkGatedDeltaRuleBwdDhuWithH0, pybind11::arg("q"),
             pybind11::arg("k"), pybind11::arg("w"), pybind11::arg("d_o"), pybind11::arg("dv"), pybind11::arg("g"),
             pybind11::arg("g_k"), pybind11::arg("h0"), pybind11::arg("dht"), pybind11::arg("cu_seqlens"),
             pybind11::arg("chunk_indices"), pybind11::arg("scale"), pybind11::arg("chunk_size"),
             pybind11::arg("use_exp2"), pybind11::arg("state_v_first"));
}
}  // namespace mindspore::msa::fla_npu
