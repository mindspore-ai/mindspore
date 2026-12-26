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

#include <cstdint>
#include <functional>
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
std::shared_ptr<ascend::aclTensor> ChunkFwdHTensor(const ms::Tensor &tensor) {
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

// An omitted optional tensor argument is a null descriptor for the OPP.
std::shared_ptr<ascend::aclTensor> OptionalChunkFwdHTensor(const std::optional<ms::Tensor> &tensor) {
  if (!tensor.has_value() || !tensor->is_defined()) {
    return {nullptr, [](ascend::aclTensor *) {}};
  }
  return ChunkFwdHTensor(*tensor);
}

// The OPP derives the h chunk dimension from cu_seqlens alone; chunk_indices
// only has to describe the same canonical list. Mirror that precedence so the
// allocated h shape and the OPP check cannot disagree.
int64_t CountChunks(const HostInts &cu_seqlens, const HostInts &chunk_indices, int64_t chunk_size,
                    const ShapeVector &k_shape) {
  if (cu_seqlens.has_value()) {
    int64_t chunks = 0;
    for (size_t index = 0; index + 1 < cu_seqlens->size(); ++index) {
      const int64_t length = (*cu_seqlens)[index + 1] - (*cu_seqlens)[index];
      chunks += (length + chunk_size - 1) / chunk_size;
    }
    if (chunk_indices.has_value() && static_cast<int64_t>(chunk_indices->size()) != chunks * 2) {
      MS_LOG(EXCEPTION) << "chunk_fwd_h: chunk_indices must contain exactly two entries per chunk.";
    }
    return chunks;
  }
  if (chunk_indices.has_value()) {
    if (chunk_indices->size() % 2 != 0) {
      MS_LOG(EXCEPTION) << "chunk_fwd_h: chunk_indices must contain (sequence, chunk) pairs.";
    }
    return static_cast<int64_t>(chunk_indices->size()) / 2;
  }
  const int64_t tokens = k_shape[2];
  return (tokens + chunk_size - 1) / chunk_size;
}

// h and final_state follow state_v_first as [.., V, K] or [.., K, V]; v_new
// always keeps the u layout.
struct ChunkFwdHShapes {
  ShapeVector h;
  ShapeVector v_new;
  ShapeVector final_state;
};

ChunkFwdHShapes PlanShapes(const ShapeVector &k_shape, const ShapeVector &u_shape, const HostInts &cu_seqlens,
                           const HostInts &chunk_indices, int64_t chunk_size, bool output_final_state,
                           bool state_v_first) {
  const int64_t chunks = CountChunks(cu_seqlens, chunk_indices, chunk_size, k_shape);
  const int64_t key_dim = k_shape[3];
  const int64_t value_dim = u_shape[3];
  const int64_t first = state_v_first ? value_dim : key_dim;
  const int64_t second = state_v_first ? key_dim : value_dim;
  const int64_t sequences = cu_seqlens.has_value() ? static_cast<int64_t>(cu_seqlens->size()) - 1 : k_shape[0];
  ChunkFwdHShapes shapes;
  shapes.h = {k_shape[0], chunks, u_shape[1], first, second};
  shapes.v_new = u_shape;
  if (output_final_state) {
    shapes.final_state = {sequences, u_shape[1], first, second};
  }
  return shapes;
}

// The final state follows the initial state's dtype; without one it is FP32.
ms::TypeId StateType(const std::optional<ms::Tensor> &initial_state) {
  if (initial_state.has_value() && initial_state->is_defined()) {
    return initial_state->data_type();
  }
  return ms::TypeId::kNumberTypeFloat32;
}

void ValidateArgs(const ms::Tensor &k, const ms::Tensor &w, const ms::Tensor &u, const std::optional<ms::Tensor> &g,
                  const std::optional<ms::Tensor> &gk, int64_t chunk_size, bool save_new_value) {
  if (!k.is_defined() || !w.is_defined() || !u.is_defined()) {
    MS_LOG(EXCEPTION) << "chunk_fwd_h: k, w and u must be defined Tensors.";
  }
  const auto k_shape = k.shape();
  const auto u_shape = u.shape();
  if (k_shape.size() != 4 || w.shape().size() != 4 || u_shape.size() != 4) {
    MS_LOG(EXCEPTION) << "chunk_fwd_h: k, w and u must be rank-4 BNSD tensors.";
  }
  if (k_shape[3] != 128 || u_shape[3] != 128) {
    MS_LOG(EXCEPTION) << "chunk_fwd_h: K and V must both be 128, got K=" << k_shape[3] << " V=" << u_shape[3];
  }
  if (chunk_size != 64) {
    MS_LOG(EXCEPTION) << "chunk_fwd_h: chunk_size must be 64, got " << chunk_size;
  }
  if (!save_new_value) {
    MS_LOG(EXCEPTION) << "chunk_fwd_h: save_new_value must be True.";
  }
  const bool has_g = g.has_value() && g->is_defined();
  const bool has_gk = gk.has_value() && gk->is_defined();
  if (has_g == has_gk) {
    MS_LOG(EXCEPTION) << "chunk_fwd_h: exactly one of g and gk must be provided.";
  }
}

class ChunkFwdHRunner final : public ms::pynative::PyboostRunner {
 public:
  ChunkFwdHRunner(bool output_final_state, int64_t chunk_size, bool save_new_value, HostInts cu_seqlens,
                  HostInts chunk_indices, bool use_exp2, bool state_v_first)
      : PyboostRunner("ChunkFwdH"),
        output_final_state_(output_final_state),
        chunk_size_(chunk_size),
        save_new_value_(save_new_value),
        cu_(std::move(cu_seqlens)),
        indices_(std::move(chunk_indices)),
        use_exp2_(use_exp2),
        state_v_first_(state_v_first) {}

  size_t CalcWorkspace() override {
    // Argument order follows the installed aclnn_chunk_fwd_h.h declaration.
    k_ = ChunkFwdHTensor(inputs()[0]);
    w_ = ChunkFwdHTensor(inputs()[1]);
    u_ = ChunkFwdHTensor(inputs()[2]);
    g_ = OptionalChunkFwdHTensor(OptionalInput(3));
    gk_ = OptionalChunkFwdHTensor(OptionalInput(4));
    initial_state_ = OptionalChunkFwdHTensor(OptionalInput(5));
    h_out_ = ChunkFwdHTensor(outputs()[0]);
    v_new_out_ = ChunkFwdHTensor(outputs()[1]);
    final_state_out_ = output_final_state_ ? ChunkFwdHTensor(outputs()[2]) : std::shared_ptr<ascend::aclTensor>{};
    cu_descriptor_ = {ascend::ConvertType(cu_), [](ascend::aclIntArray *value) {
                        if (value != nullptr) {
                          ascend::Release(value);
                        }
                      }};
    indices_descriptor_ = {ascend::ConvertType(indices_), [](ascend::aclIntArray *value) {
                             if (value != nullptr) {
                               ascend::Release(value);
                             }
                           }};
    using WorkspaceFunc =
      int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, bool, int64_t, bool,
              const ascend::aclIntArray *, const ascend::aclIntArray *, bool, bool, const ascend::aclTensor *,
              const ascend::aclTensor *, const ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query = reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnChunkFwdHGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnChunkFwdHGetWorkspaceSize is unavailable. Install a compatible fla_npu OPP "
                           "(for example flash-linear-attention-npu-a2) and configure ASCEND_CUSTOM_OPP_PATH before "
                           "starting Python.";
    }
    auto status =
      query(k_.get(), w_.get(), u_.get(), g_.get(), gk_.get(), initial_state_.get(), output_final_state_, chunk_size_,
            save_new_value_, cu_descriptor_.get(), indices_descriptor_.get(), use_exp2_, state_v_first_, h_out_.get(),
            v_new_out_.get(), final_state_out_.get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnChunkFwdHGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  // Optional tensors arrive as Run() inputs 3..5; an omitted one stays
  // undefined and becomes a null aclTensor descriptor.
  std::optional<ms::Tensor> OptionalInput(size_t index) const {
    if (index >= inputs().size() || !inputs()[index].is_defined()) {
      return std::nullopt;
    }
    return inputs()[index];
  }

  void LaunchKernel() override {
    const std::string api = "aclnnChunkFwdH";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  bool output_final_state_;
  int64_t chunk_size_;
  bool save_new_value_;
  HostInts cu_;
  HostInts indices_;
  bool use_exp2_;
  bool state_v_first_;
  std::shared_ptr<ascend::aclTensor> k_;
  std::shared_ptr<ascend::aclTensor> w_;
  std::shared_ptr<ascend::aclTensor> u_;
  std::shared_ptr<ascend::aclTensor> g_;
  std::shared_ptr<ascend::aclTensor> gk_;
  std::shared_ptr<ascend::aclTensor> initial_state_;
  std::shared_ptr<ascend::aclTensor> h_out_;
  std::shared_ptr<ascend::aclTensor> v_new_out_;
  std::shared_ptr<ascend::aclTensor> final_state_out_;
  std::shared_ptr<ascend::aclIntArray> cu_descriptor_;
  std::shared_ptr<ascend::aclIntArray> indices_descriptor_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

// PyboostRunner::Call passes these directly to inner::ConvertStubNodeToTensor,
// which only specializes ms::Tensor, std::optional<ms::Tensor> and
// std::vector<T>. Every tensor therefore has to be its own Call argument: a
// wrapper struct would be a silent no-op and leave the stub nodes unconverted.
std::vector<ms::Tensor> ChunkFwdH(const ms::Tensor &k, const ms::Tensor &w, const ms::Tensor &u,
                                  const std::optional<ms::Tensor> &g, const std::optional<ms::Tensor> &gk,
                                  const std::optional<ms::Tensor> &initial_state, bool output_final_state,
                                  int64_t chunk_size, bool save_new_value, HostInts cu_seqlens, HostInts chunk_indices,
                                  bool use_exp2, bool state_v_first) {
  ValidateArgs(k, w, u, g, gk, chunk_size, save_new_value);
  const auto shapes =
    PlanShapes(k.shape(), u.shape(), cu_seqlens, chunk_indices, chunk_size, output_final_state, state_v_first);
  auto h_out = ms::Tensor(k.data_type(), shapes.h);
  auto v_new_out = ms::Tensor(u.data_type(), shapes.v_new);
  auto runner = std::make_shared<ChunkFwdHRunner>(output_final_state, chunk_size, save_new_value, cu_seqlens,
                                                  chunk_indices, use_exp2, state_v_first);
  // Every tensor the kernel reads has to be a Run() input, otherwise
  // PyboostRunner never prepares or synchronises its device address and the
  // kernel launches against an unwritten GM pointer. Omitted optional tensors
  // stay undefined and are skipped by PyboostRunner.
  const std::vector<ms::Tensor> inputs = {
    k, w, u, g.value_or(ms::Tensor()), gk.value_or(ms::Tensor()), initial_state.value_or(ms::Tensor())};
  if (output_final_state) {
    auto final_state_out = ms::Tensor(StateType(initial_state), shapes.final_state);
    runner->Run(inputs, {h_out, v_new_out, final_state_out});
    return {h_out, v_new_out, final_state_out};
  }
  runner->Run(inputs, {h_out, v_new_out});
  return {h_out, v_new_out};
}

pybind11::object PyboostChunkFwdH(const ms::Tensor &k, const ms::Tensor &w, const ms::Tensor &u,
                                  const std::optional<ms::Tensor> &g, const std::optional<ms::Tensor> &gk,
                                  const std::optional<ms::Tensor> &initial_state, bool output_final_state,
                                  int64_t chunk_size, bool save_new_value, const HostInts &cu_seqlens,
                                  const HostInts &chunk_indices, bool use_exp2, bool state_v_first) {
  // The optional third output only exists when the caller asks for it, so the
  // promise count differs between the two branches.
  if (output_final_state) {
    return ms::pynative::PyboostRunner::Call<3>(ChunkFwdH, k, w, u, g, gk, initial_state, output_final_state,
                                                chunk_size, save_new_value, cu_seqlens, chunk_indices, use_exp2,
                                                state_v_first);
  }
  return ms::pynative::PyboostRunner::Call<2>(ChunkFwdH, k, w, u, g, gk, initial_state, output_final_state, chunk_size,
                                              save_new_value, cu_seqlens, chunk_indices, use_exp2, state_v_first);
}
}  // namespace

namespace mindspore::msa::fla_npu {
void RegisterChunkFwdH(pybind11::module_ &module) {
  module.def("chunk_fwd_h", &PyboostChunkFwdH, pybind11::arg("k"), pybind11::arg("w"), pybind11::arg("u"),
             pybind11::arg("g"), pybind11::arg("gk"), pybind11::arg("initial_state"),
             pybind11::arg("output_final_state"), pybind11::arg("chunk_size"), pybind11::arg("save_new_value"),
             pybind11::arg("cu_seqlens"), pybind11::arg("chunk_indices"), pybind11::arg("use_exp2"),
             pybind11::arg("state_v_first"));
}
}  // namespace mindspore::msa::fla_npu
