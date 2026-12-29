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

// The recompute ACLNN writes its own logical head-major outputs. Describe every
// tensor as ND with the tensor's logical sizes (not the pre-view physical
// ori_shape, which can be stale after a transpose with a singleton axis).
std::shared_ptr<ascend::aclTensor> PrepareTensor(const ms::Tensor &tensor) {
  static const auto create = reinterpret_cast<ascend::_aclCreateTensor>(ascend::GetOpApiFunc("aclCreateTensor"));
  MS_EXCEPTION_IF_NULL(create);
  const auto &shape = tensor.shape();
  const auto strides = tensor.stride();
  auto *descriptor = create(shape.data(), shape.size(), ascend::AclConverter::ConvertType(tensor.data_type()),
                            strides.data(), tensor.storage_offset(), ACL_FORMAT_ND, shape.data(), shape.size(),
                            tensor.tensor()->device_address()->GetMutablePtr());
  MS_EXCEPTION_IF_NULL(descriptor);
  return {descriptor, [](ascend::aclTensor *value) {
            if (value != nullptr) {
              ascend::Release(value);
            }
          }};
}

std::shared_ptr<ascend::aclTensor> OptionalPrepareTensor(const std::optional<ms::Tensor> &tensor) {
  if (!tensor.has_value() || !tensor->is_defined()) {
    return {nullptr, [](ascend::aclTensor *) {}};
  }
  return PrepareTensor(*tensor);
}

class ChunkKdaBwdRecomputeRunner final : public ms::pynative::PyboostRunner {
 public:
  ChunkKdaBwdRecomputeRunner(std::string layout, int64_t chunk_size, bool use_exp2, double lower_bound,
                             bool use_gate_in_kernel, HostInts cu_seqlens, HostInts chunk_indices)
      : PyboostRunner("ChunkKdaBwdRecompute"),
        layout_(std::move(layout)),
        chunk_size_(chunk_size),
        use_exp2_(use_exp2),
        lower_bound_(lower_bound),
        use_gate_in_kernel_(use_gate_in_kernel),
        cu_seqlens_(std::move(cu_seqlens)),
        chunk_indices_(std::move(chunk_indices)) {}

  void SetOptionalInputs(const std::optional<ms::Tensor> &a_log, const std::optional<ms::Tensor> &dt_bias) {
    a_log_optional_ = a_log;
    dt_bias_optional_ = dt_bias;
  }

  size_t CalcWorkspace() override {
    if (inputs().size() != 8) {
      MS_LOG(EXCEPTION) << "chunk_kda_bwd_recompute: expected 8 input slots, got " << inputs().size();
    }
    if (outputs().size() != (use_gate_in_kernel_ ? 5U : 4U)) {
      MS_LOG(EXCEPTION) << "chunk_kda_bwd_recompute: expected " << (use_gate_in_kernel_ ? 5 : 4)
                        << " output slots, got " << outputs().size();
    }
    q_ = PrepareTensor(inputs()[0]);
    k_ = PrepareTensor(inputs()[1]);
    v_ = PrepareTensor(inputs()[2]);
    g_ = PrepareTensor(inputs()[3]);
    beta_ = PrepareTensor(inputs()[4]);
    a_ = PrepareTensor(inputs()[5]);
    a_log_ = OptionalPrepareTensor(a_log_optional_);
    dt_bias_ = OptionalPrepareTensor(dt_bias_optional_);
    w_ = PrepareTensor(outputs()[0]);
    u_ = PrepareTensor(outputs()[1]);
    qg_ = PrepareTensor(outputs()[2]);
    kg_ = PrepareTensor(outputs()[3]);
    if (use_gate_in_kernel_) {
      gk_ = PrepareTensor(outputs()[4]);
    }
    cu_descriptor_ = {ascend::ConvertType(cu_seqlens_), [](ascend::aclIntArray *value) {
                        if (value != nullptr) {
                          ascend::Release(value);
                        }
                      }};
    indices_descriptor_ = {ascend::ConvertType(chunk_indices_), [](ascend::aclIntArray *value) {
                             if (value != nullptr) {
                               ascend::Release(value);
                             }
                           }};
    // Argument order follows aclnnChunkKdaBwdRecomputeGetWorkspaceSize exactly.
    // Passing a non-null gkOut is what tells the L2 ACLNN layer to compute the
    // safe gate and expose gk; without it the kernel uses an internal buffer.
    using WorkspaceFunc = int (*)(
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclIntArray *, const ascend::aclIntArray *, int64_t, bool, double, const char *,
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnChunkKdaBwdRecomputeGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnChunkKdaBwdRecomputeGetWorkspaceSize is unavailable. Install a compatible fla_npu "
                           "wheel whose embedded OPP exports ChunkKdaBwdRecompute and configure "
                           "ASCEND_CUSTOM_OPP_PATH before starting Python.";
    }
    auto status =
      query(q_.get(), k_.get(), v_.get(), g_.get(), beta_.get(), a_.get(), a_log_.get(), dt_bias_.get(),
            cu_descriptor_.get(), indices_descriptor_.get(), chunk_size_, use_exp2_, lower_bound_, layout_.c_str(),
            w_.get(), u_.get(), qg_.get(), kg_.get(), gk_ ? gk_.get() : nullptr, &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnChunkKdaBwdRecomputeGetWorkspaceSize failed: " << status
                        << " (use_gate_in_kernel=" << (use_gate_in_kernel_ ? "true" : "false")
                        << ", chunk_size=" << chunk_size_ << ")";
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnChunkKdaBwdRecompute";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  std::string layout_;
  int64_t chunk_size_;
  bool use_exp2_;
  double lower_bound_;
  bool use_gate_in_kernel_;
  HostInts cu_seqlens_;
  HostInts chunk_indices_;
  std::optional<ms::Tensor> a_log_optional_;
  std::optional<ms::Tensor> dt_bias_optional_;
  std::shared_ptr<ascend::aclTensor> q_;
  std::shared_ptr<ascend::aclTensor> k_;
  std::shared_ptr<ascend::aclTensor> v_;
  std::shared_ptr<ascend::aclTensor> g_;
  std::shared_ptr<ascend::aclTensor> beta_;
  std::shared_ptr<ascend::aclTensor> a_;
  std::shared_ptr<ascend::aclTensor> a_log_;
  std::shared_ptr<ascend::aclTensor> dt_bias_;
  std::shared_ptr<ascend::aclTensor> w_;
  std::shared_ptr<ascend::aclTensor> u_;
  std::shared_ptr<ascend::aclTensor> qg_;
  std::shared_ptr<ascend::aclTensor> kg_;
  std::shared_ptr<ascend::aclTensor> gk_;
  std::shared_ptr<ascend::aclIntArray> cu_descriptor_;
  std::shared_ptr<ascend::aclIntArray> indices_descriptor_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

std::vector<ms::Tensor> ChunkKdaBwdRecompute(const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &v,
                                             const ms::Tensor &g, const ms::Tensor &beta, const ms::Tensor &a,
                                             const std::optional<ms::Tensor> &a_log,
                                             const std::optional<ms::Tensor> &dt_bias, const std::string &layout,
                                             int64_t chunk_size, bool use_exp2, double lower_bound,
                                             bool use_gate_in_kernel, HostInts cu_seqlens, HostInts chunk_indices) {
  if (layout != "BNSD" && layout != "NTD") {
    MS_LOG(EXCEPTION) << "Recompute input_layout must be BNSD or NTD";
  }
  // Same allocation order as the upstream Stable-ABI adapter: w/u follow v
  // metadata, qg/kg are always BF16 and follow g's logical shape, and gk is
  // FP32 only when use_gate_in_kernel asks for the visible output.
  auto w = ms::Tensor(v.data_type(), v.shape());
  auto u = ms::Tensor(v.data_type(), v.shape());
  auto qg = ms::Tensor(ms::TypeId::kNumberTypeBFloat16, g.shape());
  auto kg = ms::Tensor(ms::TypeId::kNumberTypeBFloat16, g.shape());
  std::vector<ms::Tensor> outputs = {w, u, qg, kg};
  if (use_gate_in_kernel) {
    outputs.emplace_back(ms::TypeId::kNumberTypeFloat32, g.shape());
  }
  auto runner = std::make_shared<ChunkKdaBwdRecomputeRunner>(layout, chunk_size, use_exp2, lower_bound,
                                                             use_gate_in_kernel, cu_seqlens, chunk_indices);
  runner->SetOptionalInputs(a_log, dt_bias);
  // Optional tensors travel through inputs() as undefined placeholders so the
  // framework allocates their device addresses when they are present.
  runner->Run({q, k, v, g, beta, a, a_log.value_or(ms::Tensor()), dt_bias.value_or(ms::Tensor())}, outputs);
  return outputs;
}

py::object Assemble(py::object result, bool has_gk) {
  py::tuple values = py::reinterpret_borrow<py::tuple>(result);
  if (static_cast<size_t>(py::len(values)) != (has_gk ? 5U : 4U)) {
    MS_LOG(EXCEPTION) << "chunk_kda_bwd_recompute: bridge returned " << py::len(values) << " outputs.";
  }
  py::tuple tuple(5);
  if (has_gk) {
    tuple[0] = values[4];
  } else {
    tuple[0] = py::none();
  }
  tuple[1] = values[0];
  tuple[2] = values[1];
  tuple[3] = values[2];
  tuple[4] = values[3];
  return std::move(tuple);
}

py::object PyboostChunkKdaBwdRecompute(const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &v,
                                       const ms::Tensor &g, const ms::Tensor &beta, const ms::Tensor &a,
                                       const std::optional<ms::Tensor> &a_log, const std::optional<ms::Tensor> &dt_bias,
                                       HostInts cu_seqlens, HostInts chunk_indices, int64_t chunk_size, bool use_exp2,
                                       double lower_bound, const std::string &input_layout, bool use_gate_in_kernel) {
  if (use_gate_in_kernel) {
    return Assemble(ms::pynative::PyboostRunner::Call<5>(ChunkKdaBwdRecompute, q, k, v, g, beta, a, a_log, dt_bias,
                                                         input_layout, chunk_size, use_exp2, lower_bound,
                                                         use_gate_in_kernel, cu_seqlens, chunk_indices),
                    true);
  }
  return Assemble(ms::pynative::PyboostRunner::Call<4>(ChunkKdaBwdRecompute, q, k, v, g, beta, a, a_log, dt_bias,
                                                       input_layout, chunk_size, use_exp2, lower_bound,
                                                       use_gate_in_kernel, cu_seqlens, chunk_indices),
                  false);
}
}  // namespace

namespace mindspore::msa::fla_npu {
void RegisterChunkKdaBwdRecompute(pybind11::module_ &module) {
  module.def("chunk_kda_bwd_recompute", &PyboostChunkKdaBwdRecompute, pybind11::arg("q"), pybind11::arg("k"),
             pybind11::arg("v"), pybind11::arg("g"), pybind11::arg("beta"), pybind11::arg("a"), pybind11::arg("a_log"),
             pybind11::arg("dt_bias"), pybind11::arg("cu_seqlens"), pybind11::arg("chunk_indices"),
             pybind11::arg("chunk_size"), pybind11::arg("use_exp2"), pybind11::arg("lower_bound"),
             pybind11::arg("input_layout"), pybind11::arg("use_gate_in_kernel"));
}
}  // namespace mindspore::msa::fla_npu
