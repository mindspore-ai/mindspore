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
#include <tuple>
#include <utility>
#include <vector>
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "fla_npu/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;
using HostInts = std::optional<std::vector<int64_t>>;

constexpr int64_t kChunkSize = 64;
constexpr size_t kOutputSlots = 13;
constexpr size_t kRequiredSlotCount = 6;
constexpr size_t kForwardSlotCount = 7;
constexpr size_t kRecomputeSlotCount = 12;

// Slot indices of the fixed public tuple; the OPP keeps all thirteen IR outputs
// and only switches which ones the kernel writes.
constexpr int64_t kGk = 0;
constexpr int64_t kAqk = 1;
constexpr int64_t kAkk = 2;
constexpr int64_t kW = 3;
constexpr int64_t kU = 4;
constexpr int64_t kQg = 5;
constexpr int64_t kKg = 6;
constexpr int64_t kQgScaled = 7;
constexpr int64_t kQHat = 8;
constexpr int64_t kKHat = 9;
constexpr int64_t kQRstd = 10;
constexpr int64_t kKRstd = 11;
constexpr int64_t kBetaEff = 12;

// The OPP rejects any output-pointer combination outside these four masks, so
// the adapter derives the slots here and lets the ACLNN layer confirm it.
constexpr uint32_t Bit(int64_t slot) { return 1U << slot; }
constexpr uint32_t kRequiredMask = Bit(kGk) | Bit(kAqk) | Bit(kW) | Bit(kU) | Bit(kKg) | Bit(kQgScaled);
constexpr uint32_t kForwardMask = kRequiredMask | Bit(kAkk);
constexpr uint32_t kRecomputeMask = kForwardMask | Bit(kQHat) | Bit(kKHat) | Bit(kQRstd) | Bit(kKRstd) | Bit(kBetaEff);
constexpr uint32_t kSaveMask = (1U << kOutputSlots) - 1U;

std::vector<int64_t> SlotIndices(const std::string &backward_mode) {
  if (backward_mode == "none") {
    return {kGk, kAqk, kW, kU, kKg, kQgScaled};
  }
  if (backward_mode == "forward") {
    return {kGk, kAqk, kAkk, kW, kU, kKg, kQgScaled};
  }
  if (backward_mode == "recompute") {
    return {kGk, kAqk, kAkk, kW, kU, kKg, kQgScaled, kQHat, kKHat, kQRstd, kKRstd, kBetaEff};
  }
  if (backward_mode == "save") {
    return {kGk, kAqk, kAkk, kW, kU, kQg, kKg, kQgScaled, kQHat, kKHat, kQRstd, kKRstd, kBetaEff};
  }
  MS_LOG(EXCEPTION) << "chunk_kda_fwd_prepare: backward_mode must be none/forward/recompute/save, got '"
                    << backward_mode << "'.";
}

uint32_t MaskOf(const std::vector<int64_t> &slots) {
  uint32_t mask = 0;
  for (int64_t slot : slots) {
    if (slot < 0 || static_cast<size_t>(slot) >= kOutputSlots) {
      MS_LOG(EXCEPTION) << "chunk_kda_fwd_prepare: output slot index out of range: " << slot;
    }
    mask |= 1U << slot;
  }
  return mask;
}

void ValidateMode(const std::vector<int64_t> &slots) {
  const uint32_t mask = MaskOf(slots);
  if (mask != kRequiredMask && mask != kForwardMask && mask != kRecomputeMask && mask != kSaveMask) {
    MS_LOG(EXCEPTION) << "chunk_kda_fwd_prepare: output slots must be exactly one of the "
                         "none/forward/recompute/save sets, got mask=0x"
                      << mask;
  }
}

// Every tensor is delivered as a non-private ND descriptor whose storage shape
// is the tensor's own logical shape; the generic rank-based converter would
// choose NCHW/NCDHW instead. This mirrors the pinned upstream bridge, which
// spells inputs as `nd_tensor(...)` (`acl_format_override=ACL_FORMAT_ND` plus
// `storage_shape_override=` the logical sizes) and outputs as
// `nd_logical_out_tensor(...)`; see fla_npu
// `torch_custom/fla_npu/csrc/include/stable/exec.h` and
// `acl_meta.h::AclTensorView(logical_storage=true)`. That upstream spelling uses
// the metadata's own sizes as the storage shape for contiguous tensors;
// non-contiguous views fall back to the flat extent. MindSpore keeps the
// pre-view physical `ori_shape` after a reshape of a dense tensor (e.g. a packed
// rank-3 NTD spelling reshaped from (1, H, T, D)), so passing that instead of
// the logical shape makes the Prepare tiling read the wrong rank and reject a
// legal packed input with status 561103. Using the logical shape for both the
// sizes and the storage dims matches the upstream descriptor for every
// contiguous spelling; non-contiguous transpose views still carry the correct
// logical strides and produced bitwise-identical results in the tests.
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

// Mirrors the upstream Python shape table so the allocated outputs cannot
// disagree with the OPP's own per-slot shape validation.
struct PrepareShapes {
  ShapeVector key;
  ShapeVector value;
  ShapeVector matrix;
  ShapeVector qk_head;
  ShapeVector qk_scalar;
  ShapeVector value_scalar;
};

PrepareShapes PlanShapes(const ShapeVector &q_shape, const ShapeVector &v_shape, const std::string &layout,
                         int64_t chunk_size) {
  const bool rank3 = layout == "TND" || layout == "NTD";
  const size_t expected_rank = rank3 ? 3U : 4U;
  if (q_shape.size() != expected_rank || v_shape.size() != expected_rank) {
    MS_LOG(EXCEPTION) << "chunk_kda_fwd_prepare: layout " << layout << " requires rank " << expected_rank
                      << " q/k/v/g, got q rank " << q_shape.size() << " and v rank " << v_shape.size() << ".";
  }
  int64_t batch = 1;
  int64_t seq_len = 0;
  int64_t qk_heads = 0;
  int64_t key_dim = 0;
  int64_t value_heads = 0;
  int64_t value_dim = 0;
  if (layout == "NTD") {
    qk_heads = q_shape[0];
    seq_len = q_shape[1];
    key_dim = q_shape[2];
    value_heads = v_shape[0];
    value_dim = v_shape[2];
  } else if (layout == "TND") {
    seq_len = q_shape[0];
    qk_heads = q_shape[1];
    key_dim = q_shape[2];
    value_heads = v_shape[1];
    value_dim = v_shape[2];
  } else if (layout == "BSND") {
    batch = q_shape[0];
    seq_len = q_shape[1];
    qk_heads = q_shape[2];
    key_dim = q_shape[3];
    value_heads = v_shape[2];
    value_dim = v_shape[3];
  } else if (layout == "BNSD") {
    batch = q_shape[0];
    qk_heads = q_shape[1];
    seq_len = q_shape[2];
    key_dim = q_shape[3];
    value_heads = v_shape[1];
    value_dim = v_shape[3];
  } else {
    MS_LOG(EXCEPTION) << "chunk_kda_fwd_prepare: layout must be BNSD, BSND, TND or NTD, got '" << layout << "'.";
  }
  if (key_dim != 128 || value_dim != 128) {
    MS_LOG(EXCEPTION) << "chunk_kda_fwd_prepare: K and V must both be 128, got K=" << key_dim << " V=" << value_dim;
  }
  const auto prefix = [&]() -> ShapeVector {
    return rank3 ? ShapeVector{value_heads, seq_len} : ShapeVector{batch, value_heads, seq_len};
  }();
  const auto append = [](const ShapeVector &head, int64_t last) {
    ShapeVector shape = head;
    shape.push_back(last);
    return shape;
  };
  const auto qk_prefix = [&]() -> ShapeVector {
    return rank3 ? ShapeVector{qk_heads, seq_len} : ShapeVector{batch, qk_heads, seq_len};
  }();
  PrepareShapes shapes;
  shapes.key = append(prefix, key_dim);
  shapes.value = append(prefix, value_dim);
  shapes.matrix = append(prefix, chunk_size);
  shapes.qk_head = append(qk_prefix, key_dim);
  shapes.qk_scalar = qk_prefix;
  shapes.value_scalar = prefix;
  return shapes;
}

class ChunkKdaFwdPrepareRunner final : public ms::pynative::PyboostRunner {
 public:
  ChunkKdaFwdPrepareRunner(std::string layout, double scale, int64_t chunk_size, double epsilon,
                           bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel, bool use_beta_sigmoid_in_kernel,
                           bool allow_neg_eigval, bool safe_gate, double lower_bound, bool use_exp2,
                           HostInts cu_seqlens, HostInts chunk_indices, const std::vector<int64_t> &slots)
      : PyboostRunner("ChunkKdaFwdPrepare"),
        layout_(std::move(layout)),
        scale_(scale),
        chunk_size_(chunk_size),
        epsilon_(epsilon),
        use_qk_l2norm_in_kernel_(use_qk_l2norm_in_kernel),
        use_gate_in_kernel_(use_gate_in_kernel),
        use_beta_sigmoid_in_kernel_(use_beta_sigmoid_in_kernel),
        allow_neg_eigval_(allow_neg_eigval),
        safe_gate_(safe_gate),
        lower_bound_(lower_bound),
        use_exp2_(use_exp2),
        cu_(std::move(cu_seqlens)),
        indices_(std::move(chunk_indices)),
        slots_(slots) {}

  void SetOptionalInputs(const std::optional<ms::Tensor> &a_log, const std::optional<ms::Tensor> &dt_bias) {
    a_log_optional_ = a_log;
    dt_bias_optional_ = dt_bias;
  }

  size_t CalcWorkspace() override {
    // Argument order follows the installed aclnn_chunk_kda_fwd_prepare.h
    // declaration; absent output slots stay null so the OPP sees one legal mask.
    q_ = PrepareTensor(inputs()[0]);
    k_ = PrepareTensor(inputs()[1]);
    v_ = PrepareTensor(inputs()[2]);
    g_ = PrepareTensor(inputs()[3]);
    beta_ = PrepareTensor(inputs()[4]);
    a_log_ = OptionalPrepareTensor(a_log_optional_);
    dt_bias_ = OptionalPrepareTensor(dt_bias_optional_);
    for (size_t index = 0; index < slots_.size(); ++index) {
      out_[slots_[index]] = PrepareTensor(outputs()[index]);
    }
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
    using WorkspaceFunc = int (*)(
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclIntArray *,
      const ascend::aclIntArray *, const char *, double, int64_t, double, bool, bool, bool, bool, bool, double, bool,
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
      const ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);
    static const auto query =
      reinterpret_cast<WorkspaceFunc>(ascend::GetOpApiFunc("aclnnChunkKdaFwdPrepareGetWorkspaceSize"));
    if (query == nullptr) {
      MS_LOG(EXCEPTION) << "aclnnChunkKdaFwdPrepareGetWorkspaceSize is unavailable. Install a compatible fla_npu "
                           "OPP (for example flash-linear-attention-npu-a2) and configure ASCEND_CUSTOM_OPP_PATH "
                           "before starting Python.";
    }
    auto status =
      query(q_.get(), k_.get(), v_.get(), g_.get(), beta_.get(), a_log_.get(), dt_bias_.get(), cu_descriptor_.get(),
            indices_descriptor_.get(), layout_.c_str(), scale_, chunk_size_, epsilon_, use_qk_l2norm_in_kernel_,
            use_gate_in_kernel_, use_beta_sigmoid_in_kernel_, allow_neg_eigval_, safe_gate_, lower_bound_, use_exp2_,
            Slot(kGk), Slot(kAqk), Slot(kAkk), Slot(kW), Slot(kU), Slot(kQg), Slot(kKg), Slot(kQgScaled), Slot(kQHat),
            Slot(kKHat), Slot(kQRstd), Slot(kKRstd), Slot(kBetaEff), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnChunkKdaFwdPrepareGetWorkspaceSize failed: " << status << " (mask=0x" << MaskOf(slots_)
                        << ", layout=" << layout_ << ")";
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnChunkKdaFwdPrepare";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  const ascend::aclTensor *Slot(int64_t index) const { return out_[static_cast<size_t>(index)].get(); }

  std::string layout_;
  double scale_;
  int64_t chunk_size_;
  double epsilon_;
  bool use_qk_l2norm_in_kernel_;
  bool use_gate_in_kernel_;
  bool use_beta_sigmoid_in_kernel_;
  bool allow_neg_eigval_;
  bool safe_gate_;
  double lower_bound_;
  bool use_exp2_;
  HostInts cu_;
  HostInts indices_;
  std::vector<int64_t> slots_;
  std::optional<ms::Tensor> a_log_optional_;
  std::optional<ms::Tensor> dt_bias_optional_;
  std::shared_ptr<ascend::aclTensor> q_;
  std::shared_ptr<ascend::aclTensor> k_;
  std::shared_ptr<ascend::aclTensor> v_;
  std::shared_ptr<ascend::aclTensor> g_;
  std::shared_ptr<ascend::aclTensor> beta_;
  std::shared_ptr<ascend::aclTensor> a_log_;
  std::shared_ptr<ascend::aclTensor> dt_bias_;
  std::vector<std::shared_ptr<ascend::aclTensor>> out_ = std::vector<std::shared_ptr<ascend::aclTensor>>(kOutputSlots);
  std::shared_ptr<ascend::aclIntArray> cu_descriptor_;
  std::shared_ptr<ascend::aclIntArray> indices_descriptor_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

void ValidateInputs(const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &v, const ms::Tensor &g,
                    const ms::Tensor &beta, int64_t chunk_size, const std::optional<ms::Tensor> &a_log,
                    const std::optional<ms::Tensor> &dt_bias, bool use_gate_in_kernel, bool safe_gate,
                    bool allow_neg_eigval, bool use_beta_sigmoid_in_kernel) {
  if (!q.is_defined() || !k.is_defined() || !v.is_defined() || !g.is_defined() || !beta.is_defined()) {
    MS_LOG(EXCEPTION) << "chunk_kda_fwd_prepare: q, k, v, g and beta must be defined Tensors.";
  }
  if (chunk_size != kChunkSize) {
    MS_LOG(EXCEPTION) << "chunk_kda_fwd_prepare: chunk_size must be 64, got " << chunk_size;
  }
  if (q.shape() != k.shape()) {
    MS_LOG(EXCEPTION) << "chunk_kda_fwd_prepare: q and k must have exactly the same shape.";
  }
  const bool has_gate_tensors = a_log.has_value() && a_log->is_defined();
  const bool has_bias = dt_bias.has_value() && dt_bias->is_defined();
  if (!use_gate_in_kernel) {
    if (has_gate_tensors || has_bias || safe_gate) {
      MS_LOG(EXCEPTION) << "chunk_kda_fwd_prepare: use_gate_in_kernel=False requires a_log and dt_bias to be "
                           "omitted and safe_gate to be False.";
    }
  } else if (!has_gate_tensors) {
    MS_LOG(EXCEPTION) << "chunk_kda_fwd_prepare: use_gate_in_kernel=True requires A_log.";
  }
  if (allow_neg_eigval && !use_beta_sigmoid_in_kernel) {
    MS_LOG(EXCEPTION) << "chunk_kda_fwd_prepare: allow_neg_eigval=True requires "
                         "use_beta_sigmoid_in_kernel=True.";
  }
}

// PyboostRunner::Call converts only ms::Tensor, std::optional<ms::Tensor> and
// std::vector<T>, so every tensor is passed as its own argument.
std::vector<ms::Tensor> ChunkKdaFwdPrepare(
  const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &v, const ms::Tensor &g, const ms::Tensor &beta,
  const std::optional<ms::Tensor> &a_log, const std::optional<ms::Tensor> &dt_bias, const std::string &layout,
  double scale, int64_t chunk_size, double epsilon, bool use_qk_l2norm_in_kernel, bool use_gate_in_kernel,
  bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval, bool safe_gate, double lower_bound, bool use_exp2,
  HostInts cu_seqlens, HostInts chunk_indices, const std::string &backward_mode) {
  ValidateInputs(q, k, v, g, beta, chunk_size, a_log, dt_bias, use_gate_in_kernel, safe_gate, allow_neg_eigval,
                 use_beta_sigmoid_in_kernel);
  const auto slots = SlotIndices(backward_mode);
  ValidateMode(slots);
  const auto shapes = PlanShapes(q.shape(), v.shape(), layout, chunk_size);
  const auto bf16 = q.data_type();
  const auto fp32 = ms::TypeId::kNumberTypeFloat32;
  std::vector<ms::Tensor> allocated;
  allocated.reserve(slots.size());
  for (int64_t slot : slots) {
    // Slot -> (dtype, shape) follows the upstream shape table exactly:
    // u uses the value shape, Aqk/Akk the 64-wide matrix, the rest key shapes.
    const auto &shape = (slot == kU)                         ? shapes.value
                        : (slot == kAqk || slot == kAkk)     ? shapes.matrix
                        : (slot == kQHat || slot == kKHat)   ? shapes.qk_head
                        : (slot == kQRstd || slot == kKRstd) ? shapes.qk_scalar
                        : (slot == kBetaEff)                 ? shapes.value_scalar
                                                             : shapes.key;
    const bool fp32_slot = slot == kGk || slot == kQRstd || slot == kKRstd || slot == kBetaEff;
    allocated.emplace_back(fp32_slot ? fp32 : bf16, shape);
  }
  auto runner = std::make_shared<ChunkKdaFwdPrepareRunner>(
    layout, scale, chunk_size, epsilon, use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel,
    allow_neg_eigval, safe_gate, lower_bound, use_exp2, cu_seqlens, chunk_indices, slots);
  runner->SetOptionalInputs(a_log, dt_bias);
  // Pass the optional tensors through inputs() as well: the runner skips
  // undefined entries but allocates the device address of the defined ones,
  // which CalcWorkspace needs before aclCreateTensor can use them.
  runner->Run({q, k, v, g, beta, a_log.value_or(ms::Tensor()), dt_bias.value_or(ms::Tensor())}, allocated);
  return allocated;
}

// Rebuild the fixed thirteen-slot tuple: the bridge returns only the slots the
// caller's backward_mode actually writes and everything else stays None.
py::object Assemble(py::object result, const std::vector<int64_t> &slots) {
  py::tuple tuple(kOutputSlots);
  for (size_t index = 0; index < kOutputSlots; ++index) {
    tuple[index] = py::none();
  }
  py::tuple values = py::reinterpret_borrow<py::tuple>(result);
  if (static_cast<size_t>(py::len(values)) != slots.size()) {
    MS_LOG(EXCEPTION) << "chunk_kda_fwd_prepare: bridge returned " << py::len(values) << " outputs for " << slots.size()
                      << " selected slots.";
  }
  for (size_t index = 0; index < slots.size(); ++index) {
    tuple[static_cast<size_t>(slots[index])] = values[index];
  }
  return std::move(tuple);
}

py::object PyboostChunkKdaFwdPrepare(const ms::Tensor &q, const ms::Tensor &k, const ms::Tensor &v, const ms::Tensor &g,
                                     const ms::Tensor &beta, const std::optional<ms::Tensor> &a_log,
                                     const std::optional<ms::Tensor> &dt_bias, const std::string &layout, double scale,
                                     int64_t chunk_size, double epsilon, bool use_qk_l2norm_in_kernel,
                                     bool use_gate_in_kernel, bool use_beta_sigmoid_in_kernel, bool allow_neg_eigval,
                                     bool safe_gate, double lower_bound, bool use_exp2, const HostInts &cu_seqlens,
                                     const HostInts &chunk_indices, const std::string &backward_mode) {
  // The promise count is the compile-time slot count, so each legal mask needs
  // its own instantiation of Call.
  const auto slots = SlotIndices(backward_mode);
  ValidateMode(slots);
  switch (slots.size()) {
    case kRequiredSlotCount:
      return Assemble(ms::pynative::PyboostRunner::Call<kRequiredSlotCount>(
                        ChunkKdaFwdPrepare, q, k, v, g, beta, a_log, dt_bias, layout, scale, chunk_size, epsilon,
                        use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel, allow_neg_eigval,
                        safe_gate, lower_bound, use_exp2, cu_seqlens, chunk_indices, backward_mode),
                      slots);
    case kForwardSlotCount:
      return Assemble(ms::pynative::PyboostRunner::Call<kForwardSlotCount>(
                        ChunkKdaFwdPrepare, q, k, v, g, beta, a_log, dt_bias, layout, scale, chunk_size, epsilon,
                        use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel, allow_neg_eigval,
                        safe_gate, lower_bound, use_exp2, cu_seqlens, chunk_indices, backward_mode),
                      slots);
    case kRecomputeSlotCount:
      return Assemble(ms::pynative::PyboostRunner::Call<kRecomputeSlotCount>(
                        ChunkKdaFwdPrepare, q, k, v, g, beta, a_log, dt_bias, layout, scale, chunk_size, epsilon,
                        use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel, allow_neg_eigval,
                        safe_gate, lower_bound, use_exp2, cu_seqlens, chunk_indices, backward_mode),
                      slots);
    case kOutputSlots:
      return Assemble(ms::pynative::PyboostRunner::Call<kOutputSlots>(
                        ChunkKdaFwdPrepare, q, k, v, g, beta, a_log, dt_bias, layout, scale, chunk_size, epsilon,
                        use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel, allow_neg_eigval,
                        safe_gate, lower_bound, use_exp2, cu_seqlens, chunk_indices, backward_mode),
                      slots);
    default:
      MS_LOG(EXCEPTION) << "chunk_kda_fwd_prepare: unsupported slot count " << slots.size();
  }
}
}  // namespace

namespace mindspore::msa::fla_npu {
void RegisterChunkKdaFwdPrepare(pybind11::module_ &module) {
  module.def("chunk_kda_fwd_prepare", &PyboostChunkKdaFwdPrepare, pybind11::arg("q"), pybind11::arg("k"),
             pybind11::arg("v"), pybind11::arg("g"), pybind11::arg("beta"), pybind11::arg("a_log"),
             pybind11::arg("dt_bias"), pybind11::arg("layout"), pybind11::arg("scale"), pybind11::arg("chunk_size"),
             pybind11::arg("epsilon"), pybind11::arg("use_qk_l2norm_in_kernel"), pybind11::arg("use_gate_in_kernel"),
             pybind11::arg("use_beta_sigmoid_in_kernel"), pybind11::arg("allow_neg_eigval"), pybind11::arg("safe_gate"),
             pybind11::arg("lower_bound"), pybind11::arg("use_exp2"), pybind11::arg("cu_seqlens"),
             pybind11::arg("chunk_indices"), pybind11::arg("backward_mode"));
}
}  // namespace mindspore::msa::fla_npu
