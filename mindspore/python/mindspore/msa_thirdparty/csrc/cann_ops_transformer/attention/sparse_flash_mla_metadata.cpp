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
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "acl/acl_rt.h"  // NOLINT(build/include_subdir) -- aclrtGetResInCurrentThread for the capacity formula
#include "custom_op_api.h"  // NOLINT(build/include_subdir) -- public installed MindSpore SDK header
#include "cann_ops_transformer/bindings.h"

namespace {
namespace ascend = mindspore::device::ascend;

// ACLNN role order is (cuSeqlensQ?, cuSeqlensOriKv?, cuSeqlensCmpKv?, sequsedQ?, sequsedOriKv?,
// sequsedCmpKv?, cmpResidualKv?, oriTopkLength?, cmpTopkLength?), then the int32 output.
constexpr size_t kRoleCount = 9;

// Capacity formula frozen to the vendored aclnn contract and the official call sample:
// the metadata tensor holds ceil((9 * AIC + 8 * AIV) / 1024) * 1024 int32 words. The kernel
// validates the metadata size against GetSmlaMetadataSize over the core counts IT resolves
// (per-thread resource limits first, PlatformInfo fallback), and inside this process the
// per-thread API reports restricted counts (e.g. 32/64 on 950DT -> 1024) while the kernel's
// resolution lands on the full PlatformInfo counts (-> 2048); no public runtime API exposes
// the kernel's resolution. The capacity is therefore self-certified at the first call by
// probing the kernel's host-side shape validation with candidate sizes (borrowing an input's
// device pointer for the probe descriptor) and caching the accepted one process-wide.
constexpr int64_t kMetadataAlign = 1024;
constexpr int64_t kMetadataCapBound = 128 * 1024;
constexpr int64_t kWordsPerCube = 9;
constexpr int64_t kWordsPerVector = 8;

std::atomic<int64_t> g_smla_metadata_capacity{0};

// An absent optional arrives as an undefined Tensor: PyboostRunner skips it when preparing device
// addresses and this helper turns it into a genuine nullptr descriptor, which is how the ACLNN layer
// expresses "not provided".
std::shared_ptr<ascend::aclTensor> SmlaMetaTensor(const ms::Tensor &tensor) {
  if (!tensor.is_defined()) {
    return nullptr;
  }
  const auto &device_address = tensor.tensor()->device_address();
  if (device_address == nullptr) {
    return nullptr;
  }
  static const auto create = reinterpret_cast<ascend::_aclCreateTensor>(ascend::GetOpApiFunc("aclCreateTensor"));
  MS_EXCEPTION_IF_NULL(create);
  const auto &shape = tensor.shape();
  const auto strides = tensor.stride();
  const auto &storage = tensor.tensor()->storage_info();
  const auto &storage_shape = storage ? storage->ori_shape : shape;
  auto *descriptor = create(shape.data(), shape.size(), ascend::AclConverter::ConvertType(tensor.data_type()),
                            strides.data(), tensor.storage_offset(), ACL_FORMAT_ND, storage_shape.data(),
                            storage_shape.size(), device_address->GetMutablePtr());
  MS_EXCEPTION_IF_NULL(descriptor);
  return {descriptor, [](ascend::aclTensor *value) { ascend::Release(value); }};
}

// Formula candidate from the per-thread core counts; 0 when the runtime does not expose them
// (e.g. no NPU tensor has been created on this thread yet). Never throws.
int64_t SmlaMetadataCapacityHint() {
  uint32_t cubes = 0;
  uint32_t vectors = 0;
  if (aclrtGetResInCurrentThread(ACL_RT_DEV_RES_CUBE_CORE, &cubes) != ACL_SUCCESS ||
      aclrtGetResInCurrentThread(ACL_RT_DEV_RES_VECTOR_CORE, &vectors) != ACL_SUCCESS) {
    return 0;
  }
  if (cubes == 0 || vectors == 0) {
    return 0;
  }
  const int64_t words = static_cast<int64_t>(cubes) * kWordsPerCube + static_cast<int64_t>(vectors) * kWordsPerVector;
  return (words + kMetadataAlign - 1) / kMetadataAlign * kMetadataAlign;
}

// Prototype mirrors the installed aclnn/aclnn_sparse_flash_mla_metadata.h contract: nine tensor
// inputs, the head/sequence/topk scalar block, the two char* layout attributes, the two has-*Kv
// flags, the int32 output, then the workspace/executor pair.
using SmlaMetadataQuery = int (*)(const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  const ascend::aclTensor *, const ascend::aclTensor *, const ascend::aclTensor *,
                                  int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                  int64_t, int64_t, int64_t, int64_t, int64_t, char *, char *, bool, bool,
                                  ascend::aclTensor *, uint64_t *, ascend::aclOpExecutor **);

SmlaMetadataQuery SmlaMetadataQueryFunc() {
  static const auto query =
    reinterpret_cast<SmlaMetadataQuery>(ascend::GetOpApiFunc("aclnnSparseFlashMlaMetadataGetWorkspaceSize"));
  if (query == nullptr) {
    MS_LOG(EXCEPTION) << "aclnnSparseFlashMlaMetadataGetWorkspaceSize is unavailable. Install a CANN release whose "
                         "built-in opapi library exports SparseFlashMlaMetadata; the Python wrapping wheel alone "
                         "does not supply this kernel.";
  }
  return query;
}

// Scalar block of the planner call, shared verbatim by the runner and the capacity handshake.
struct SmlaMetadataScalars {
  int64_t num_heads_q{0};
  int64_t num_heads_kv{0};
  int64_t head_dim{0};
  int64_t batch_size{0};
  int64_t max_seqlen_q{0};
  int64_t max_seqlen_ori_kv{0};
  int64_t max_seqlen_cmp_kv{0};
  int64_t ori_topk{0};
  int64_t cmp_topk{0};
  int64_t cmp_ratio{0};
  int64_t ori_mask_mode{0};
  int64_t cmp_mask_mode{0};
  int64_t ori_win_left{0};
  int64_t ori_win_right{0};
  std::string layout_q;
  std::string layout_kv;
  bool has_ori_kv{false};
  bool has_cmp_kv{false};
};

// One host-side probe with a candidate-sized output descriptor: returns the aclnn status (0 =
// accepted). The probe output descriptor borrows a tiny device buffer allocated with aclrtMalloc
// for the duration of the query -- aclCreateTensor only needs a non-null data pointer for tiling,
// the size validation reads host-side shape metadata only, and the kernel never launches, so no
// memory is touched and a rejected candidate is a plain non-zero status with no exception. An
// accepted probe hands the caller a small aclOpExecutor that is intentionally abandoned: at most
// one probe is accepted per process (per SoC) because the winning capacity is cached, and CANN
// 9.3 exposes no executor destructor. The self-owned runtime buffer replaces the earlier scheme
// of borrowing a user input's pointer: a pure-scalar planner call has no defined input tensor to
// borrow, and keeping users' buffers out of the probe path avoids any dependence on their
// lifetime. Mirrors the upstream bridge's fallback to the current NPU when no input names one.
int SmlaMetadataProbeCapacity(const SmlaMetadataScalars &s, const std::vector<ms::Tensor> &inputs,
                              int64_t capacity) {
  (void)inputs;  // kept for call-site compatibility; the probe no longer borrows user pointers
  static const auto create =
    reinterpret_cast<ascend::_aclCreateTensor>(ascend::GetOpApiFunc("aclCreateTensor"));
  MS_EXCEPTION_IF_NULL(create);
  void *scratch = nullptr;
  if (aclrtMalloc(&scratch, 64, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS || scratch == nullptr) {
    MS_LOG(EXCEPTION) << "sparse_flash_mla_metadata: the capacity probe could not allocate its device "
                         "scratch buffer; is an Ascend device attached to the current context?";
  }
  std::vector<std::shared_ptr<ascend::aclTensor>> descriptors;
  descriptors.reserve(kRoleCount + 1);
  (void)std::transform(inputs.cbegin(), inputs.cend(), std::back_inserter(descriptors), SmlaMetaTensor);
  int64_t out_shape[1] = {capacity};
  int64_t out_strides[1] = {1};
  const auto out_dtype = ascend::AclConverter::ConvertType(ms::TypeId::kNumberTypeInt32);
  auto *out_descriptor = create(out_shape, 1, out_dtype, out_strides, 0, ACL_FORMAT_ND, out_shape, 1, scratch);
  MS_EXCEPTION_IF_NULL(out_descriptor);
  descriptors.emplace_back(out_descriptor, [](ascend::aclTensor *value) { ascend::Release(value); });
  uint64_t workspace_size = 0;
  ascend::aclOpExecutor *executor = nullptr;
  // char* is non-const in the ABI; the strings outlive this call.
  char *layout_q_ptr = const_cast<char *>(s.layout_q.c_str());
  char *layout_kv_ptr = const_cast<char *>(s.layout_kv.c_str());
  const int status = SmlaMetadataQueryFunc()(
    descriptors[0].get(), descriptors[1].get(), descriptors[2].get(), descriptors[3].get(), descriptors[4].get(),
    descriptors[5].get(), descriptors[6].get(), descriptors[7].get(), descriptors[8].get(), s.num_heads_q,
    s.num_heads_kv, s.head_dim, s.batch_size, s.max_seqlen_q, s.max_seqlen_ori_kv, s.max_seqlen_cmp_kv, s.ori_topk,
    s.cmp_topk, s.cmp_ratio, s.ori_mask_mode, s.cmp_mask_mode, s.ori_win_left, s.ori_win_right, layout_q_ptr,
    layout_kv_ptr, s.has_ori_kv, s.has_cmp_kv, descriptors[kRoleCount].get(), &workspace_size, &executor);
  // The query is synchronous host-side validation: the descriptors are released by their shared_ptr
  // destructors above and the scratch buffer is freed before returning the status.
  (void)aclrtFree(scratch);
  return status;
}

// Kernel-required metadata capacity, self-certified once per process: probe candidate sizes
// against the kernel's own validation and keep the first accepted one. Candidates: the
// per-thread formula hint first (exact when the runtime exposes full counts), then every
// kMetadataAlign multiple up to kMetadataCapBound. Whatever size resolution the kernel used,
// the smallest accepted 1024-aligned candidate is the required capacity itself.
int64_t ResolveSmlaMetadataCapacity(const SmlaMetadataScalars &s, const std::vector<ms::Tensor> &inputs) {
  std::vector<int64_t> candidates;
  const int64_t hint = SmlaMetadataCapacityHint();
  if (hint > 0) {
    candidates.push_back(hint);
  }
  for (int64_t cap = kMetadataAlign; cap <= kMetadataCapBound; cap += kMetadataAlign) {
    if (cap != hint) {
      candidates.push_back(cap);
    }
  }
  std::string per_candidate;
  int first_status = 0;
  for (const int64_t cap : candidates) {
    const int status = SmlaMetadataProbeCapacity(s, inputs, cap);
    if (status == 0) {
      g_smla_metadata_capacity.store(cap, std::memory_order_release);
      return cap;
    }
    if (first_status == 0) {
      first_status = status;
    }
    per_candidate += " [" + std::to_string(cap) + " -> " + std::to_string(status) + "]";
  }
  // Preserve the raw per-candidate statuses: layout/argument validation errors fail every
  // candidate and must surface verbatim instead of being reduced to the first status code.
  MS_LOG(EXCEPTION) << "sparse_flash_mla_metadata: no metadata capacity up to " << kMetadataCapBound
                    << " was accepted by aclnnSparseFlashMlaMetadataGetWorkspaceSize. Raw per-candidate "
                       "statuses (capacity -> status):"
                    << per_candidate << "; the installed kernel rejects every 1024-aligned candidate -- if a "
                    << "layout/argument validation error repeats across all candidates, it is the real "
                    << "rejection and not a capacity problem.";
}

class SmlaMetadataRunner final : public ms::pynative::PyboostRunner {
 public:
  explicit SmlaMetadataRunner(SmlaMetadataScalars scalars)
      : PyboostRunner("SparseFlashMlaMetadata"), scalars_(std::move(scalars)) {}

  size_t CalcWorkspace() override {
    // Descriptors in ACLNN role order, keeping the device addresses of every provided optional.
    tensors_.reserve(kRoleCount + outputs().size());
    (void)std::transform(inputs().cbegin(), inputs().cend(), std::back_inserter(tensors_), SmlaMetaTensor);
    (void)std::transform(outputs().cbegin(), outputs().cend(), std::back_inserter(tensors_), SmlaMetaTensor);
    const auto &t = tensors_;
    // char* is non-const in the ABI; the strings are runner members and outlive this call.
    char *layout_q_ptr = const_cast<char *>(scalars_.layout_q.c_str());
    char *layout_kv_ptr = const_cast<char *>(scalars_.layout_kv.c_str());
    auto status = SmlaMetadataQueryFunc()(
      t[0].get(), t[1].get(), t[2].get(), t[3].get(), t[4].get(), t[5].get(), t[6].get(), t[7].get(), t[8].get(),
      scalars_.num_heads_q, scalars_.num_heads_kv, scalars_.head_dim, scalars_.batch_size, scalars_.max_seqlen_q,
      scalars_.max_seqlen_ori_kv, scalars_.max_seqlen_cmp_kv, scalars_.ori_topk, scalars_.cmp_topk, scalars_.cmp_ratio,
      scalars_.ori_mask_mode, scalars_.cmp_mask_mode, scalars_.ori_win_left, scalars_.ori_win_right, layout_q_ptr,
      layout_kv_ptr, scalars_.has_ori_kv, scalars_.has_cmp_kv, t[9].get(), &workspace_size_, &executor_);
    if (status != 0) {
      MS_LOG(EXCEPTION) << "aclnnSparseFlashMlaMetadataGetWorkspaceSize failed: " << status;
    }
    return workspace_size_;
  }

  void LaunchKernel() override {
    const std::string api = "aclnnSparseFlashMlaMetadata";
    const std::function<void()> release = nullptr;
    RUN_OP_API_ASYNC(api, workspace_ptr(), workspace_size_, executor_, stream(), release);
  }

 private:
  SmlaMetadataScalars scalars_;
  // PyboostRunner retains this runner until LaunchKernel has submitted the op.
  std::vector<std::shared_ptr<ascend::aclTensor>> tensors_;
  uint64_t workspace_size_{0};
  ascend::aclOpExecutor *executor_{nullptr};
};

ms::Tensor SparseFlashMlaMetadata(
  const std::optional<ms::Tensor> &cu_seqlens_q, const std::optional<ms::Tensor> &cu_seqlens_ori_kv,
  const std::optional<ms::Tensor> &cu_seqlens_cmp_kv, const std::optional<ms::Tensor> &seqused_q,
  const std::optional<ms::Tensor> &seqused_ori_kv, const std::optional<ms::Tensor> &seqused_cmp_kv,
  const std::optional<ms::Tensor> &cmp_residual_kv, const std::optional<ms::Tensor> &ori_topk_length,
  const std::optional<ms::Tensor> &cmp_topk_length, int64_t num_heads_q, int64_t num_heads_kv, int64_t head_dim,
  int64_t batch_size, int64_t max_seqlen_q, int64_t max_seqlen_ori_kv, int64_t max_seqlen_cmp_kv, int64_t ori_topk,
  int64_t cmp_topk, int64_t cmp_ratio, int64_t ori_mask_mode, int64_t cmp_mask_mode, int64_t ori_win_left,
  int64_t ori_win_right, const std::string &layout_q, const std::string &layout_kv, bool has_ori_kv,
  bool has_cmp_kv) {
  const SmlaMetadataScalars scalars{num_heads_q,  num_heads_kv,        head_dim,          batch_size,
                                    max_seqlen_q, max_seqlen_ori_kv,   max_seqlen_cmp_kv, ori_topk,
                                    cmp_topk,     cmp_ratio,           ori_mask_mode,     cmp_mask_mode,
                                    ori_win_left, ori_win_right,       layout_q,          layout_kv,
                                    has_ori_kv,   has_cmp_kv};
  // PyboostRunner::Run takes a flat input vector; unsupplied optionals stay undefined and become
  // nullptr ACLNN descriptors in CalcWorkspace.
  const std::vector<ms::Tensor> inputs = {cu_seqlens_q.value_or(ms::Tensor()), cu_seqlens_ori_kv.value_or(ms::Tensor()),
                                          cu_seqlens_cmp_kv.value_or(ms::Tensor()), seqused_q.value_or(ms::Tensor()),
                                          seqused_ori_kv.value_or(ms::Tensor()), seqused_cmp_kv.value_or(ms::Tensor()),
                                          cmp_residual_kv.value_or(ms::Tensor()), ori_topk_length.value_or(ms::Tensor()),
                                          cmp_topk_length.value_or(ms::Tensor())};
  int64_t capacity = g_smla_metadata_capacity.load(std::memory_order_acquire);
  if (capacity <= 0) {
    capacity = ResolveSmlaMetadataCapacity(scalars, inputs);
  }
  auto metadata = ms::Tensor(ms::TypeId::kNumberTypeInt32, ShapeVector{capacity});
  auto runner = std::make_shared<SmlaMetadataRunner>(scalars);
  runner->Run(inputs, {metadata});
  return metadata;
}

auto PyboostSparseFlashMlaMetadata(
  const std::optional<ms::Tensor> &cu_seqlens_q, const std::optional<ms::Tensor> &cu_seqlens_ori_kv,
  const std::optional<ms::Tensor> &cu_seqlens_cmp_kv, const std::optional<ms::Tensor> &seqused_q,
  const std::optional<ms::Tensor> &seqused_ori_kv, const std::optional<ms::Tensor> &seqused_cmp_kv,
  const std::optional<ms::Tensor> &cmp_residual_kv, const std::optional<ms::Tensor> &ori_topk_length,
  const std::optional<ms::Tensor> &cmp_topk_length, int64_t num_heads_q, int64_t num_heads_kv, int64_t head_dim,
  int64_t batch_size, int64_t max_seqlen_q, int64_t max_seqlen_ori_kv, int64_t max_seqlen_cmp_kv, int64_t ori_topk,
  int64_t cmp_topk, int64_t cmp_ratio, int64_t ori_mask_mode, int64_t cmp_mask_mode, int64_t ori_win_left,
  int64_t ori_win_right, const std::string &layout_q, const std::string &layout_kv, bool has_ori_kv,
  bool has_cmp_kv) {
  return ms::pynative::PyboostRunner::Call<1>(
    SparseFlashMlaMetadata, cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv,
    seqused_cmp_kv, cmp_residual_kv, ori_topk_length, cmp_topk_length, num_heads_q, num_heads_kv, head_dim, batch_size,
    max_seqlen_q, max_seqlen_ori_kv, max_seqlen_cmp_kv, ori_topk, cmp_topk, cmp_ratio, ori_mask_mode, cmp_mask_mode,
    ori_win_left, ori_win_right, layout_q, layout_kv, has_ori_kv, has_cmp_kv);
}
}  // namespace

namespace mindspore::msa::cann_ops_transformer {
void RegisterSparseFlashMlaMetadata(pybind11::module_ &module) {
  module.def("sparse_flash_mla_metadata", &PyboostSparseFlashMlaMetadata, pybind11::arg("cu_seqlens_q"),
             pybind11::arg("cu_seqlens_ori_kv"), pybind11::arg("cu_seqlens_cmp_kv"), pybind11::arg("seqused_q"),
             pybind11::arg("seqused_ori_kv"), pybind11::arg("seqused_cmp_kv"), pybind11::arg("cmp_residual_kv"),
             pybind11::arg("ori_topk_length"), pybind11::arg("cmp_topk_length"), pybind11::arg("num_heads_q"),
             pybind11::arg("num_heads_kv"), pybind11::arg("head_dim"), pybind11::arg("batch_size"),
             pybind11::arg("max_seqlen_q"), pybind11::arg("max_seqlen_ori_kv"), pybind11::arg("max_seqlen_cmp_kv"),
             pybind11::arg("ori_topk"), pybind11::arg("cmp_topk"), pybind11::arg("cmp_ratio"),
             pybind11::arg("ori_mask_mode"), pybind11::arg("cmp_mask_mode"), pybind11::arg("ori_win_left"),
             pybind11::arg("ori_win_right"), pybind11::arg("layout_q"), pybind11::arg("layout_kv"),
             pybind11::arg("has_ori_kv"), pybind11::arg("has_cmp_kv"));
}
}  // namespace mindspore::msa::cann_ops_transformer
