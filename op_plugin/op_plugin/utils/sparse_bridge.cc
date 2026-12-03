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

#include "utils/sparse_bridge_v1.h"
#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
using Desc = MsSparseTensorV1;
using Arg = MsSparseArgV1;
const std::unordered_map<std::string, at::ScalarType> kTypes{{"bool", at::kBool},
                                                             {"uint8", at::kByte},
                                                             {"int8", at::kChar},
                                                             {"int16", at::kShort},
                                                             {"int32", at::kInt},
                                                             {"int64", at::kLong},
                                                             {"float16", at::kHalf},
                                                             {"float32", at::kFloat},
                                                             {"float64", at::kDouble},
                                                             {"bfloat16", at::kBFloat16},
                                                             {"complex64", at::kComplexFloat},
                                                             {"complex128", at::kComplexDouble}};

at::ScalarType Dtype(const char *name) {
  TORCH_CHECK(name != nullptr, "Missing sparse bridge dtype");
  auto it = kTypes.find(name);
  TORCH_CHECK(it != kTypes.end(), "Unsupported sparse bridge dtype: ", name);
  return it->second;
}
const char *DtypeName(at::ScalarType dtype) {
  for (const auto &item : kTypes)
    if (item.second == dtype) return item.first.c_str();
  TORCH_CHECK(false, "Unsupported sparse bridge result dtype");
}
void CheckDesc(const Desc &d) {
  TORCH_CHECK(d.version == MS_SPARSE_BRIDGE_VERSION && d.struct_size >= sizeof(Desc), "Sparse ABI mismatch");
  TORCH_CHECK(d.ndim <= 64 && (d.ndim == 0 || d.shape != nullptr), "Invalid sparse bridge rank");
  for (uint64_t i = 0; i < d.ndim; ++i) TORCH_CHECK(d.shape[i] >= 0, "Negative concrete shape");
}
at::Tensor WrapDense(const Desc &d) {
  CheckDesc(d);
  TORCH_CHECK(d.layout == 0, "Sparse components must be strided");
  auto dtype = Dtype(d.dtype);
  const auto itemsize = c10::elementSize(dtype);
  bool empty = false;
  uint64_t last = d.storage_offset;
  uint64_t contiguous_stride = 1;
  for (uint64_t i = d.ndim; i > 0; --i) {
    const uint64_t index = i - 1;
    const auto dim = static_cast<uint64_t>(d.shape[index]);
    empty |= dim == 0;
    TORCH_CHECK(d.strides == nullptr || d.strides[index] >= 0, "Negative strides are unsupported");
    const auto stride = d.strides == nullptr ? contiguous_stride : static_cast<uint64_t>(d.strides[index]);
    if (dim > 0) {
      TORCH_CHECK(stride == 0 || dim - 1 <= (UINT64_MAX - last) / stride, "Storage span overflow");
      last += (dim - 1) * stride;
    }
    TORCH_CHECK(dim == 0 || contiguous_stride <= UINT64_MAX / dim, "Shape overflow");
    contiguous_stride *= dim;
  }
  TORCH_CHECK(empty || (d.data != nullptr && last < d.capacity_bytes / itemsize), "Buffer capacity is too small");
  TORCH_CHECK(d.storage_offset <= d.capacity_bytes / itemsize, "Storage offset exceeds capacity");
  // from_blob accepts an empty tensor with a stable sentinel pointer.
  static uint64_t empty_storage = 0;
  auto *base = d.data == nullptr ? reinterpret_cast<char *>(&empty_storage) : static_cast<char *>(d.data);
  void *ptr = base + d.storage_offset * itemsize;
  auto sizes = at::IntArrayRef(d.shape, d.ndim);
  auto options = at::TensorOptions().dtype(dtype).device(at::kCPU);
  if (d.strides != nullptr) return at::from_blob(ptr, sizes, at::IntArrayRef(d.strides, d.ndim), options);
  return at::from_blob(ptr, sizes, options);
}
at::Tensor Wrap(const Desc &d) {
  CheckDesc(d);
  if (d.layout == 0) return WrapDense(d);
  TORCH_CHECK(d.components != nullptr, "Missing sparse components");
  auto sizes = at::IntArrayRef(d.shape, d.ndim);
  if (d.layout == 1) {
    TORCH_CHECK(d.component_count == 2, "COO needs two components");
    auto indices = WrapDense(d.components[0]);
    auto values = WrapDense(d.components[1]);
    TORCH_CHECK(values.scalar_type() == Dtype(d.dtype), "Values dtype mismatch");
    auto out = at::sparse_coo_tensor(indices, values, sizes, values.options().layout(at::kSparse));
    out._coalesced_(d.coalesced != 0);
    return out;
  }
  TORCH_CHECK(d.layout == 2 && d.component_count == 3 && d.ndim == 2, "Only two-dimensional CSR is supported");
  auto values = WrapDense(d.components[2]);
  TORCH_CHECK(values.scalar_type() == Dtype(d.dtype), "Values dtype mismatch");
  return at::sparse_csr_tensor(WrapDense(d.components[0]), WrapDense(d.components[1]), values, sizes,
                               values.options().layout(at::kSparseCsr));
}
const std::unordered_map<std::string, size_t> kOps{{"SparseToDenseGrad", 3},
                                                   {"SparseConvertGrad", 2},
                                                   {"SparseCoalesce", 1},
                                                   {"SparseToDense", 2},
                                                   {"SparseToCoo", 2},
                                                   {"SparseToCsr", 1},
                                                   {"SparseMask", 2},
                                                   {"SparseGatherValues", 2},
                                                   {"SparseMaskGrad", 3},
                                                   {"SparseValuesGrad", 2},
                                                   {"SparseResize", 5},
                                                   {"SparseZero", 1},
                                                   {"SparseCopy", 2},
                                                   {"SparseTranspose", 3},
                                                   {"SparseValidate", 2},
                                                   {"Neg", 1},
                                                   {"Clone", 1},
                                                   {"Cast", 2},
                                                   {"Add", 2},
                                                   {"AddExt", 3},
                                                   {"InplaceAddExt", 3},
                                                   {"Mul", 2},
                                                   {"Muls", 2},
                                                   {"MulScalar", 2},
                                                   {"ZerosLike", 1},
                                                   {"ZerosLikeExt", 2}};

at::Scalar Scalar(const Arg &arg) {
  TORCH_CHECK(arg.kind == 2 || arg.kind == 3, "Expected scalar argument");
  return arg.kind == 2 ? at::Scalar(arg.integer) : at::Scalar(arg.real);
}
std::pair<uintptr_t, uintptr_t> StorageSpan(const Desc &desc) {
  const auto element_size = c10::elementSize(Dtype(desc.dtype));
  uint64_t span = 1;
  uint64_t stride = 1;
  for (uint64_t i = desc.ndim; i > 0; --i) {
    if (desc.shape[i - 1] == 0) return {0, 0};
    auto step = desc.strides == nullptr ? stride : static_cast<uint64_t>(desc.strides[i - 1]);
    span += (static_cast<uint64_t>(desc.shape[i - 1]) - 1) * step;
    stride *= static_cast<uint64_t>(desc.shape[i - 1]);
  }
  auto begin = reinterpret_cast<uintptr_t>(desc.data) + desc.storage_offset * element_size;
  TORCH_CHECK(span <= (UINTPTR_MAX - begin) / element_size, "Storage span overflows address range");
  return {begin, begin + span * element_size};
}
void CheckUpdateOverlap(const Desc &dense, const Desc &sparse) {
  auto destination = StorageSpan(dense);
  for (uint64_t i = 0; i < sparse.component_count; ++i) {
    auto component = StorageSpan(sparse.components[i]);
    TORCH_CHECK(destination.first >= component.second || component.first >= destination.second,
                "Sparse add_ does not support overlapping destination and component storage");
  }
}

at::Tensor Execute(const std::string &op, const Arg *args, uint64_t count) {
  auto entry = kOps.find(op);
  TORCH_CHECK(entry != kOps.end() && entry->second == count, "Unsupported sparse operation/signature: ", op);
  auto t = [&](size_t i) {
    TORCH_CHECK(args[i].kind == 1 && args[i].tensor != nullptr, "Expected Tensor");
    return Wrap(*args[i].tensor);
  };
  auto n = [&](size_t i) {
    TORCH_CHECK(args[i].kind == 2, "Expected integer/bool");
    return args[i].integer;
  };
  auto a = t(0);
  if (op == "SparseValidate") {
    if (n(1)) {
      if (a.is_sparse())
        at::_validate_sparse_coo_tensor_args(a._indices(), a._values(), a.sizes(), a.is_coalesced());
      else
        at::_validate_sparse_csr_tensor_args(a.crow_indices(), a.col_indices(), a.values(), a.sizes());
    }
    return a;
  }
  if (op == "SparseToDenseGrad") return at::to_dense_backward(a, t(1), n(2) != 0);
  if (op == "SparseConvertGrad") {
    auto input = t(1);
    if (input.layout() == at::kStrided) return a.to_dense();
    if (input.is_sparse()) return a.to_sparse(input.sparse_dim());
    return a.to_sparse_csr();
  }
  if (op == "SparseCoalesce") return a.coalesce();
  if (op == "SparseToDense") return a.to_dense(std::nullopt, n(1) != 0);
  if (op == "SparseToCoo") return a.to_sparse(n(1));
  if (op == "SparseToCsr") return a.to_sparse_csr();
  if (op == "SparseMask") return a.sparse_mask(t(1));
  if (op == "SparseGatherValues") {
    auto pattern = t(1);
    // Projection preserves the original component order, including repeated indices.
    if (pattern.is_sparse()) {
      auto projected = (a.is_sparse() ? a.coalesce() : a).sparse_mask(pattern);
      return projected._values();
    }
    return a.sparse_mask(pattern).values();
  }
  if (op == "SparseValuesGrad") {
    auto pattern = t(1);
    if (pattern.is_sparse()) {
      auto out = at::sparse_coo_tensor(pattern._indices(), a, pattern.sizes(), a.options().layout(at::kSparse));
      out._coalesced_(pattern.is_coalesced());
      return out;
    }
    return at::sparse_csr_tensor(pattern.crow_indices(), pattern.col_indices(), a, pattern.sizes(),
                                 a.options().layout(at::kSparseCsr));
  }
  if (op == "SparseMaskGrad") {
    auto self = t(1);
    auto mask = t(2);
    auto gradient = a.is_sparse() ? a._sparse_mask_projection(mask, true) : a.sparse_mask(mask);
    return self.layout() == at::kStrided ? gradient.to_dense() : gradient;
  }
  if (op == "SparseResize") {
    TORCH_CHECK(a.is_sparse() && args[1].kind == 4, "resize requires COO and a shape");
    auto result = a.clone();
    auto size = at::IntArrayRef(args[1].integers, args[1].count);
    if (n(4))
      result.sparse_resize_and_clear_(size, n(2), n(3));
    else
      result.sparse_resize_(size, n(2), n(3));
    return result;
  }
  if (op == "SparseZero") {
    auto out = a.clone();
    out.zero_();
    return out;
  }
  if (op == "SparseCopy") {
    auto b = t(1);
    TORCH_CHECK(a.layout() == b.layout(), "copy_ requires the same sparse layout");
    auto out = a.clone();
    out.copy_(b);
    return out;
  }
  if (op == "SparseTranspose") return a.transpose(n(1), n(2));
  if (op == "Neg") return at::neg(a);
  if (op == "Clone") return a.clone();
  if (op == "Cast") {
    TORCH_CHECK(args[1].kind == 5, "Expected dtype");
    return a.to(Dtype(args[1].text));
  }
  if (op == "ZerosLike") return at::zeros_like(a);
  if (op == "ZerosLikeExt") {
    auto options = a.options();
    if (args[1].kind != 0) {
      TORCH_CHECK(args[1].kind == 5, "Expected dtype");
      options = options.dtype(Dtype(args[1].text));
    }
    return at::zeros_like(a, options);
  }
  if (op == "Add" || op == "AddExt" || op == "InplaceAddExt") {
    auto b = t(1);
    TORCH_CHECK(a.sizes() == b.sizes(), "Sparse addition does not support broadcasting");
    auto alpha = count == 3 ? Scalar(args[2]) : at::Scalar(1);
    if (op == "InplaceAddExt") {
      TORCH_CHECK(a.layout() == at::kStrided && b.is_sparse(), "add_ currently requires Dense self and COO other");
      CheckUpdateOverlap(*args[0].tensor, *args[1].tensor);
      a.add_(b, alpha);
      return a;
    }
    if (op == "Add" && a.is_sparse_csr() && b.is_sparse_csr()) {
      // ARM CPU libtorch may not contain MKL's CSR addition. Compose sparse
      // kernels explicitly; never materialize a dense intermediate or retry errors.
      auto result = at::add(a.to_sparse(), b.to_sparse()).coalesce().to_sparse_csr();
      auto index_type =
        a.crow_indices().scalar_type() == b.crow_indices().scalar_type() ? a.crow_indices().scalar_type() : at::kLong;
      return at::sparse_csr_tensor(result.crow_indices().to(index_type), result.col_indices().to(index_type),
                                   result.values(), result.sizes(), result.options());
    }
    if (op == "Add" && a.layout() != at::kStrided && b.layout() == at::kStrided) return at::add(b, a);
    return at::add(a, b, alpha);
  }
  if (op == "Mul") return at::mul(a, t(1));
  if (op == "Muls" || op == "MulScalar") return at::mul(a, Scalar(args[1]));
  TORCH_CHECK(false, "Unsupported sparse operation: ", op);
}

struct Result {
  at::Tensor tensor;
  std::vector<at::Tensor> components;
  std::vector<Desc> descs;
  Desc desc{};
  explicit Result(at::Tensor value) : tensor(std::move(value)) {
    if (tensor.is_sparse())
      components = {tensor._indices().contiguous(), tensor._values().contiguous()};
    else if (tensor.is_sparse_csr())
      components = {tensor.crow_indices().contiguous(), tensor.col_indices().contiguous(),
                    tensor.values().contiguous()};
    else {
      TORCH_CHECK(tensor.layout() == at::kStrided, "Unsupported result layout");
      tensor = tensor.contiguous();
    }
    for (const auto &component : components) descs.push_back(DescribeDense(component));
    desc = DescribeDense(tensor, !components.empty());
    desc.components = descs.data();
    desc.component_count = descs.size();
    desc.layout = tensor.is_sparse() ? 1 : (tensor.is_sparse_csr() ? 2 : 0);
    desc.coalesced = tensor.is_sparse() && tensor.is_coalesced();
  }
  static Desc DescribeDense(const at::Tensor &value, bool sparse = false) {
    Desc d{};
    d.version = MS_SPARSE_BRIDGE_VERSION;
    d.struct_size = sizeof(Desc);
    d.dtype = DtypeName(value.scalar_type());
    d.shape = value.sizes().data();
    d.ndim = value.dim();
    if (!sparse) {
      d.data = value.data_ptr();
      d.capacity_bytes = value.nbytes();
      d.strides = value.strides().data();
    }
    return d;
  }
};
void Error(char *dest, uint64_t size, const char *message) {
  if (dest != nullptr && size != 0) {
    const auto n = std::min<uint64_t>(size - 1, std::strlen(message));
    std::memcpy(dest, message, n);
    dest[n] = '\0';
  }
}
template <class F>
int Boundary(char *error, uint64_t size, F &&fn) {
  try {
    at::NoGradGuard guard;
    fn();
    return 0;
  } catch (const std::exception &e) {
    Error(error, size, e.what());
    return -1;
  } catch (...) {
    Error(error, size, "Unknown sparse plugin error");
    return -1;
  }
}
int Supports(const char *op) { return op != nullptr && kOps.count(op) != 0; }
int Run(const char *op, const Arg *args, uint64_t count, void **result, char *error, uint64_t size) {
  if (result != nullptr) *result = nullptr;
  return Boundary(error, size, [&] {
    TORCH_CHECK(op != nullptr && args != nullptr && result != nullptr, "Null sparse ABI argument");
    *result = new Result(Execute(op, args, count));
  });
}
int Describe(void *result, Desc *desc, char *error, uint64_t size) {
  return Boundary(error, size, [&] {
    TORCH_CHECK(result != nullptr && desc != nullptr && desc->version == MS_SPARSE_BRIDGE_VERSION &&
                  desc->struct_size >= sizeof(Desc),
                "Invalid result descriptor");
    *desc = static_cast<Result *>(result)->desc;
  });
}
void CopyDense(const at::Tensor &source, const Desc &dest) {
  auto output = WrapDense(dest);
  TORCH_CHECK(source.sizes() == output.sizes() && source.scalar_type() == output.scalar_type(),
              "Result copy shape/dtype mismatch");
  output.copy_(source);
}
int Copy(void *result, const Desc *dest, char *error, uint64_t size) {
  return Boundary(error, size, [&] {
    TORCH_CHECK(result != nullptr && dest != nullptr, "Null result copy argument");
    CheckDesc(*dest);
    auto &r = *static_cast<Result *>(result);
    TORCH_CHECK(dest->layout == r.desc.layout && dest->component_count == r.components.size(),
                "Result layout mismatch");
    if (r.components.empty())
      CopyDense(r.tensor, *dest);
    else {
      TORCH_CHECK(dest->components != nullptr, "Missing result components");
      for (size_t i = 0; i < r.components.size(); ++i) CopyDense(r.components[i], dest->components[i]);
    }
  });
}
void Release(void *result) { delete static_cast<Result *>(result); }
const MsSparseBridgeV1 kBridge{
  MS_SPARSE_BRIDGE_VERSION, sizeof(MsSparseBridgeV1), Supports, Run, Describe, Copy, Release};
}  // namespace
extern "C" {
#if defined(_WIN32)
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
const MsSparseBridgeV1 *
OpPluginGetSparseBridgeV1() {
  return &kBridge;
}
}
