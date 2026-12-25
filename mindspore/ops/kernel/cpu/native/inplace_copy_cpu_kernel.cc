/**
 * Copyright 2025 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at.
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernel/cpu/native/inplace_copy_cpu_kernel.h"

#include <algorithm>
#include <array>
#include <complex>
#include <functional>
#include <type_traits>

#include "infer/ops_func_impl/inplace_copy.h"
#include "kernel/cpu/utils/cpu_utils.h"
#include "utils/shape_utils.h"
#include "view/broadcast_to_strides_calc.h"
#include "view/view_strides_calculator.h"

namespace mindspore {
namespace kernel {
namespace inplace_copy_cpu {
namespace {
constexpr size_t kGrainSize = 32768;

struct CopyAxis {
  size_t size;
  size_t dst_stride;
  size_t src_stride;
};

ShapeVector GetCopyStrides(const KernelTensor *tensor, const ShapeVector &shape) {
  const auto &input_shape = tensor->GetShapeVector();
  const auto &storage = tensor->tensor_storage_info();
  auto strides = storage == nullptr ? ops::GetOriStrides(input_shape) : storage->strides;
  if (input_shape != shape) {
    // Broadcast dimensions reuse the same source element (stride zero).
    return ops::BroadCastToStrideCalc(input_shape, strides, storage, shape).front()->strides;
  }
  return strides;
}

std::vector<CopyAxis> BuildCopyAxes(const KernelTensor *dst, const KernelTensor *src) {
  const auto &shape = dst->GetShapeVector();
  const auto dst_strides = GetCopyStrides(dst, shape);
  const auto src_strides = GetCopyStrides(src, shape);
  std::vector<CopyAxis> axes;
  axes.reserve(shape.size());
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] > 1) {
      axes.push_back({LongToSize(shape[i]), LongToSize(dst_strides[i]), LongToSize(src_strides[i])});
    }
  }
  // Traverse the destination's fastest dimension first. Merge axes only when both layouts agree.
  std::sort(axes.begin(), axes.end(), [](const CopyAxis &a, const CopyAxis &b) { return a.dst_stride < b.dst_stride; });
  size_t merged = 0;
  for (const auto &axis : axes) {
    if (merged != 0) {
      auto &inner = axes[merged - 1];
      if (axis.dst_stride == inner.size * inner.dst_stride && axis.src_stride == inner.size * inner.src_stride) {
        inner.size *= axis.size;
        continue;
      }
    }
    axes[merged++] = axis;
  }
  axes.resize(merged);
  return axes;
}

template <typename T>
T *GetCopyData(const KernelTensor *tensor) {
  auto *data = static_cast<T *>(tensor->device_ptr());
  MS_EXCEPTION_IF_NULL(data);
  const auto &storage = tensor->tensor_storage_info();
  const size_t capacity = tensor->size() / sizeof(T);
  if (storage == nullptr) {
    MS_EXCEPTION_IF_CHECK_FAIL(SizeOf(tensor->GetShapeVector()) <= capacity, "InplaceCopy exceeds tensor storage.");
    return data;
  }

  // Validate the last reachable element, including holes in a strided view.
  const auto &shape = tensor->GetShapeVector();
  MS_EXCEPTION_IF_CHECK_FAIL(shape.size() == storage->strides.size(), "InplaceCopy requires one stride per dimension.");
  size_t last = storage->storage_offset;
  MS_EXCEPTION_IF_CHECK_FAIL(last < capacity, "InplaceCopy storage offset is out of bounds.");
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] <= 1) {
      continue;
    }
    const size_t steps = LongToSize(shape[i] - 1);
    const size_t stride = LongToSize(storage->strides[i]);
    MS_EXCEPTION_IF_CHECK_FAIL(stride <= (capacity - 1 - last) / steps, "InplaceCopy view exceeds tensor storage.");
    last += steps * stride;
  }
  return data + storage->storage_offset;
}

// In stride order, each new dimension must step beyond the span of the inner ones.
// This also proves that a slice with holes can be split across workers.
bool HasDisjointWrites(const std::vector<CopyAxis> &axes) {
  size_t span = 1;
  for (const auto &axis : axes) {
    if (axis.dst_stride < span) {
      return false;
    }
    span += (axis.size - 1) * axis.dst_stride;
  }
  return true;
}

void LaunchCopy(const CTask &task, size_t count, bool parallel) {
  if (parallel && count > kGrainSize) {
    ParallelLaunch(task, count, kGrainSize);
  } else {
    task(0, count);
  }
}

using CopyLoop = std::function<void(size_t, size_t, const CopyAxis &)>;
void ForEachCopySpan(const std::vector<CopyAxis> &axes, size_t count, bool parallel, const CopyLoop &copy) {
  if (axes.size() <= 1) {
    const CopyAxis axis = axes.empty() ? CopyAxis{count, 1, 1} : axes.front();
    auto task = [&](size_t start, size_t end) {
      copy(start * axis.dst_stride, start * axis.src_stride, {end - start, axis.dst_stride, axis.src_stride});
    };
    LaunchCopy(task, count, parallel);
    return;
  }

  const auto &inner = axes.front();
  ShapeVector shape;
  std::array<ShapeVector, 2> strides;
  for (size_t i = axes.size() - 1; i > 0; --i) {
    shape.push_back(SizeToLong(axes[i].size));
    strides[0].push_back(SizeToLong(axes[i].dst_stride));
    strides[1].push_back(SizeToLong(axes[i].src_stride));
  }
  // Each worker can begin or end partway through the innermost span.
  auto task = [&](size_t start, size_t end) {
    BroadcastIterator iter(shape, strides);
    iter.SetPos(start / inner.size);
    size_t first = start % inner.size;
    while (start < end) {
      const auto length = std::min(inner.size - first, end - start);
      copy(iter.GetInputPosA() + first * inner.dst_stride, iter.GetInputPosB() + first * inner.src_stride,
           {length, inner.dst_stride, inner.src_stride});
      start += length;
      first = 0;
      iter.GenNextPos();
    }
  };
  LaunchCopy(task, count, parallel);
}

bool IsContiguous(const KernelTensor *tensor) {
  const auto &storage = tensor->tensor_storage_info();
  return storage == nullptr || storage->is_contiguous;
}

template <typename Dst, typename Src>
void CopyTensor(const KernelTensor *dst, const KernelTensor *src) {
  const auto &dst_shape = dst->GetShapeVector();
  const auto &src_shape = src->GetShapeVector();
  ops::CheckInplaceCopyShape(dst_shape, src_shape);
  const size_t count = SizeOf(dst_shape);
  if (count == 0) {
    return;
  }
  auto *out = GetCopyData<Dst>(dst);
  const auto *in = GetCopyData<Src>(src);
  if (dst_shape == src_shape && IsContiguous(dst) && IsContiguous(src)) {
    if constexpr (std::is_same_v<Dst, Src>) {
      if (out != in) {
        LaunchCopy([&](size_t start, size_t end) { std::copy_n(in + start, end - start, out + start); }, count, true);
      }
    } else {
      Cast(in, out, count);
    }
    return;
  }

  const auto axes = BuildCopyAxes(dst, src);
  // Dense partial overlaps are rejected before launch. For other aliases the
  // read and write order matters, so use scalar accesses on a single worker.
  const bool shared = dst->device_ptr() == src->device_ptr();
  const bool parallel = !shared && HasDisjointWrites(axes);
  ForEachCopySpan(axes, count, parallel, [out, in, shared](size_t dst_pos, size_t src_pos, const CopyAxis &axis) {
    if constexpr (std::is_same_v<Dst, Src>) {
      if (!shared && axis.dst_stride == 1 && axis.src_stride == 1) {
        std::copy_n(in + src_pos, axis.size, out + dst_pos);
        return;
      }
    }
    for (size_t i = 0; i < axis.size; ++i) {
      out[dst_pos + i * axis.dst_stride] = CastElement<Dst>(in[src_pos + i * axis.src_stride]);
    }
  });
}
}  // namespace

bool InplaceCopyCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &outputs) {
  return MatchKernelFunc(kernel_name_, inputs, outputs);
}

template <typename S, typename T>
bool InplaceCopyCpuKernelMod::LaunchKernel(const std::vector<kernel::KernelTensor *> &inputs,
                                           const std::vector<kernel::KernelTensor *> &,
                                           const std::vector<kernel::KernelTensor *> &outputs) {
  CopyTensor<S, T>(inputs[kIndex0], inputs[kIndex1]);
  if (outputs[kIndex0]->device_ptr() != inputs[kIndex0]->device_ptr()) {
    CopyTensor<S, S>(outputs[kIndex0], inputs[kIndex0]);
  }
  return true;
}

#define INPLACE_COPY_CPU_KERNEL_REG(SELF_DTYPE, VALUE_DTYPE, S, T) \
  {                                                                \
    KernelAttr()                                                   \
      .AddInputAttr(SELF_DTYPE)                                    \
      .AddInputAttr(VALUE_DTYPE)                                   \
      .AddInputAttr(kObjectTypeNumber, kNumberTypeBool)            \
      .AddOutputAttr(SELF_DTYPE)                                   \
      .AddOutInRef(0, 0),                                          \
    &InplaceCopyCpuKernelMod::LaunchKernel<S, T>,                  \
  }

#define INPLACE_COPY_CPU_KERNEL_REG_BY_SELF(SELF_DTYPE, S)                                 \
  INPLACE_COPY_CPU_KERNEL_REG(SELF_DTYPE, kNumberTypeBool, S, bool),                       \
    INPLACE_COPY_CPU_KERNEL_REG(SELF_DTYPE, kNumberTypeUInt8, S, uint8_t),                 \
    INPLACE_COPY_CPU_KERNEL_REG(SELF_DTYPE, kNumberTypeUInt16, S, uint16_t),               \
    INPLACE_COPY_CPU_KERNEL_REG(SELF_DTYPE, kNumberTypeUInt32, S, uint32_t),               \
    INPLACE_COPY_CPU_KERNEL_REG(SELF_DTYPE, kNumberTypeUInt64, S, uint64_t),               \
    INPLACE_COPY_CPU_KERNEL_REG(SELF_DTYPE, kNumberTypeInt8, S, int8_t),                   \
    INPLACE_COPY_CPU_KERNEL_REG(SELF_DTYPE, kNumberTypeInt16, S, int16_t),                 \
    INPLACE_COPY_CPU_KERNEL_REG(SELF_DTYPE, kNumberTypeInt32, S, int32_t),                 \
    INPLACE_COPY_CPU_KERNEL_REG(SELF_DTYPE, kNumberTypeInt64, S, int64_t),                 \
    INPLACE_COPY_CPU_KERNEL_REG(SELF_DTYPE, kNumberTypeFloat16, S, float16),               \
    INPLACE_COPY_CPU_KERNEL_REG(SELF_DTYPE, kNumberTypeBFloat16, S, bfloat16),             \
    INPLACE_COPY_CPU_KERNEL_REG(SELF_DTYPE, kNumberTypeFloat32, S, float),                 \
    INPLACE_COPY_CPU_KERNEL_REG(SELF_DTYPE, kNumberTypeFloat64, S, double),                \
    INPLACE_COPY_CPU_KERNEL_REG(SELF_DTYPE, kNumberTypeComplex64, S, std::complex<float>), \
    INPLACE_COPY_CPU_KERNEL_REG(SELF_DTYPE, kNumberTypeComplex128, S, std::complex<double>)

using KernelRunFunc = InplaceCopyCpuKernelMod::KernelRunFunc;
const std::vector<std::pair<KernelAttr, KernelRunFunc>> &InplaceCopyCpuKernelMod::GetFuncList() const {
  static const std::vector<std::pair<KernelAttr, KernelRunFunc>> func_list = {
    INPLACE_COPY_CPU_KERNEL_REG_BY_SELF(kNumberTypeBool, bool),
    INPLACE_COPY_CPU_KERNEL_REG_BY_SELF(kNumberTypeUInt8, uint8_t),
    INPLACE_COPY_CPU_KERNEL_REG_BY_SELF(kNumberTypeUInt16, uint16_t),
    INPLACE_COPY_CPU_KERNEL_REG_BY_SELF(kNumberTypeUInt32, uint32_t),
    INPLACE_COPY_CPU_KERNEL_REG_BY_SELF(kNumberTypeUInt64, uint64_t),
    INPLACE_COPY_CPU_KERNEL_REG_BY_SELF(kNumberTypeInt8, int8_t),
    INPLACE_COPY_CPU_KERNEL_REG_BY_SELF(kNumberTypeInt16, int16_t),
    INPLACE_COPY_CPU_KERNEL_REG_BY_SELF(kNumberTypeInt32, int32_t),
    INPLACE_COPY_CPU_KERNEL_REG_BY_SELF(kNumberTypeInt64, int64_t),
    INPLACE_COPY_CPU_KERNEL_REG_BY_SELF(kNumberTypeFloat16, float16),
    INPLACE_COPY_CPU_KERNEL_REG_BY_SELF(kNumberTypeBFloat16, bfloat16),
    INPLACE_COPY_CPU_KERNEL_REG_BY_SELF(kNumberTypeFloat32, float),
    INPLACE_COPY_CPU_KERNEL_REG_BY_SELF(kNumberTypeFloat64, double),
    INPLACE_COPY_CPU_KERNEL_REG_BY_SELF(kNumberTypeComplex64, std::complex<float>),
    INPLACE_COPY_CPU_KERNEL_REG_BY_SELF(kNumberTypeComplex128, std::complex<double>),
  };
  return func_list;
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, InplaceCopy, InplaceCopyCpuKernelMod);
}  // namespace inplace_copy_cpu
}  // namespace kernel
}  // namespace mindspore
