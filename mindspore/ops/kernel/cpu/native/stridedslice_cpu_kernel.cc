/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "kernel/cpu/native/stridedslice_cpu_kernel.h"
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <functional>
#include <algorithm>
#include <limits>
#include <unordered_map>
#include <vector>
#include <complex>
#include "include/utils/thread_pool.h"
#include "include/runtime/hardware_abstract/kernel_base/kernel_utils.h"
#include "kernel/cpu/nnacl/errorcode.h"

namespace mindspore {
namespace kernel {
namespace stridedslice_cpu {
namespace {
constexpr size_t kStridedSliceInputsNum = 9;
constexpr size_t kStridedSliceOutputsNum = 1;

using complex64 = std::complex<float>;
using complex128 = std::complex<double>;

// Non-empty slices require positive dimensions and representable element offsets.
int64_t SliceElementCount(ShapeVector::const_iterator first, ShapeVector::const_iterator last) {
  int64_t count = 1;
  for (; first != last; ++first) {
    if (*first <= 0 || count > INT64_MAX / *first) {
      return 0;
    }
    count *= *first;
  }
  return count;
}

bool IsMasked(int64_t mask, size_t index) {
  return index < std::numeric_limits<int64_t>::digits && (mask & (int64_t{1} << index)) != 0;
}

size_t CountInputAxes(size_t first, size_t slice_len, int64_t new_axis_mask) {
  size_t count = 0;
  for (size_t j = first; j < slice_len; ++j) {
    if (!IsMasked(new_axis_mask, j)) {
      ++count;
    }
  }
  return count;
}

bool SetSliceAxis(StridedSliceStruct *slice, size_t axis, int64_t start, int64_t finish, int64_t stride, bool shrink) {
  const int64_t dim = slice->in_shape_[axis];
  if (start < 0) {
    start += dim;
  }
  if (finish < 0) {
    finish += dim;
  }
  if (shrink) {
    // A shrink selects one index, so validate it before clamping and ignore the supplied end.
    if (stride < 0 || start < 0 || start >= dim) {
      return false;
    }
    finish = start + 1;
    stride = 1;
  } else if (stride == 0) {
    return false;
  }
  // Any |stride| >= INT32_MAX visits at most one index along a dim <= INT32_MAX, so clamp while preserving sign.
  stride = std::clamp<int64_t>(stride, -INT32_MAX, INT32_MAX);
  start = stride > 0 ? std::clamp<int64_t>(start, 0, dim) : std::clamp<int64_t>(start, -1, dim - 1);
  slice->begins_[axis] = LongToInt(start);
  slice->ends_[axis] = LongToInt(std::clamp<int64_t>(finish, -1, dim));
  slice->strides_[axis] = LongToInt(stride);
  return true;
}
}  // namespace

bool StridedSliceCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                    const std::vector<KernelTensor *> &outputs) {
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', it does not support this kernel type: " << kernel_attr;
    return false;
  }
  kernel_func_ = func_list_[index].second;
  return true;
}

int StridedSliceCpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                     const std::vector<KernelTensor *> &outputs) {
  auto ret = KernelMod::Resize(inputs, outputs);
  if (ret != KRET_OK) {
    return ret;
  }
  if (inputs.size() != kStridedSliceInputsNum) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs must be " << kStridedSliceInputsNum
                      << ", but got " << inputs.size();
  }

  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kStridedSliceOutputsNum, kernel_name_);
  input_shape_ = inputs[kIndex0]->GetShapeVector();
  dtype_ = inputs[kIndex0]->dtype_id();
  output_shape_ = outputs[kIndex0]->GetShapeVector();
  if (input_shape_.size() > DIMENSION_8D || input_shape_.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the dimension of 'input_x' must be in range [1D, 8D], but got "
                  << input_shape_.size() << "D.";
    return KRET_RESIZE_FAILED;
  }
  slice_struct_.base_.thread_nr_ = 1;
  parallel_ = !CheckNullInput(input_shape_) && !CheckNullInput(output_shape_) && MatchParallelPattern();
  if (parallel_) {
    InitParallelParam();
  }

  // for begin, end, stride are not const input
  begin_shape_ = inputs[kIndex1]->GetShapeVector();
  end_shape_ = inputs[kIndex2]->GetShapeVector();
  stride_shape_ = inputs[kIndex3]->GetShapeVector();
  if (begin_shape_.size() != 1 || end_shape_.size() != 1 || stride_shape_.size() != 1) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', the dimension of 'begin', 'end', 'strides' must be equal "
                         "to 1, but got the dimension of 'begin': "
                      << begin_shape_.size() << ", the dimension of 'end': " << end_shape_.size()
                      << ", and the dimension of 'strides': " << stride_shape_.size();
  }

  return ret;
}

bool StridedSliceCpuKernelMod::MatchParallelPattern() {
  // This function is seeking if that the number of only one dimension
  // is different between input and output. If so, we can do some trick.
  // Example 1:
  // input shape info:  [1, 80, 46, 40]
  // output shape info: [1, 80, 20, 40]
  // Example 2:
  // input shape info:  [1, 46, 40]
  // output shape info: [1, 20, 40]
  if (input_shape_.size() == output_shape_.size()) {
    std::vector<int> axis_list;
    for (size_t i = 0; i < input_shape_.size(); ++i) {
      if (input_shape_[i] != output_shape_[i]) {
        (void)axis_list.emplace_back(i);
      }
    }
    if (axis_list.size() == 1) {
      split_axis_ = axis_list.front();
      return true;
    }
  }
  return false;
}

void StridedSliceCpuKernelMod::InitParallelParam() {
  const auto axis = input_shape_.cbegin() + split_axis_;
  outer_ = SliceElementCount(input_shape_.cbegin(), axis);
  inner_ = SliceElementCount(axis + 1, input_shape_.cend());
  int64_t count = outer_ == 1 ? output_shape_[static_cast<size_t>(split_axis_)] : outer_;
  if (count <= 0 || inner_ == 0) {
    parallel_ = false;
    return;
  }

  parallel_strategy_ = outer_ == 1 ? kOnSplitAxis : kOnOuter;
  auto thread_pool = GetActorMgrInnerThreadPool();
  int max_thread_num = SizeToInt(std::clamp<size_t>(thread_pool->GetKernelThreadNum(), 1, INT32_MAX));
  int thread_num = static_cast<int>(std::min<int64_t>(count, max_thread_num));
  cal_num_per_thread_ = 1 + (count - 1) / thread_num;
  slice_struct_.base_.thread_nr_ = thread_num;
}

bool StridedSliceCpuKernelMod::InitSliceParam(const int64_t *begin, const int64_t *end, const int64_t *stride,
                                              const std::vector<kernel::KernelTensor *> &inputs) {
  static const std::unordered_map<TypeId, std::pair<TypeIdC, size_t>> type_convert_map = {
    {kNumberTypeBool, {::kNumberTypeBool, sizeof(bool)}},
    {kNumberTypeInt8, {::kNumberTypeInt8, sizeof(int8_t)}},
    {kNumberTypeInt16, {::kNumberTypeInt16, sizeof(int16_t)}},
    {kNumberTypeInt32, {::kNumberTypeInt32, sizeof(int32_t)}},
    {kNumberTypeInt64, {::kNumberTypeInt64, sizeof(int64_t)}},
    {kNumberTypeUInt8, {::kNumberTypeUInt8, sizeof(uint8_t)}},
    {kNumberTypeUInt16, {::kNumberTypeUInt16, sizeof(uint16_t)}},
    {kNumberTypeUInt32, {::kNumberTypeUInt32, sizeof(uint32_t)}},
    {kNumberTypeUInt64, {::kNumberTypeUInt64, sizeof(uint64_t)}},
    {kNumberTypeFloat32, {::kNumberTypeFloat32, sizeof(float)}},
    {kNumberTypeFloat64, {::kNumberTypeFloat64, sizeof(double)}},
    {kNumberTypeComplex64, {::kNumberTypeComplex64, sizeof(complex64)}},
    {kNumberTypeComplex128, {::kNumberTypeComplex128, sizeof(complex128)}}};

  auto type_pair = type_convert_map.find(dtype_);
  if (type_pair == type_convert_map.end()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', unsupported input type: " << dtype_;
    return false;
  }
  data_size_ = type_pair->second.second;
  slice_struct_.data_type_ = type_pair->second.first;
  // Ellipses, unspecified trailing axes and padding all retain the identity slice.
  const size_t rank = input_shape_.size();
  for (size_t axis = 0; axis < DIMENSION_8D; ++axis) {
    const int64_t dim = axis < rank ? input_shape_[axis] : 1;
    if (dim < 0 || dim > INT32_MAX) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', invalid input dimension " << dim << " at axis " << axis;
      return false;
    }
    slice_struct_.in_shape_[axis] = LongToInt(dim);
    slice_struct_.begins_[axis] = 0;
    slice_struct_.ends_[axis] = LongToInt(dim);
    slice_struct_.strides_[axis] = 1;
  }

  const auto begin_mask = inputs[kIndex4]->GetValueWithCheck<int64_t>();
  const auto end_mask = inputs[kIndex5]->GetValueWithCheck<int64_t>();
  const auto ellipsis_mask = inputs[kIndex6]->GetValueWithCheck<int64_t>();
  const auto new_axis_mask = inputs[kIndex7]->GetValueWithCheck<int64_t>();
  const auto shrink_axis_mask = inputs[kIndex8]->GetValueWithCheck<int64_t>();
  if (std::min({begin_mask, end_mask, ellipsis_mask, new_axis_mask, shrink_axis_mask}) < 0 ||
      (ellipsis_mask & (ellipsis_mask - 1)) != 0) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', masks must be non-negative with at most one ellipsis.";
    return false;
  }

  const size_t slice_len = LongToSize(begin_shape_[kIndex0]);
  size_t i = 0;
  for (size_t j = 0; j < slice_len; ++j) {
    if (IsMasked(ellipsis_mask, j)) {
      // Reserve only the input axes consumed by specs following the ellipsis.
      const size_t remaining = CountInputAxes(j + 1, slice_len, new_axis_mask);
      if (remaining > rank - i) {
        MS_LOG(ERROR) << "For '" << kernel_name_ << "', invalid ellipsis at index " << j;
        return false;
      }
      i = rank - remaining;
      continue;
    }
    if (IsMasked(new_axis_mask, j)) {
      continue;
    }
    if (i >= rank) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', too many slice indices for input rank " << rank;
      return false;
    }
    const auto start = IsMasked(begin_mask, j) ? (stride[j] < 0 ? -1 : 0) : begin[j];
    const auto finish = IsMasked(end_mask, j) ? (stride[j] < 0 ? -input_shape_[i] - 1 : input_shape_[i]) : end[j];
    if (!SetSliceAxis(&slice_struct_, i, start, finish, stride[j], IsMasked(shrink_axis_mask, j))) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', invalid slice at index " << j;
      return false;
    }
    ++i;
  }
  return true;
}

bool StridedSliceCpuKernelMod::CheckSliceSize(size_t input_size, size_t output_size) const {
  const auto input_count = SliceElementCount(input_shape_.cbegin(), input_shape_.cend());
  auto output_count = SliceElementCount(output_shape_.cbegin(), output_shape_.cend());
  if (input_count == 0 || output_count == 0 || static_cast<uint64_t>(input_count) > input_size / data_size_ ||
      static_cast<uint64_t>(output_count) != output_size / data_size_) {
    return false;
  }

  // Divide out each loop extent to check the exact write count without overflowing a product.
  for (size_t i = 0; i < DIMENSION_8D; ++i) {
    int64_t stride = slice_struct_.strides_[i];
    int64_t span = static_cast<int64_t>(slice_struct_.ends_[i]) - slice_struct_.begins_[i];
    if (stride > 0 ? span <= 0 : span >= 0) {
      return false;
    }
    int64_t steps = 1 + (std::abs(span) - 1) / std::abs(stride);
    if (output_count % steps != 0) {
      return false;
    }
    output_count /= steps;
  }
  return output_count == 1;
}

bool StridedSliceCpuKernelMod::CanRunParallel(const std::vector<KernelTensor *> &inputs) const {
  if (!parallel_ || slice_struct_.base_.thread_nr_ < 2 || inputs[kIndex7]->GetValueWithCheck<int64_t>() != 0 ||
      inputs[kIndex8]->GetValueWithCheck<int64_t>() != 0) {
    return false;
  }
  // Matching shapes alone cannot rule out a reversed non-split axis.
  const auto idx = static_cast<size_t>(split_axis_);
  for (size_t i = 0; i < DIMENSION_8D; ++i) {
    if (i != idx && (slice_struct_.begins_[i] != 0 || slice_struct_.ends_[i] != slice_struct_.in_shape_[i] ||
                     slice_struct_.strides_[i] != 1)) {
      return false;
    }
  }
  int64_t split_len = parallel_strategy_ == kOnOuter ? output_shape_[idx] : cal_num_per_thread_;
  if (split_len > INT32_MAX || output_shape_[idx] > input_shape_[idx]) {
    return false;
  }
  int64_t begin = slice_struct_.begins_[idx];
  int64_t stride = slice_struct_.strides_[idx];
  int64_t last = begin + (output_shape_[idx] - 1) * stride;
  if (begin < 0 || begin >= input_shape_[idx] || last < 0 || last >= input_shape_[idx]) {
    return false;
  }
  // CheckSliceSize already bounds the inner block by the input buffer.
  size_t inner_size = LongToSize(inner_) * data_size_;
  return inner_size <= static_cast<size_t>(PTRDIFF_MAX) / LongToSize(std::abs(stride));
}

common::Status StridedSliceCpuKernelMod::RunTaskOnOuter(const uint8_t *input_addr, uint8_t *output_addr,
                                                        int64_t start_pos) {
  int64_t cur_outer = outer_ - start_pos;
  if (cur_outer <= 0) {
    return common::SUCCESS;
  }
  cur_outer = std::min(cur_outer, cal_num_per_thread_);
  const auto idx = static_cast<size_t>(split_axis_);
  size_t inner_size = LongToSize(inner_) * data_size_;
  int64_t in_index = start_pos * input_shape_[idx] + slice_struct_.begins_[idx];
  const uint8_t *cur_in_ptr = input_addr + LongToSize(in_index) * inner_size;
  uint8_t *cur_out_ptr = output_addr + LongToSize(start_pos * output_shape_[idx]) * inner_size;
  FastStride(cur_in_ptr, cur_out_ptr, LongToInt(output_shape_[idx]), slice_struct_.strides_[idx], LongToSize(cur_outer),
             inner_size, LongToSize(input_shape_[idx]) * inner_size);
  return common::SUCCESS;
}

common::Status StridedSliceCpuKernelMod::RunTaskOnSplitAxis(const uint8_t *input_addr, uint8_t *output_addr,
                                                            int64_t start_pos) {
  const auto idx = static_cast<size_t>(split_axis_);
  int64_t cal_axis_num = output_shape_[idx] - start_pos;
  if (cal_axis_num <= 0) {
    return common::SUCCESS;
  }
  cal_axis_num = std::min(cal_axis_num, cal_num_per_thread_);
  size_t inner_size = LongToSize(inner_) * data_size_;
  int64_t in_index = start_pos * slice_struct_.strides_[idx] + slice_struct_.begins_[idx];
  const uint8_t *cur_in_ptr = input_addr + LongToSize(in_index) * inner_size;
  uint8_t *cur_out_ptr = output_addr + LongToSize(start_pos) * inner_size;
  FastStride(cur_in_ptr, cur_out_ptr, LongToInt(cal_axis_num), slice_struct_.strides_[idx], 1, inner_size, 0);
  return common::SUCCESS;
}

void StridedSliceCpuKernelMod::ParallelRun(const uint8_t *input_addr, uint8_t *output_addr, int thread_num) {
  int thread_index = 0;
  std::vector<common::Task> tasks;
  std::function<common::Status(StridedSliceCpuKernelMod *, const uint8_t *, uint8_t *, int64_t)> execute_func;
  if (parallel_strategy_ == kOnOuter) {
    execute_func = &StridedSliceCpuKernelMod::RunTaskOnOuter;
  } else if (parallel_strategy_ == kOnSplitAxis) {
    execute_func = &StridedSliceCpuKernelMod::RunTaskOnSplitAxis;
  } else {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', not supports parallel execute strategy.";
  }

  while (thread_index < thread_num) {
    int64_t start_pos = static_cast<int64_t>(thread_index) * cal_num_per_thread_;
    (void)tasks.emplace_back(std::bind(execute_func, this, input_addr, output_addr, start_pos));
    thread_index++;
  }
  ParallelLaunch(tasks);
}

template <typename T, typename S>
bool StridedSliceCpuKernelMod::LaunchKernel(const std::vector<kernel::KernelTensor *> &inputs,
                                            const std::vector<kernel::KernelTensor *> & /* workspace */,
                                            const std::vector<kernel::KernelTensor *> &outputs) {
  if (inputs.size() != kStridedSliceInputsNum) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the number of inputs must be " << kStridedSliceInputsNum
                      << ", but got " << inputs.size();
  }
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kStridedSliceOutputsNum, kernel_name_);
  if (CheckNullInput(output_shape_)) {
    return true;
  }

  const auto num_axes = begin_shape_[kIndex0];
  if (num_axes < 0 || begin_shape_ != end_shape_ || begin_shape_ != stride_shape_) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', invalid begin, end or stride length.";
    return false;
  }
  const S *begin = nullptr;
  const S *end = nullptr;
  const S *stride = nullptr;
  if (num_axes > 0) {
    begin = GetDeviceAddress<S>(inputs, kIndex1);
    end = GetDeviceAddress<S>(inputs, kIndex2);
    stride = GetDeviceAddress<S>(inputs, kIndex3);
    size_t min_size = std::min({inputs[kIndex1]->size(), inputs[kIndex2]->size(), inputs[kIndex3]->size()});
    if (begin == nullptr || end == nullptr || stride == nullptr ||
        static_cast<uint64_t>(num_axes) > min_size / sizeof(S)) {
      MS_LOG(ERROR) << "For '" << kernel_name_ << "', missing or undersized slice parameters.";
      return false;
    }
  }
  if (!InitSliceParam(begin, end, stride, inputs)) {
    return false;
  }
  if (!CheckSliceSize(inputs[kIndex0]->size(), outputs[kIndex0]->size())) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', slice size does not match the tensor buffers.";
    return false;
  }
  auto input_addr = GetDeviceAddress<uint8_t>(inputs, kIndex0);
  auto output_addr = GetDeviceAddress<uint8_t>(outputs, kIndex0);
  if (input_addr == nullptr || output_addr == nullptr) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', input or output address is null.";
    return false;
  }
  if (CanRunParallel(inputs)) {
    ParallelRun(input_addr, output_addr, slice_struct_.base_.thread_nr_);
    return true;
  }
  int ret = DoStridedSliceIn8D(input_addr, output_addr, &slice_struct_);
  if (ret != NNACL_OK) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', DoStridedSliceIn8D failed with error code " << ret;
    return false;
  }
  return true;
}

std::vector<KernelAttr> StridedSliceCpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(
    func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
    [](const std::pair<KernelAttr, StridedSliceCpuKernelMod::StridedSliceFunc> &pair) { return pair.first; });
  return support_list;
}

#define STRIDEDSLICE_CPU_REG(TYPEID_1, TYPEID_2, TYPE_1, TYPE_2) \
  KernelAttr()                                                   \
    .AddInputAttr(TYPEID_1)                                      \
    .AddInputAttr(kObjectTypeTuple, TYPEID_2)                    \
    .AddInputAttr(kObjectTypeTuple, TYPEID_2)                    \
    .AddInputAttr(kObjectTypeTuple, TYPEID_2)                    \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)           \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)           \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)           \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)           \
    .AddInputAttr(kObjectTypeNumber, kNumberTypeInt64)           \
    .AddOutputAttr(TYPEID_1),                                    \
    &StridedSliceCpuKernelMod::LaunchKernel<TYPE_1, TYPE_2>

std::vector<std::pair<KernelAttr, StridedSliceCpuKernelMod::StridedSliceFunc>> StridedSliceCpuKernelMod::func_list_ = {
  {STRIDEDSLICE_CPU_REG(kNumberTypeFloat64, kNumberTypeInt64, double, int64_t)},
  {STRIDEDSLICE_CPU_REG(kNumberTypeFloat32, kNumberTypeInt64, float, int64_t)},
  {STRIDEDSLICE_CPU_REG(kNumberTypeInt64, kNumberTypeInt64, int64_t, int64_t)},
  {STRIDEDSLICE_CPU_REG(kNumberTypeInt32, kNumberTypeInt64, int32_t, int64_t)},
  {STRIDEDSLICE_CPU_REG(kNumberTypeInt16, kNumberTypeInt64, int16_t, int64_t)},
  {STRIDEDSLICE_CPU_REG(kNumberTypeInt8, kNumberTypeInt64, int8_t, int64_t)},
  {STRIDEDSLICE_CPU_REG(kNumberTypeUInt64, kNumberTypeInt64, uint64_t, int64_t)},
  {STRIDEDSLICE_CPU_REG(kNumberTypeUInt32, kNumberTypeInt64, uint32_t, int64_t)},
  {STRIDEDSLICE_CPU_REG(kNumberTypeUInt16, kNumberTypeInt64, uint16_t, int64_t)},
  {STRIDEDSLICE_CPU_REG(kNumberTypeUInt8, kNumberTypeInt64, uint8_t, int64_t)},
  {STRIDEDSLICE_CPU_REG(kNumberTypeBool, kNumberTypeInt64, bool, int64_t)},
  {STRIDEDSLICE_CPU_REG(kNumberTypeComplex64, kNumberTypeInt64, complex64, int64_t)},
  {STRIDEDSLICE_CPU_REG(kNumberTypeComplex128, kNumberTypeInt64, complex128, int64_t)},
};

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, StridedSlice, StridedSliceCpuKernelMod);
}  // namespace stridedslice_cpu
}  // namespace kernel
}  // namespace mindspore
