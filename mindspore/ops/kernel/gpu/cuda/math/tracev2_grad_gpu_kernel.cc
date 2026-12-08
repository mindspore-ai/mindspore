/**
 * Copyright 2024 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http:www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernel/gpu/cuda/math/tracev2_grad_gpu_kernel.h"
#include <limits>
#include "kernel/gpu/cuda_impl/cuda_ops/complex.h"

namespace mindspore {
namespace kernel {
constexpr size_t kInputNum = 5;
constexpr size_t kOutputNum = 1;
constexpr size_t kIndexDout = 0;
constexpr size_t kIndexInShape = 1;
constexpr size_t kIndexOffset = 2;
constexpr size_t kIndexAxis1 = 3;
constexpr size_t kIndexAxis2 = 4;
constexpr size_t kIndexDin = 0;
using complex64 = std::complex<float>;
using complex128 = std::complex<double>;
bool TraceV2GradGpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &outputs) {
  auto prim = primitive_;
  MS_EXCEPTION_IF_NULL(prim);

  if (inputs.empty() || outputs.empty()) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "' got empty inputs or outputs, which is invalid.";
    return false;
  }
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  if (!is_match) {
    MS_LOG(ERROR) << "For '" << kernel_name_
                  << "', the kernel type should be in [bool, unit8, uint16, uint32, uint64, int8, "
                  << "int16, int32, int64, float16, float32, float64, complex64, complex128], but got: " << kernel_attr
                  << ".";
    return false;
  }
  data_unit_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kIndexDout).dtype);
  kernel_func_ = func_list_[index].second;
  return true;
}
int TraceV2GradGpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                    const std::vector<KernelTensor *> &outputs) {
  if (std::any_of(inputs.begin(), inputs.end(),
                  [this](const auto *input) { return !IsValidShape(input->GetShapeVector()); })) {
    return KRET_UNKNOWN_SHAPE;
  }
  ResetResource();
  auto kernel_attr = GetKernelAttrFromTensors(inputs, outputs);
  data_unit_size_ = abstract::TypeIdSize(kernel_attr.GetInputAttr(kIndexDout).dtype);
  const auto &din_shape = outputs.at(kIndexDin)->GetShapeVector();
  if (!IsValidShape(din_shape)) {
    return KRET_UNKNOWN_OUT_SHAPE;
  }
  const auto din_size = SizeOf(din_shape);
  if (din_size > static_cast<size_t>(std::numeric_limits<int64_t>::max()) || data_unit_size_ == 0 ||
      din_size > std::numeric_limits<size_t>::max() / data_unit_size_) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the gradient buffer size is invalid.";
    return KRET_RESIZE_FAILED;
  }
  din_size_ = static_cast<int64_t>(din_size);

  workspace_size_list_ = {din_size_ * data_unit_size_};
  output_size_list_ = {din_size_ * data_unit_size_};
  return KRET_OK;
}

template <typename T>
bool TraceV2GradGpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                           const std::vector<KernelTensor *> &workspace,
                                           const std::vector<KernelTensor *> &outputs) {
  if (din_size_ == 0) {
    return true;
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream_);
  if (std::any_of(inputs.begin() + kIndexOffset, inputs.end(),
                  [](const auto *input) { return input->size() != sizeof(int64_t); })) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', offset and axes must be int64 scalars.";
    return false;
  }
  int64_t axis1;
  int64_t axis2;
  int64_t offset;
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaMemcpyAsync(&axis1, GetDeviceAddress<int64_t>(inputs, kIndexAxis1),
                                                    sizeof(axis1), cudaMemcpyDeviceToHost, stream),
                                    "TraceV2Grad: failed to copy axis1 to the host.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaMemcpyAsync(&axis2, GetDeviceAddress<int64_t>(inputs, kIndexAxis2),
                                                    sizeof(axis2), cudaMemcpyDeviceToHost, stream),
                                    "TraceV2Grad: failed to copy axis2 to the host.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaMemcpyAsync(&offset, GetDeviceAddress<int64_t>(inputs, kIndexOffset),
                                                    sizeof(offset), cudaMemcpyDeviceToHost, stream),
                                    "TraceV2Grad: failed to copy offset to the host.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaStreamSynchronize(stream), "TraceV2Grad: failed to read axes and offset.");

  const auto &din_shape = outputs.at(kIndexDin)->GetShapeVector();
  const auto din_rank = static_cast<int64_t>(din_shape.size());
  axis1 = axis1 < 0 ? axis1 + din_rank : axis1;
  axis2 = axis2 < 0 ? axis2 + din_rank : axis2;
  if (axis1 < 0 || axis1 >= din_rank || axis2 < 0 || axis2 >= din_rank || axis1 == axis2) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the trace axes are invalid.";
    return false;
  }
  const int64_t row_size = din_shape[axis2];
  const int64_t col_size = din_shape[axis1];
  const int64_t mat_size = row_size * col_size;
  const auto batch_size = static_cast<size_t>(din_size_ / mat_size);
  if (SizeOf(inputs[kIndexDout]->GetShapeVector()) != batch_size ||
      inputs[kIndexDout]->size() / sizeof(T) < batch_size) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the upstream gradient does not match the batch size.";
    return false;
  }
  T *din_addr = GetDeviceAddress<T>(outputs, kIndexDin);
  MS_EXCEPTION_IF_NULL(din_addr);
  if (offset <= -col_size || offset >= row_size) {
    CHECK_CUDA_STATUS(cudaMemsetAsync(din_addr, 0, din_size_ * data_unit_size_, stream), kernel_name_);
    return true;
  }

  T *dout_addr = GetDeviceAddress<T>(inputs, kIndexDout);
  T *trans_input_addr = GetDeviceAddress<T>(workspace, kIndex0);
  MS_EXCEPTION_IF_NULL(dout_addr);
  MS_EXCEPTION_IF_NULL(trans_input_addr);
  CHECK_CUDA_STATUS(cudaMemsetAsync(trans_input_addr, 0, din_size_ * data_unit_size_, stream), kernel_name_);

  const int64_t row_st = offset < 0 ? -offset : 0;
  const int64_t col_st = offset > 0 ? offset : 0;
  const int64_t diag_count = std::min(row_size - col_st, col_size - row_st);
  CHECK_CUDA_STATUS(Tracev2GradCalc(trans_input_addr, dout_addr, row_st, col_st, diag_count, row_size, mat_size,
                                    batch_size, device_id_, stream),
                    kernel_name_);
  std::vector<int64_t> input_shape;
  std::vector<int32_t> input_perm;
  int32_t idx = 0;
  for (int64_t i = 0; i < din_rank; i++) {
    if (i == axis1) {
      input_perm.emplace_back(static_cast<int32_t>(din_rank) - kIndex2);
    } else if (i == axis2) {
      input_perm.emplace_back(static_cast<int32_t>(din_rank) - kIndex1);
    } else {
      input_perm.emplace_back(idx);
      idx++;
      input_shape.emplace_back(din_shape[i]);
    }
  }
  input_shape.emplace_back(din_shape[axis1]);
  input_shape.emplace_back(din_shape[axis2]);
  SimplifyTranspose(input_shape, input_perm, &input_shape_, &input_perm_);
  TransposeInfo info;
  info.input_shape = input_shape_;
  info.perm = input_perm_;
  auto status_trans = CalTranspose<T, false>(din_size_, trans_input_addr, info, din_addr, stream);

  CHECK_CUDA_STATUS(status_trans, kernel_name_);
  return true;
}

template <typename T>
using Complex = mindspore::utils::Complex<T>;
std::vector<std::pair<KernelAttr, TraceV2GradGpuKernelMod::TraceV2GradFunc>> TraceV2GradGpuKernelMod::func_list_ = {
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat16)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeFloat16),
   &TraceV2GradGpuKernelMod::LaunchKernel<half>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat32)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeFloat32),
   &TraceV2GradGpuKernelMod::LaunchKernel<float>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeFloat64),
   &TraceV2GradGpuKernelMod::LaunchKernel<double>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeFloat64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeFloat64),
   &TraceV2GradGpuKernelMod::LaunchKernel<double>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeComplex64),
   &TraceV2GradGpuKernelMod::LaunchKernel<Complex<float>>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex128)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeComplex128),
   &TraceV2GradGpuKernelMod::LaunchKernel<Complex<double>>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeComplex128)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeComplex128),
   &TraceV2GradGpuKernelMod::LaunchKernel<Complex<double>>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeInt8)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeInt8),
   &TraceV2GradGpuKernelMod::LaunchKernel<int8_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeUInt8)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeUInt8),
   &TraceV2GradGpuKernelMod::LaunchKernel<uint8_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeInt16)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeInt16),
   &TraceV2GradGpuKernelMod::LaunchKernel<int16_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeUInt16)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeUInt16),
   &TraceV2GradGpuKernelMod::LaunchKernel<uint16_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeInt32)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeInt32),
   &TraceV2GradGpuKernelMod::LaunchKernel<int32_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeUInt32)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeUInt32),
   &TraceV2GradGpuKernelMod::LaunchKernel<uint32_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeInt64),
   &TraceV2GradGpuKernelMod::LaunchKernel<int64_t>},
  {KernelAttr()
     .AddInputAttr(kNumberTypeUInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddInputAttr(kNumberTypeInt64)
     .AddOutputAttr(kNumberTypeUInt64),
   &TraceV2GradGpuKernelMod::LaunchKernel<uint64_t>},
};

std::vector<KernelAttr> TraceV2GradGpuKernelMod::GetOpSupport() {
  std::vector<KernelAttr> support_list;
  (void)std::transform(func_list_.begin(), func_list_.end(), std::back_inserter(support_list),
                       [](const std::pair<KernelAttr, TraceV2GradFunc> &pair) { return pair.first; });
  return support_list;
}
MS_KERNEL_FACTORY_REG(NativeGpuKernelMod, TraceV2Grad, TraceV2GradGpuKernelMod);
}  // namespace kernel
}  // namespace mindspore
