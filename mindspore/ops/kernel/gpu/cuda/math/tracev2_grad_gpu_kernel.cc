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
#include "kernel/gpu/cuda_impl/cuda_ops/complex.h"

namespace mindspore {
namespace kernel {
constexpr size_t kInputNum = 5;
constexpr size_t kOutputNum = 1;
constexpr size_t kIndexDout = 0;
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

  if (inputs.size() != kInputNum || outputs.size() != kOutputNum) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', expected " << kInputNum << " inputs and " << kOutputNum
                  << " output.";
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
  for (const auto &input : inputs) {
    if (!IsValidShape(input->GetShapeVector())) {
      return KRET_UNKNOWN_SHAPE;
    }
  }
  const auto &din_shape = outputs.at(kIndexDin)->GetShapeVector();
  if (!IsValidShape(din_shape)) {
    return KRET_UNKNOWN_OUT_SHAPE;
  }
  if (!GetTraceV2GradElementCount(din_shape, &din_size_) ||
      !GetTraceV2GradElementCount(inputs.at(kIndexDout)->GetShapeVector(), &dout_size_) ||
      din_size_ > std::numeric_limits<size_t>::max() / data_unit_size_) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the gradient shape is too large.";
    return KRET_RESIZE_FAILED;
  }
  output_size_list_ = {din_size_ * data_unit_size_};
  return KRET_OK;
}

template <typename T>
bool TraceV2GradGpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                          const std::vector<KernelTensor *> &outputs, cudaStream_t stream) {
  if (inputs[kIndexOffset]->size() != sizeof(int64_t) || inputs[kIndexAxis1]->size() != sizeof(int64_t) ||
      inputs[kIndexAxis2]->size() != sizeof(int64_t)) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', offset and axes must be int64 scalars.";
    return false;
  }

  auto *offset_addr = GetDeviceAddress<int64_t>(inputs, kIndexOffset);
  auto *axis1_addr = GetDeviceAddress<int64_t>(inputs, kIndexAxis1);
  auto *axis2_addr = GetDeviceAddress<int64_t>(inputs, kIndexAxis2);
  MS_EXCEPTION_IF_NULL(offset_addr);
  MS_EXCEPTION_IF_NULL(axis1_addr);
  MS_EXCEPTION_IF_NULL(axis2_addr);
  int64_t offset;
  int64_t axis1;
  int64_t axis2;
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaMemcpyAsync(&offset, offset_addr, sizeof(offset), cudaMemcpyDeviceToHost, stream),
                                   "TraceV2Grad failed to copy offset to the host.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaMemcpyAsync(&axis1, axis1_addr, sizeof(axis1), cudaMemcpyDeviceToHost, stream),
                                   "TraceV2Grad failed to copy axis1 to the host.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaMemcpyAsync(&axis2, axis2_addr, sizeof(axis2), cudaMemcpyDeviceToHost, stream),
                                   "TraceV2Grad failed to copy axis2 to the host.");
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaStreamSynchronize(stream), "TraceV2Grad failed to synchronize scalar inputs.");

  TraceV2GradLayout layout;
  if (!GetTraceV2GradLayout(outputs[kIndexDin]->GetShapeVector(), axis1, axis2, offset, &layout)) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the input shape and trace axes are invalid.";
    return false;
  }
  if (layout.batch_size != dout_size_ || layout.element_count != din_size_ ||
      inputs[kIndexDout]->size() / sizeof(T) < dout_size_ || outputs[kIndexDin]->size() / sizeof(T) < din_size_) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the gradient tensors do not match the trace layout.";
    return false;
  }
  if (din_size_ == 0) {
    return true;
  }

  auto *din_addr = GetDeviceAddress<T>(outputs, kIndexDin);
  MS_EXCEPTION_IF_NULL(din_addr);
  CHECK_CUDA_RET_WITH_ERROR_NOTRACE(cudaMemsetAsync(din_addr, 0, din_size_ * sizeof(T), stream),
                                   "TraceV2Grad failed to initialize the output.");
  if (layout.diagonal_size == 0) {
    return true;
  }
  const auto *dout_addr = GetDeviceAddress<T>(inputs, kIndexDout);
  MS_EXCEPTION_IF_NULL(dout_addr);
  CHECK_CUDA_STATUS(Tracev2GradCalc(din_addr, dout_addr, dout_size_, layout, device_id_, stream), kernel_name_);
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
