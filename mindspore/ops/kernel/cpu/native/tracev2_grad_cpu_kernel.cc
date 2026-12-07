/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "kernel/cpu/native/tracev2_grad_cpu_kernel.h"
#include "ops_utils/op_utils.h"

#include "include/runtime/hardware_abstract/kernel_base/common_utils.h"

namespace mindspore {
namespace kernel {
namespace tracev2_grad_cpu {
namespace {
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
}  // namespace

bool TraceV2GradCpuKernelMod::Init(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputNum, kernel_name_);
  return true;
}

int TraceV2GradCpuKernelMod::Resize(const std::vector<KernelTensor *> &inputs,
                                    const std::vector<KernelTensor *> &outputs) {
  if (auto ret = KernelMod::Resize(inputs, outputs); ret != KRET_OK) {
    return ret;
  }
  std::vector<int64_t> input_shape = inputs[kIndexInShape]->GetValueWithCheck<std::vector<int64_t>>();
  int64_t offset = inputs[kIndexOffset]->GetValueWithCheck<int64_t>();
  int64_t axis1 = inputs[kIndexAxis1]->GetValueWithCheck<int64_t>();
  int64_t axis2 = inputs[kIndexAxis2]->GetValueWithCheck<int64_t>();

  TraceV2GradLayout layout;
  if (!GetTraceV2GradLayout(input_shape, axis1, axis2, offset, &layout)) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the input shape and trace axes are invalid.";
    return KRET_RESIZE_FAILED;
  }
  size_t dout_count;
  if (outputs[kIndexDin]->GetShapeVector() != input_shape ||
      !GetTraceV2GradElementCount(inputs[kIndexDout]->GetShapeVector(), &dout_count) ||
      dout_count != layout.batch_size) {
    MS_LOG(ERROR) << "For '" << kernel_name_ << "', the gradient shapes do not match the trace layout.";
    return KRET_RESIZE_FAILED;
  }

  layout_ = layout;
  return KRET_OK;
}

bool TraceV2GradCpuKernelMod::Launch(const std::vector<kernel::KernelTensor *> &inputs,
                                     const std::vector<kernel::KernelTensor *> &,
                                     const std::vector<kernel::KernelTensor *> &outputs) {
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kInputNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kOutputNum, kernel_name_);
  auto dout_type = inputs.at(kIndex0)->dtype_id();
  switch (dout_type) {
    case kNumberTypeInt8:
      LaunchKernel<int8_t>(inputs, outputs);
      break;
    case kNumberTypeUInt8:
      LaunchKernel<uint8_t>(inputs, outputs);
      break;
    case kNumberTypeInt16:
      LaunchKernel<int16_t>(inputs, outputs);
      break;
    case kNumberTypeUInt16:
      LaunchKernel<uint16_t>(inputs, outputs);
      break;
    case kNumberTypeFloat16:
      LaunchKernel<float16>(inputs, outputs);
      break;
    case kNumberTypeInt32:
      LaunchKernel<int32_t>(inputs, outputs);
      break;
    case kNumberTypeUInt32:
      LaunchKernel<uint32_t>(inputs, outputs);
      break;
    case kNumberTypeFloat32:
      LaunchKernel<float>(inputs, outputs);
      break;
    case kNumberTypeInt64:
      LaunchKernel<int64_t>(inputs, outputs);
      break;
    case kNumberTypeUInt64:
      LaunchKernel<uint64_t>(inputs, outputs);
      break;
    case kNumberTypeFloat64:
      LaunchKernel<double>(inputs, outputs);
      break;
    case kNumberTypeComplex64:
      LaunchKernel<complex64>(inputs, outputs);
      break;
    case kNumberTypeComplex128:
      LaunchKernel<complex128>(inputs, outputs);
      break;
    default:
      MS_LOG(EXCEPTION) << "Trace Grad Unsupported input data type.";
  }
  return true;
}

template <typename T>
void TraceV2GradCpuKernelMod::LaunchKernel(const std::vector<KernelTensor *> &inputs,
                                           const std::vector<KernelTensor *> &outputs) {
  if (layout_.element_count == 0) {
    return;
  }
  if (inputs[kIndexDout]->size() / sizeof(T) < layout_.batch_size ||
      outputs[kIndexDin]->size() / sizeof(T) < layout_.element_count) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', a gradient buffer is smaller than its shape.";
  }
  const auto *dout_addr = static_cast<const T *>(inputs[kIndexDout]->device_ptr());
  auto *din_addr = static_cast<T *>(outputs[kIndexDin]->device_ptr());
  MS_EXCEPTION_IF_NULL(dout_addr);
  MS_EXCEPTION_IF_NULL(din_addr);
  ScatterTraceV2Grad(layout_, dout_addr, din_addr);
}
MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, TraceV2Grad, TraceV2GradCpuKernelMod);
}  // namespace tracev2_grad_cpu
}  // namespace kernel
}  // namespace mindspore
