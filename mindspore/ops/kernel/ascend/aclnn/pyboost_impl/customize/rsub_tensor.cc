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

#include "kernel/ascend/aclnn/pyboost_impl/customize/rsub_tensor.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "ir/tensor_new.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/struct_infer/structure_dtype.h"
#include "kernel/ascend/aclnn/pyboost_impl/struct_infer/structure_size.h"
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore::kernel::pyboost {
tensor::TensorPtr RsubTensorAscendCustomize(const tensor::TensorPtr &input, const tensor::TensorPtr &other,
                                            const ScalarPtr &alpha) {
  MS_EXCEPTION_IF_NULL(input);
  MS_EXCEPTION_IF_NULL(other);
  MS_EXCEPTION_IF_NULL(alpha);
  auto output_shape = op_infer::broadcast_ops_npu_output_size(input, other);
  auto output_dtype = op_infer::ResultType(input, other);
  auto output = PyBoostUtils::CreateOutTensor(output_dtype, output_shape);
  auto alpha_real = ops::FetchRealScalar(alpha);
  // Always evaluate through the tensor overload (aclnnRsub), which promotes
  // `input` and `other` to their common type before subtracting -- this is what
  // torch_npu does for a (possibly zero-dimensional) tensor `other`. The
  // host-scalar overload (aclnnRsubs) instead evaluates in the input element
  // type, so it silently drops the imaginary part of a complex `other` and
  // narrows a wider real `other` (e.g. bf16 input with fp16/fp32 other, or fp16
  // input with fp32 other), producing results that diverge from the upstream
  // device baseline.
  TensorToDevice(input, other);
  TensorMalloc(output);
  DISPATCH_ACLNN(aclnnRsub, input, other, alpha_real, output);
  return output;
}

tensor::TensorPtr RsubScalarAscendCustomize(const tensor::TensorPtr &input, const ScalarPtr &other,
                                            const ScalarPtr &alpha) {
  MS_EXCEPTION_IF_NULL(input);
  MS_EXCEPTION_IF_NULL(other);
  MS_EXCEPTION_IF_NULL(alpha);
  auto output_shape = input->shape();
  auto output_dtype = op_infer::ResultType(input, other);
  auto output = PyBoostUtils::CreateOutTensor(output_dtype, output_shape);
  auto alpha_real = ops::FetchRealScalar(alpha);
  const bool other_is_complex = other->isa<Complex64Imm>() || other->isa<Complex128Imm>();
  if (other_is_complex) {
    // aclnnRsubs drops the imaginary part of a complex host scalar, so route a
    // complex `other` through the tensor overload (aclnnRsub) instead.
    // Build the zero-dimensional tensor with `from_buffer` rather than
    // `PyBoostUtils::ScalarToTensor`: the TensorData scalar path keys on
    // std::complex while the complex storage type is ComplexStorage<...>, so it
    // silently keeps only the real part.
    tensor::TensorPtr other_tensor;
    if (other->isa<Complex64Imm>()) {
      const auto value = GetValue<std::complex<float>>(other);
      other_tensor =
        tensor::from_buffer(kNumberTypeComplex64, {}, const_cast<std::complex<float> *>(&value), sizeof(value));
    } else {
      const auto value = GetValue<std::complex<double>>(other);
      other_tensor =
        tensor::from_buffer(kNumberTypeComplex128, {}, const_cast<std::complex<double> *>(&value), sizeof(value));
    }
    MS_EXCEPTION_IF_NULL(other_tensor);
    TensorToDevice(input, other_tensor);
    TensorMalloc(output);
    DISPATCH_ACLNN(aclnnRsub, input, other_tensor, alpha_real, output);
  } else {
    TensorToDevice(input);
    TensorMalloc(output);
    DISPATCH_ACLNN(aclnnRsubs, input, other, alpha_real, output);
  }
  return output;
}
}  // namespace mindspore::kernel::pyboost
