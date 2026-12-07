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

#include "cpu_kernel/ms_kernel/irfft_double.h"
#if __has_include("context/common/cpu_kernel_utils.h")
#include "context/common/cpu_kernel_utils.h"
#else
#include "context/inc/cpu_kernel_utils.h"
#endif
#include "mindapi/base/types.h"
#include "utils/kernel_util.h"
#include "cpu_kernel/utils/fft_helper.h"

namespace {
const uint32_t kOutputNum = 1;
const uint32_t kInputNum = 3;
const uint32_t kIndex0 = 0;
const uint32_t kNIndex = 1;
const uint32_t kDimIndex = 2;
const char *kIRFFTDouble = "IRFFTDouble";

constexpr float kDoubleFactor = 2.0;
constexpr int kOnsideDivisor = 2;

#define IRFFTDOUBLE_COMPUTE_CASE(DTYPE, TYPE, CTX)                                                           \
  case (DTYPE): {                                                                                            \
    uint32_t result = IRFFTDoubleCompute<TYPE>(CTX);                                                         \
    if (result != KERNEL_STATUS_OK) {                                                                        \
      CUST_KERNEL_LOG_ERROR(ctx, "IRFFTDouble kernel data type [%s] not support.", DTypeStr(DTYPE).c_str()); \
      return result;                                                                                         \
    }                                                                                                        \
    break;                                                                                                   \
  }

template <typename T>
void PartialDouble(T *input, T *output, const std::vector<int64_t> &input_shape, int64_t input_nums, int64_t n,
                   int64_t dim) {
  int64_t start_pos{1};
  int64_t end_pos = start_pos + n - (n / kOnsideDivisor + 1);

  // compute original offsets for each axes
  std::vector<int64_t> offsets(input_shape.size(), 0);
  for (size_t j = 0; j < input_shape.size(); j++) {
    int64_t pos = static_cast<int64_t>(j);
    offsets[j] =
      std::accumulate(input_shape.begin() + pos + 1, input_shape.end(), static_cast<int64_t>(1), std::multiplies<>());
  }

  for (int64_t i = 0; i < input_nums; ++i) {
    std::vector<int64_t> index(input_shape.size(), 0);
    int64_t flat_index = i;
    // compute original coordinates
    for (size_t dim_index = 0; dim_index < offsets.size(); ++dim_index) {
      index[dim_index] = flat_index / offsets[dim_index];
      flat_index %= offsets[dim_index];
    }
    T ele_val = input[i];
    T factor(kDoubleFactor, 0);
    if (index[dim] >= start_pos && index[dim] < end_pos) {
      ele_val = factor * ele_val;
    }
    output[i] = ele_val;
  }
}
}  // namespace

namespace aicpu {
uint32_t IRFFTDoubleCpuKernel::Compute(CpuKernelContext &ctx) {
  op_name_ = GetOpName(ctx);
  CUST_KERNEL_HANDLE_ERROR(ctx, NormalCheck(ctx, kInputNum, kOutputNum),
                           "IRFFTDouble check input and output number failed.");
  auto x_type = ctx.Input(kIndex0)->GetDataType();
  switch (x_type) {
    IRFFTDOUBLE_COMPUTE_CASE(DT_COMPLEX64, std::complex<float>, ctx)
    IRFFTDOUBLE_COMPUTE_CASE(DT_COMPLEX128, std::complex<double>, ctx)
    default:
      CUST_KERNEL_LOG_ERROR(ctx, "IRFFTDouble kernel data type [%s] not support.", DTypeStr(x_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t IRFFTDoubleCpuKernel::IRFFTDoubleCompute(CpuKernelContext &ctx) {
  auto input_ptr = reinterpret_cast<T *>(ctx.Input(kIndex0)->GetData());
  auto output_ptr = reinterpret_cast<T *>(ctx.Output(kIndex0)->GetData());

  std::vector<int64_t> tensor_shape = ctx.Input(kIndex0)->GetTensorShape()->GetDimSizes();
  const auto x_rank = static_cast<int64_t>(tensor_shape.size());
  int64_t dim;
  int64_t n;
  CUST_KERNEL_CHECK_FALSE(ctx, GetInt64Scalar(ctx.Input(kDimIndex), &dim) && NormalizeKernelAxis(x_rank, &dim),
                          KERNEL_STATUS_PARAM_INVALID, "IRFFTDouble dim must be in [-rank, rank).");
  CUST_KERNEL_CHECK_FALSE(ctx, GetInt64Scalar(ctx.Input(kNIndex), &n) && n > 0, KERNEL_STATUS_PARAM_INVALID,
                          "IRFFTDouble n must be a positive int64 scalar.");
  int64_t input_count;
  CUST_KERNEL_CHECK_FALSE(ctx,
                          GetFftElementCount(ctx, tensor_shape, &input_count) &&
                            ctx.Output(kIndex0)->GetTensorShape()->GetDimSizes() == tensor_shape &&
                            ctx.Output(kIndex0)->GetDataType() == ctx.Input(kIndex0)->GetDataType() &&
                            CheckFftTensorSize(ctx.Input(kIndex0)) && CheckFftTensorSize(ctx.Output(kIndex0)),
                          KERNEL_STATUS_PARAM_INVALID, "IRFFTDouble input and output tensors must match.");
  PartialDouble<T>(input_ptr, output_ptr, tensor_shape, input_count, n, dim);
  return KERNEL_STATUS_OK;
};

REGISTER_MS_CPU_KERNEL(kIRFFTDouble, IRFFTDoubleCpuKernel);
}  // namespace aicpu
