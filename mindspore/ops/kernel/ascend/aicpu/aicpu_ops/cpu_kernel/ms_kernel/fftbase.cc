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

#include "cpu_kernel/ms_kernel/fftbase.h"
#include "common/kernel_errcode.h"
#include "unsupported/Eigen/CXX11/Tensor"
#if __has_include("context/common/cpu_kernel_utils.h")
#include "context/common/cpu_kernel_utils.h"
#else
#include "context/inc/cpu_kernel_utils.h"
#endif
#include "utils/kernel_util.h"
#include "mindapi/base/types.h"
#include "cpu_kernel/utils/fft_helper.h"
#include "inc/kernel_log.h"
#include "base/bfloat16.h"
#include <vector>

namespace aicpu {
const char *const kInputNName = "n";
const char *const kInputNormName = "norm";
const char *kFFT = "FFT";
const char *kIFFT = "IFFT";
const char *kRFFT = "RFFT";
const char *kIRFFT = "IRFFT";
const char *kHFFT = "HFFT";
const char *kIHFFT = "IHFFT";

constexpr int kOnesideDivisor = 2;
using complex64 = std::complex<float>;
using complex128 = std::complex<double>;

namespace {
struct FftParameters {
  std::vector<int64_t> input_shape;
  std::vector<int64_t> calculate_shape;
  std::vector<int64_t> axes;
  int64_t calculate_count;
  double norm_weight;
  bool forward;
};

uint32_t GetFftParameters(CpuKernelContext &ctx, FftParameters *params) {
  const auto op_name = GetOpName(ctx);
  const auto *n_tensor = ctx.Input(kFftNIndex);
  const bool n_is_none = n_tensor == nullptr || CpuKernelUtils::GetTensorName(n_tensor) != kInputNName;
  const auto dim_index = n_is_none ? kFftDimIndex - 1 : kFftDimIndex;
  const auto norm_index = n_is_none ? kFftNormIndex - 1 : kFftNormIndex;
  const auto *norm_tensor = ctx.Input(norm_index);
  params->input_shape = ctx.Input(kIndex0)->GetTensorShape()->GetDimSizes();

  const auto rank = static_cast<int64_t>(params->input_shape.size());
  int64_t dim;
  CUST_KERNEL_CHECK_FALSE(ctx, GetInt64Scalar(ctx.Input(dim_index), &dim) && NormalizeKernelAxis(rank, &dim),
                          KERNEL_STATUS_PARAM_INVALID, "FFT dim must be in [-rank, rank).");
  const auto input_length = params->input_shape[dim];
  int64_t input_count;
  CUST_KERNEL_CHECK_FALSE(ctx, GetFftElementCount(ctx, params->input_shape, &input_count), KERNEL_STATUS_PARAM_INVALID,
                          "FFT input shape contains invalid dimensions.");

  int64_t n = input_length;
  if (!n_is_none) {
    CUST_KERNEL_CHECK_FALSE(ctx, GetInt64Scalar(n_tensor, &n), KERNEL_STATUS_PARAM_INVALID,
                            "FFT n must be an int64 scalar.");
  } else if (op_name == kIRFFT || op_name == kHFFT) {
    CUST_KERNEL_CHECK_FALSE(ctx, MulWithoutOverflow(ctx, input_length - 1, kOnesideDivisor, n),
                            KERNEL_STATUS_PARAM_INVALID, "FFT transform length is too large.");
  }
  int64_t norm = NormMode::BACKWARD;
  if (norm_tensor != nullptr && CpuKernelUtils::GetTensorName(norm_tensor) == kInputNormName) {
    CUST_KERNEL_CHECK_FALSE(ctx, GetInt64Scalar(norm_tensor, &norm), KERNEL_STATUS_PARAM_INVALID,
                            "FFT norm must be an int64 scalar.");
  }

  params->calculate_shape = params->input_shape;
  params->calculate_shape[dim] = n;
  CUST_KERNEL_CHECK_FALSE(ctx, GetFftElementCount(ctx, params->calculate_shape, &params->calculate_count),
                          KERNEL_STATUS_PARAM_INVALID, "FFT transform dimensions are invalid or too large.");
  auto output_shape = params->calculate_shape;
  if (op_name == kRFFT || op_name == kIHFFT) {
    output_shape[dim] = n / kOnesideDivisor + 1;
  }
  CUST_KERNEL_CHECK_FALSE(ctx,
                          ctx.Output(kIndex0)->GetTensorShape()->GetDimSizes() == output_shape &&
                            CheckFftTensorSize(ctx.Input(kIndex0)) && CheckFftTensorSize(ctx.Output(kIndex0)),
                          KERNEL_STATUS_PARAM_INVALID, "FFT tensor sizes do not match the transform shape.");
  params->axes = {dim};
  params->forward = IsForwardOp(op_name);
  params->norm_weight = GetNormalized(n, static_cast<NormMode>(norm), params->forward);
  return KERNEL_STATUS_OK;
}
}  // namespace

template <typename T_in, typename T_out>
uint32_t FFTBaseCpuKernel::FFTBaseComputeR2C(CpuKernelContext &ctx) {
  FftParameters params;
  CUST_KERNEL_HANDLE_ERROR(ctx, GetFftParameters(ctx, &params), "FFT parameter validation failed.");
  auto input_ptr = static_cast<T_in *>(ctx.Input(kIndex0)->GetData());
  auto output_ptr = static_cast<std::complex<T_out> *>(ctx.Output(kIndex0)->GetData());
  auto calculate_input = AllocateFftBuffer<T_out>(params.calculate_count);
  CUST_KERNEL_CHECK_NULLPTR(ctx, calculate_input, KERNEL_STATUS_PARAM_INVALID, "FFT allocation failed.");
  ShapeCopy<T_in, T_out>(input_ptr, calculate_input.get(), params.input_shape, params.calculate_shape);
  const bool inverse_hermitian = GetOpName(ctx) == kIHFFT;
  const bool forward = inverse_hermitian ? !params.forward : params.forward;
  PocketFFTR2C<T_out>(calculate_input.get(), output_ptr, forward, static_cast<T_out>(params.norm_weight),
                      params.calculate_shape, params.axes);
  if (inverse_hermitian) {
    std::transform(output_ptr, output_ptr + ctx.Output(kIndex0)->NumElements(), output_ptr,
                   [](std::complex<T_out> x) { return std::conj(x); });
  }
  return KERNEL_STATUS_OK;
}

template <typename T_in, typename T_out>
uint32_t FFTBaseCpuKernel::FFTBaseComputeC2R(CpuKernelContext &ctx) {
  FftParameters params;
  CUST_KERNEL_HANDLE_ERROR(ctx, GetFftParameters(ctx, &params), "FFT parameter validation failed.");
  auto input_ptr = static_cast<T_in *>(ctx.Input(kIndex0)->GetData());
  auto output_ptr = static_cast<T_out *>(ctx.Output(kIndex0)->GetData());
  auto calculate_input = AllocateFftBuffer<std::complex<T_out>>(params.calculate_count);
  CUST_KERNEL_CHECK_NULLPTR(ctx, calculate_input, KERNEL_STATUS_PARAM_INVALID, "FFT allocation failed.");
  ShapeCopy<T_in, std::complex<T_out>>(input_ptr, calculate_input.get(), params.input_shape, params.calculate_shape);
  if (GetOpName(ctx) == kHFFT) {
    std::transform(calculate_input.get(), calculate_input.get() + params.calculate_count, calculate_input.get(),
                   [](std::complex<T_out> x) { return std::conj(x); });
    params.forward = !params.forward;
  }
  PocketFFTC2R<T_out>(calculate_input.get(), output_ptr, params.forward, static_cast<T_out>(params.norm_weight),
                      params.calculate_shape, params.axes);
  return KERNEL_STATUS_OK;
}

template <typename T_in, typename T_out>
uint32_t FFTBaseCpuKernel::FFTBaseComputeC2C(CpuKernelContext &ctx) {
  FftParameters params;
  CUST_KERNEL_HANDLE_ERROR(ctx, GetFftParameters(ctx, &params), "FFT parameter validation failed.");
  auto input_ptr = static_cast<T_in *>(ctx.Input(kIndex0)->GetData());
  auto output_ptr = static_cast<std::complex<T_out> *>(ctx.Output(kIndex0)->GetData());
  auto calculate_input = AllocateFftBuffer<std::complex<T_out>>(params.calculate_count);
  CUST_KERNEL_CHECK_NULLPTR(ctx, calculate_input, KERNEL_STATUS_PARAM_INVALID, "FFT allocation failed.");
  ShapeCopy<T_in, std::complex<T_out>>(input_ptr, calculate_input.get(), params.input_shape, params.calculate_shape);
  PocketFFTC2C<T_out>(calculate_input.get(), output_ptr, params.forward, static_cast<T_out>(params.norm_weight),
                      params.calculate_shape, params.axes);
  return KERNEL_STATUS_OK;
}

template <typename T_in, typename T_out>
uint32_t FFTBaseCpuKernel::FFTBaseCompute(CpuKernelContext &ctx) {
  const auto op_name = GetOpName(ctx);
  if (op_name == kRFFT || op_name == kIHFFT) {
    return FFTBaseComputeR2C<T_in, T_out>(ctx);
  }
  if (op_name == kIRFFT || op_name == kHFFT) {
    return FFTBaseComputeC2R<T_in, T_out>(ctx);
  }
  return FFTBaseComputeC2C<T_in, T_out>(ctx);
}

uint32_t FFTBaseCpuKernel::Compute(CpuKernelContext &ctx) {
  CUST_KERNEL_HANDLE_ERROR(ctx, NormalCheck(ctx, 1, 1), "FFT input or output validation failed.");
  const auto input_type = ctx.Input(kIndex0)->GetDataType();
  const auto output_type = ctx.Output(kIndex0)->GetDataType();
  std::map<int, std::map<int, std::function<uint32_t(CpuKernelContext &)>>> calls;
  calls[DT_INT16][DT_COMPLEX64] = FFTBaseCompute<int16_t, float>;
  calls[DT_INT32][DT_COMPLEX64] = FFTBaseCompute<int32_t, float>;
  calls[DT_INT64][DT_COMPLEX64] = FFTBaseCompute<int64_t, float>;
  calls[DT_BFLOAT16][DT_COMPLEX64] = FFTBaseCompute<bfloat16, float>;
  calls[DT_FLOAT16][DT_COMPLEX64] = FFTBaseCompute<Eigen::half, float>;
  calls[DT_FLOAT][DT_COMPLEX64] = FFTBaseCompute<float, float>;
  calls[DT_DOUBLE][DT_COMPLEX128] = FFTBaseCompute<double, double>;
  calls[DT_COMPLEX64][DT_COMPLEX64] = FFTBaseComputeC2C<complex64, float>;
  calls[DT_COMPLEX128][DT_COMPLEX128] = FFTBaseComputeC2C<complex128, double>;
  calls[DT_INT16][DT_FLOAT] = FFTBaseCompute<int16_t, float>;
  calls[DT_INT32][DT_FLOAT] = FFTBaseCompute<int32_t, float>;
  calls[DT_INT64][DT_FLOAT] = FFTBaseCompute<int64_t, float>;
  calls[DT_BFLOAT16][DT_FLOAT] = FFTBaseCompute<bfloat16, float>;
  calls[DT_FLOAT16][DT_FLOAT] = FFTBaseCompute<Eigen::half, float>;
  calls[DT_FLOAT][DT_FLOAT] = FFTBaseCompute<float, float>;
  calls[DT_DOUBLE][DT_DOUBLE] = FFTBaseCompute<double, double>;
  calls[DT_COMPLEX64][DT_FLOAT] = FFTBaseComputeC2R<complex64, float>;
  calls[DT_COMPLEX128][DT_DOUBLE] = FFTBaseComputeC2R<complex128, double>;
  CUST_KERNEL_CHECK_FALSE(ctx, calls.count(input_type) != 0 && calls.at(input_type).count(output_type) != 0,
                          KERNEL_STATUS_PARAM_INVALID, "FFT input or output data type is unsupported.");
  return calls.at(input_type).at(output_type)(ctx);
}

REGISTER_MS_CPU_KERNEL(kFFT, FFTBaseCpuKernel);
REGISTER_MS_CPU_KERNEL(kIFFT, FFTBaseCpuKernel);
REGISTER_MS_CPU_KERNEL(kRFFT, FFTBaseCpuKernel);
REGISTER_MS_CPU_KERNEL(kIRFFT, FFTBaseCpuKernel);
REGISTER_MS_CPU_KERNEL(kHFFT, FFTBaseCpuKernel);
REGISTER_MS_CPU_KERNEL(kIHFFT, FFTBaseCpuKernel);
}  // namespace aicpu
