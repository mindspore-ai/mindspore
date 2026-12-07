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

#include "cpu_kernel/ms_kernel/fftnbase.h"
#include "common/kernel_errcode.h"
#include "unsupported/Eigen/CXX11/Tensor"
#include "utils/kernel_util.h"
#if __has_include("context/common/cpu_kernel_utils.h")
#include "context/common/cpu_kernel_utils.h"
#else
#include "context/inc/cpu_kernel_utils.h"
#endif
#include "cpu_kernel/utils/fft_helper.h"
#include "mindapi/base/types.h"
#include "base/bfloat16.h"

namespace {
const char *const kInputSName = "s";
const char *const kInputDimName = "dim";
const char *const kInputNormName = "norm";
const char *kFFT2 = "FFT2";
const char *kIFFT2 = "IFFT2";
const char *kFFTN = "FFTN";
const char *kIFFTN = "IFFTN";
const char *kRFFT2 = "RFFT2";
const char *kIRFFT2 = "IRFFT2";
const char *kRFFTN = "RFFTN";
const char *kIRFFTN = "IRFFTN";
const char *kHFFT2 = "HFFT2";
const char *kIHFFT2 = "IHFFT2";
const char *kHFFTN = "HFFTN";
const char *kIHFFTN = "IHFFTN";
constexpr int kOnesideDivisor = 2;

using complex64 = std::complex<float>;
using complex128 = std::complex<double>;

}  // namespace

namespace aicpu {

template <typename T_in, typename T_out>
uint32_t FFTNBaseComputeC2C(CpuKernelContext &ctx, bool forward, double norm_weight, int64_t calculate_element_nums,
                        const std::vector<int64_t> &tensor_shape, const std::vector<int64_t> &calculate_shape,
                        const std::vector<int64_t> &dim) {
  auto input_ptr = reinterpret_cast<T_in *>(ctx.Input(kIndex0)->GetData());
  auto output_ptr = reinterpret_cast<std::complex<T_out> *>(ctx.Output(kIndex0)->GetData());

  T_out fct = static_cast<T_out>(norm_weight);

  auto buffer = AllocateFftBuffer<std::complex<T_out>>(calculate_element_nums);
  CUST_KERNEL_CHECK_NULLPTR(ctx, buffer.get(), KERNEL_STATUS_PARAM_INVALID, "FFTN allocation failed.");
  auto *calculate_input = buffer.get();

  ShapeCopy<T_in, std::complex<T_out>>(input_ptr, calculate_input, tensor_shape, calculate_shape);

  // Run FFT according to parameters
  PocketFFTC2C<T_out>(calculate_input, output_ptr, forward, fct, calculate_shape, dim);

  return KERNEL_STATUS_OK;
}

template <typename T_in, typename T_out>
uint32_t FFTNBaseComputeC2R(CpuKernelContext &ctx, bool forward, double norm_weight, int64_t calculate_element_nums_,
                        const std::vector<int64_t> &tensor_shape_, const std::vector<int64_t> &calculate_shape_,
                        const std::vector<int64_t> &dim_) {
  auto input_ptr = reinterpret_cast<T_in *>(ctx.Input(kIndex0)->GetData());
  auto output_ptr = reinterpret_cast<T_out *>(ctx.Output(kIndex0)->GetData());
  auto op_name_ = GetOpName(ctx);

  T_out fct = static_cast<T_out>(norm_weight);

  auto buffer = AllocateFftBuffer<std::complex<T_out>>(calculate_element_nums_);
  CUST_KERNEL_CHECK_NULLPTR(ctx, buffer.get(), KERNEL_STATUS_PARAM_INVALID, "FFTN allocation failed.");
  auto *calculate_input = buffer.get();

  ShapeCopy<T_in, std::complex<T_out>>(input_ptr, calculate_input, tensor_shape_, calculate_shape_);

  if (op_name_ == kHFFT2 || op_name_ == kHFFTN) {
    std::transform(calculate_input, calculate_input + calculate_element_nums_, calculate_input,
                   [](std::complex<T_out> x) { return std::conj(x); });
    forward = !forward;
  }
  // Run FFT according to parameters
  PocketFFTC2R<T_out>(calculate_input, output_ptr, forward, fct, calculate_shape_, dim_);

  return KERNEL_STATUS_OK;
}

template <typename T_in, typename T_out>
uint32_t FFTNBaseComputeR2C(CpuKernelContext &ctx, bool forward, double norm_weight, int64_t calculate_element_nums_,
                        const std::vector<int64_t> &tensor_shape_, const std::vector<int64_t> &calculate_shape_,
                        const std::vector<int64_t> &dim_) {
  auto input_ptr = reinterpret_cast<T_in *>(ctx.Input(kIndex0)->GetData());
  auto output_ptr = reinterpret_cast<std::complex<T_out> *>(ctx.Output(kIndex0)->GetData());
  auto op_name_ = GetOpName(ctx);

  T_out fct = static_cast<T_out>(norm_weight);

  auto buffer = AllocateFftBuffer<T_out>(calculate_element_nums_);
  CUST_KERNEL_CHECK_NULLPTR(ctx, buffer.get(), KERNEL_STATUS_PARAM_INVALID, "FFTN allocation failed.");
  auto *calculate_input = buffer.get();

  ShapeCopy<T_in, T_out>(input_ptr, calculate_input, tensor_shape_, calculate_shape_);

  // Run FFT according to parameters
  PocketFFTR2C<T_out>(calculate_input, output_ptr, forward, fct, calculate_shape_, dim_);

  if (op_name_ == kIHFFT2 || op_name_ == kIHFFTN) {
    std::transform(output_ptr, output_ptr + ctx.Output(kIndex0)->NumElements(), output_ptr,
                   [](std::complex<T_out> x) { return std::conj(x); });
  }
  return KERNEL_STATUS_OK;
}

template <typename T_in, typename T_out>
uint32_t FFTNBaseCompute(CpuKernelContext &ctx, bool forward, double norm_weight, int64_t calculate_element_nums_,
                         const std::vector<int64_t> &tensor_shape_, const std::vector<int64_t> &calculate_shape_,
                         const std::vector<int64_t> &dim_) {
  const auto op_name = GetOpName(ctx);
  if (op_name == kIHFFT2 || op_name == kIHFFTN || op_name == kRFFT2 || op_name == kRFFTN) {
    const bool real_forward = op_name == kIHFFT2 || op_name == kIHFFTN ? !forward : forward;
    return FFTNBaseComputeR2C<T_in, T_out>(ctx, real_forward, norm_weight, calculate_element_nums_, tensor_shape_,
                                          calculate_shape_, dim_);
  }
  if (op_name == kHFFT2 || op_name == kHFFTN || op_name == kIRFFT2 || op_name == kIRFFTN) {
    return FFTNBaseComputeC2R<T_in, T_out>(ctx, forward, norm_weight, calculate_element_nums_, tensor_shape_,
                                          calculate_shape_, dim_);
  }
  return FFTNBaseComputeC2C<T_in, T_out>(ctx, forward, norm_weight, calculate_element_nums_, tensor_shape_,
                                        calculate_shape_, dim_);
}

uint32_t FFTNBaseCpuKernel::Compute(CpuKernelContext &ctx) {
  CUST_KERNEL_HANDLE_ERROR(ctx, NormalCheck(ctx, 1, 1), "FFTN input or output validation failed.");
  const auto op_name = GetOpName(ctx);
  const auto input_shape = ctx.Input(kIndex0)->GetTensorShape()->GetDimSizes();
  const auto *s_tensor = ctx.Input(kFftSIndex);
  if (s_tensor != nullptr && CpuKernelUtils::GetTensorName(s_tensor) != kInputSName) {
    s_tensor = nullptr;
  }
  const auto *axis_tensor = ctx.Input(kFftDimIndex - (s_tensor == nullptr));
  if (axis_tensor != nullptr && CpuKernelUtils::GetTensorName(axis_tensor) != kInputDimName) {
    axis_tensor = nullptr;
  }
  const auto *norm_tensor = ctx.Input(kFftNormIndex - (s_tensor == nullptr) - (axis_tensor == nullptr));
  int64_t norm = NormMode::BACKWARD;
  if (norm_tensor != nullptr && CpuKernelUtils::GetTensorName(norm_tensor) == kInputNormName) {
    CUST_KERNEL_CHECK_FALSE(ctx, GetInt64Scalar(norm_tensor, &norm), KERNEL_STATUS_PARAM_INVALID,
                            "FFTN norm must be an int64 scalar.");
  }

  std::vector<int64_t> axes;
  std::vector<int64_t> lengths;
  CUST_KERNEL_CHECK_FALSE(ctx, GetFftAxesAndLengths(input_shape, axis_tensor, s_tensor, &axes, &lengths),
                          KERNEL_STATUS_PARAM_INVALID, "FFTN axes and transform lengths are invalid.");
  if (s_tensor == nullptr && (op_name == kHFFT2 || op_name == kHFFTN || op_name == kIRFFT2 || op_name == kIRFFTN)) {
    CUST_KERNEL_CHECK_FALSE(ctx,
                            MulWithoutOverflow(ctx, lengths.back() - 1, kOnesideDivisor, lengths.back()),
                            KERNEL_STATUS_PARAM_INVALID, "FFTN inverse transform length is too large.");
  }
  auto calculate_shape = input_shape;
  for (size_t i = 0; i < axes.size(); ++i) {
    calculate_shape[axes[i]] = lengths[i];
  }
  int64_t calculate_count;
  int64_t fft_count;
  int64_t input_count;
  CUST_KERNEL_CHECK_FALSE(ctx,
                          GetFftElementCount(ctx, input_shape, &input_count) &&
                            GetFftElementCount(ctx, calculate_shape, &calculate_count) &&
                            GetFftElementCount(ctx, lengths, &fft_count),
                          KERNEL_STATUS_PARAM_INVALID, "FFTN transform dimensions are invalid or too large.");
  auto output_shape = calculate_shape;
  if (op_name == kIHFFT2 || op_name == kIHFFTN || op_name == kRFFT2 || op_name == kRFFTN) {
    output_shape[axes.back()] = lengths.back() / kOnesideDivisor + 1;
  }
  CUST_KERNEL_CHECK_FALSE(ctx,
                          ctx.Output(kIndex0)->GetTensorShape()->GetDimSizes() == output_shape &&
                            CheckFftTensorSize(ctx.Input(kIndex0)) && CheckFftTensorSize(ctx.Output(kIndex0)),
                          KERNEL_STATUS_PARAM_INVALID, "FFTN tensor sizes do not match the transform shape.");
  const auto input_type = ctx.Input(kIndex0)->GetDataType();
  const auto output_type = ctx.Output(kIndex0)->GetDataType();
  const auto forward = IsForwardOp(op_name);
  const auto norm_weight = GetNormalized(fft_count, static_cast<NormMode>(norm), forward);
  std::map<int, std::map<int, std::function<uint32_t(CpuKernelContext &, bool, double, int64_t,
                                                     const std::vector<int64_t> &, const std::vector<int64_t> &,
                                                     const std::vector<int64_t> &)>>>
    calls;
  calls[DT_INT16][DT_COMPLEX64] = FFTNBaseCompute<int16_t, float>;
  calls[DT_INT32][DT_COMPLEX64] = FFTNBaseCompute<int32_t, float>;
  calls[DT_INT64][DT_COMPLEX64] = FFTNBaseCompute<int64_t, float>;
  calls[DT_BFLOAT16][DT_COMPLEX64] = FFTNBaseCompute<bfloat16, float>;
  calls[DT_FLOAT16][DT_COMPLEX64] = FFTNBaseCompute<Eigen::half, float>;
  calls[DT_FLOAT][DT_COMPLEX64] = FFTNBaseCompute<float, float>;
  calls[DT_DOUBLE][DT_COMPLEX128] = FFTNBaseCompute<double, double>;
  calls[DT_COMPLEX64][DT_COMPLEX64] = FFTNBaseComputeC2C<complex64, float>;
  calls[DT_COMPLEX128][DT_COMPLEX128] = FFTNBaseComputeC2C<complex128, double>;
  calls[DT_INT16][DT_FLOAT] = FFTNBaseCompute<int16_t, float>;
  calls[DT_INT32][DT_FLOAT] = FFTNBaseCompute<int32_t, float>;
  calls[DT_INT64][DT_FLOAT] = FFTNBaseCompute<int64_t, float>;
  calls[DT_BFLOAT16][DT_FLOAT] = FFTNBaseCompute<bfloat16, float>;
  calls[DT_FLOAT16][DT_FLOAT] = FFTNBaseCompute<Eigen::half, float>;
  calls[DT_FLOAT][DT_FLOAT] = FFTNBaseCompute<float, float>;
  calls[DT_DOUBLE][DT_DOUBLE] = FFTNBaseCompute<double, double>;
  calls[DT_COMPLEX64][DT_FLOAT] = FFTNBaseComputeC2R<complex64, float>;
  calls[DT_COMPLEX128][DT_DOUBLE] = FFTNBaseComputeC2R<complex128, double>;
  CUST_KERNEL_CHECK_FALSE(ctx, calls.count(input_type) != 0 && calls.at(input_type).count(output_type) != 0,
                          KERNEL_STATUS_PARAM_INVALID, "FFTN input or output data type is unsupported.");
  return calls.at(input_type).at(output_type)(ctx, forward, norm_weight, calculate_count, input_shape, calculate_shape,
                                             axes);
}

REGISTER_MS_CPU_KERNEL(kFFT2, FFTNBaseCpuKernel);
REGISTER_MS_CPU_KERNEL(kIFFT2, FFTNBaseCpuKernel);
REGISTER_MS_CPU_KERNEL(kFFTN, FFTNBaseCpuKernel);
REGISTER_MS_CPU_KERNEL(kIFFTN, FFTNBaseCpuKernel);

REGISTER_MS_CPU_KERNEL(kHFFT2, FFTNBaseCpuKernel);
REGISTER_MS_CPU_KERNEL(kIHFFT2, FFTNBaseCpuKernel);
REGISTER_MS_CPU_KERNEL(kHFFTN, FFTNBaseCpuKernel);
REGISTER_MS_CPU_KERNEL(kIHFFTN, FFTNBaseCpuKernel);

REGISTER_MS_CPU_KERNEL(kRFFT2, FFTNBaseCpuKernel);
REGISTER_MS_CPU_KERNEL(kIRFFT2, FFTNBaseCpuKernel);
REGISTER_MS_CPU_KERNEL(kRFFTN, FFTNBaseCpuKernel);
REGISTER_MS_CPU_KERNEL(kIRFFTN, FFTNBaseCpuKernel);
}  // namespace aicpu
