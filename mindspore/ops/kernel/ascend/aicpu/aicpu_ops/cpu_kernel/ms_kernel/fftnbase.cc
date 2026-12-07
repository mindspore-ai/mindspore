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
#include <array>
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

uint32_t FFTNBaseCpuKernel::ParseKernelParam(CpuKernelContext &ctx) {
  auto output_tensor = ctx.Output(0);
  output_type_ = output_tensor->GetDataType();
  auto input_tensor = ctx.Input(0);
  input_type_ = input_tensor->GetDataType();
  return kAicpuKernelStateSucess;
}

uint32_t FFTNBaseCpuKernel::FFTNGetInputs(CpuKernelContext &ctx) {
  op_name_ = GetOpName(ctx);
  tensor_shape_ = ctx.Input(kIndex0)->GetTensorShape()->GetDimSizes();

  const auto *s_tensor = ctx.Input(kFftSIndex);
  if (s_tensor != nullptr && CpuKernelUtils::GetTensorName(s_tensor) != kInputSName) {
    s_tensor = nullptr;
  }
  const auto *axis_tensor = ctx.Input(kFftDimIndex - (s_tensor == nullptr));
  if (axis_tensor != nullptr && CpuKernelUtils::GetTensorName(axis_tensor) != kInputDimName) {
    axis_tensor = nullptr;
  }
  const auto *norm_tensor = ctx.Input(kFftNormIndex - (s_tensor == nullptr));
  norm_ = NormMode::BACKWARD;
  if (norm_tensor != nullptr && CpuKernelUtils::GetTensorName(norm_tensor) == kInputNormName) {
    norm_ = static_cast<NormMode>(static_cast<const int64_t *>(norm_tensor->GetData())[0]);
  }

  s_.clear();
  dim_.clear();
  CUST_KERNEL_CHECK_FALSE(ctx, GetFftAxesAndLengths(tensor_shape_, axis_tensor, s_tensor, &dim_, &s_),
                          KERNEL_STATUS_PARAM_INVALID, "FFTN axes or transform lengths are invalid.");
  const std::array<const char *, 4> inverse_ops{kHFFT2, kHFFTN, kIRFFT2, kIRFFTN};
  if (s_tensor == nullptr && std::find(inverse_ops.begin(), inverse_ops.end(), op_name_) != inverse_ops.end()) {
    CUST_KERNEL_CHECK_FALSE(ctx, MulWithoutOverflow(ctx, s_.back() - 1, kOnesideDivisor, s_.back()),
                            KERNEL_STATUS_PARAM_INVALID, "FFTN inverse transform length is too large.");
  }

  calculate_shape_ = tensor_shape_;
  for (size_t i = 0; i < dim_.size(); ++i) {
    calculate_shape_[dim_[i]] = s_[i];
  }
  CUST_KERNEL_CHECK_FALSE(
    ctx,
    std::all_of(tensor_shape_.begin(), tensor_shape_.end(), [](int64_t dim) { return dim > 0; }) &&
      GetFftElementCount(ctx, calculate_shape_, &calculate_element_nums_) && GetFftElementCount(ctx, s_, &fft_nums_),
    KERNEL_STATUS_PARAM_INVALID, "FFTN transform dimensions are invalid or too large.");
  auto output_shape = calculate_shape_;
  if (op_name_ == kIHFFT2 || op_name_ == kIHFFTN || op_name_ == kRFFT2 || op_name_ == kRFFTN) {
    output_shape[dim_.back()] = s_.back() / kOnesideDivisor + 1;
  }
  CUST_KERNEL_CHECK_FALSE(ctx,
                          ctx.Output(kIndex0)->GetTensorShape()->GetDimSizes() == output_shape &&
                            CheckFftTensorSize(ctx.Input(kIndex0)) && CheckFftTensorSize(ctx.Output(kIndex0)),
                          KERNEL_STATUS_PARAM_INVALID, "FFTN tensor sizes do not match the transform shape.");
  forward_ = IsForwardOp(op_name_);
  norm_weight_ = GetNormalized(fft_nums_, norm_, forward_);
  return KERNEL_STATUS_OK;
}

template <typename T_in, typename T_out>
bool FFTNBaseComputeC2C(CpuKernelContext &ctx, bool forward, double norm_weight, int64_t calculate_element_nums,
                        std::vector<int64_t> tensor_shape, std::vector<int64_t> calculate_shape,
                        std::vector<int64_t> dim) {
  auto input_ptr = reinterpret_cast<T_in *>(ctx.Input(kIndex0)->GetData());
  auto output_ptr = reinterpret_cast<std::complex<T_out> *>(ctx.Output(kIndex0)->GetData());

  T_out fct = static_cast<T_out>(norm_weight);

  // Allocate temporary memory of the required type and size and copy the input into this space.
  std::complex<T_out> *calculate_input =
    static_cast<std::complex<T_out> *>(malloc(sizeof(std::complex<T_out>) * calculate_element_nums));
  auto ret = memset_s(calculate_input, sizeof(std::complex<T_out>) * calculate_element_nums, 0,
                      sizeof(std::complex<T_out>) * calculate_element_nums);
  if (ret != EOK) {
    free(calculate_input);
    CUST_AICPU_LOGE(ctx, "memset_s failed.");
    return KERNEL_STATUS_PARAM_INVALID;
  }

  ShapeCopy<T_in, std::complex<T_out>>(input_ptr, calculate_input, tensor_shape, calculate_shape);

  // Run FFT according to parameters
  PocketFFTC2C<T_out>(calculate_input, output_ptr, forward, fct, calculate_shape, dim);

  // Release temporary memory
  free(calculate_input);
  calculate_input = nullptr;
  return KERNEL_STATUS_OK;
}

template <typename T_in, typename T_out>
bool FFTNBaseComputeC2R(CpuKernelContext &ctx, bool forward, double norm_weight, int64_t calculate_element_nums_,
                        std::vector<int64_t> tensor_shape_, std::vector<int64_t> calculate_shape_,
                        std::vector<int64_t> dim_) {
  auto input_ptr = reinterpret_cast<T_in *>(ctx.Input(kIndex0)->GetData());
  auto output_ptr = reinterpret_cast<T_out *>(ctx.Output(kIndex0)->GetData());
  auto op_name_ = GetOpName(ctx);

  T_out fct = static_cast<T_out>(norm_weight);

  // Allocate temporary memory of the required type and size and copy the input into this space.
  std::complex<T_out> *calculate_input =
    static_cast<std::complex<T_out> *>(malloc(sizeof(std::complex<T_out>) * calculate_element_nums_));
  auto ret = memset_s(calculate_input, sizeof(std::complex<T_out>) * calculate_element_nums_, 0,
                      sizeof(std::complex<T_out>) * calculate_element_nums_);
  if (ret != EOK) {
    free(calculate_input);
    CUST_AICPU_LOGE(ctx, "memset_s failed.");
    return KERNEL_STATUS_PARAM_INVALID;
  }

  ShapeCopy<T_in, std::complex<T_out>>(input_ptr, calculate_input, tensor_shape_, calculate_shape_);

  if (op_name_ == kHFFT2 || op_name_ == kHFFTN) {
    std::transform(calculate_input, calculate_input + calculate_element_nums_, calculate_input,
                   [](std::complex<T_out> x) { return std::conj(x); });
    forward = !forward;
  }
  // Run FFT according to parameters
  PocketFFTC2R<T_out>(calculate_input, output_ptr, forward, fct, calculate_shape_, dim_);

  // Release temporary memory
  free(calculate_input);
  calculate_input = nullptr;
  return KERNEL_STATUS_OK;
}

template <typename T_in, typename T_out>
bool FFTNBaseComputeR2C(CpuKernelContext &ctx, bool forward, double norm_weight, int64_t calculate_element_nums_,
                        std::vector<int64_t> tensor_shape_, std::vector<int64_t> calculate_shape_,
                        std::vector<int64_t> dim_) {
  auto input_ptr = reinterpret_cast<T_in *>(ctx.Input(kIndex0)->GetData());
  auto output_ptr = reinterpret_cast<std::complex<T_out> *>(ctx.Output(kIndex0)->GetData());
  auto op_name_ = GetOpName(ctx);

  T_out fct = static_cast<T_out>(norm_weight);

  // Allocate temporary memory of the required type and size and copy the input into this space.
  T_out *calculate_input = static_cast<T_out *>(malloc(sizeof(T_out) * calculate_element_nums_));
  auto ret =
    memset_s(calculate_input, sizeof(T_out) * calculate_element_nums_, 0, sizeof(T_out) * calculate_element_nums_);
  if (ret != EOK) {
    free(calculate_input);
    CUST_AICPU_LOGE(ctx, "memset_s failed.");
    return KERNEL_STATUS_PARAM_INVALID;
  }

  ShapeCopy<T_in, T_out>(input_ptr, calculate_input, tensor_shape_, calculate_shape_);

  // Run FFT according to parameters
  PocketFFTR2C<T_out>(calculate_input, output_ptr, forward, fct, calculate_shape_, dim_);

  if (op_name_ == kIHFFT2 || op_name_ == kIHFFTN) {
    std::transform(output_ptr, output_ptr + ctx.Output(kIndex0)->NumElements(), output_ptr,
                   [](std::complex<T_out> x) { return std::conj(x); });
  }
  // Release temporary memory
  free(calculate_input);
  calculate_input = nullptr;
  return KERNEL_STATUS_OK;
}

template <typename T_in, typename T_out>
uint32_t FFTNBaseCompute(CpuKernelContext &ctx, bool forward, double norm_weight, int64_t calculate_element_nums_,
                         std::vector<int64_t> tensor_shape_, std::vector<int64_t> calculate_shape_,
                         std::vector<int64_t> dim_) {
  auto op_name_ = GetOpName(ctx);
  if (op_name_ == kIHFFT2 || op_name_ == kIHFFTN) {
    forward = !forward;
    FFTNBaseComputeR2C<T_in, T_out>(ctx, forward, norm_weight, calculate_element_nums_, tensor_shape_, calculate_shape_,
                                    dim_);
  }
  if (op_name_ == kRFFT2 || op_name_ == kRFFTN) {
    FFTNBaseComputeR2C<T_in, T_out>(ctx, forward, norm_weight, calculate_element_nums_, tensor_shape_, calculate_shape_,
                                    dim_);
  }
  if (op_name_ == kHFFT2 || op_name_ == kHFFTN || op_name_ == kIRFFT2 || op_name_ == kIRFFTN) {
    FFTNBaseComputeC2R<T_in, T_out>(ctx, forward, norm_weight, calculate_element_nums_, tensor_shape_, calculate_shape_,
                                    dim_);
  }
  if (op_name_ == kFFT2 || op_name_ == kIFFT2 || op_name_ == kFFTN || op_name_ == kIFFTN) {
    FFTNBaseComputeC2C<T_in, T_out>(ctx, forward, norm_weight, calculate_element_nums_, tensor_shape_, calculate_shape_,
                                    dim_);
  }
  return KERNEL_STATUS_OK;
};

uint32_t FFTNBaseCpuKernel::Compute(CpuKernelContext &ctx) {
  CUST_KERNEL_HANDLE_ERROR(ctx, NormalCheck(ctx, 1, 1), "FFTN input or output check failed.");
  ParseKernelParam(ctx);
  CUST_KERNEL_HANDLE_ERROR(ctx, FFTNGetInputs(ctx), "FFTN parameter check failed.");
  std::map<int, std::map<int, std::function<uint32_t(CpuKernelContext &, bool, double, int64_t, std::vector<int64_t>,
                                                     std::vector<int64_t>, std::vector<int64_t>)>>>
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
  return calls[input_type_][output_type_](ctx, forward_, norm_weight_, calculate_element_nums_, tensor_shape_,
                                          calculate_shape_, dim_);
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
