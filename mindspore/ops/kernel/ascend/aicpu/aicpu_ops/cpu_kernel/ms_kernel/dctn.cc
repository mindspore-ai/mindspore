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

#include "cpu_kernel/ms_kernel/dctn.h"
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
const char *const kInputDimName = "axes";
const char *const kInputNormName = "norm";
const char *kDCTN = "DCTN";
const char *kIDCTN = "IDCTN";

constexpr double kDCTFactor = 2.0;
constexpr int64_t kNormFactor = 2;
constexpr int64_t kDCTType = 2;
constexpr int64_t kIDCTType = 3;

using complex64 = std::complex<float>;
using complex128 = std::complex<double>;

}  // namespace

namespace aicpu {

uint32_t DCTNCpuKernel::ParseKernelParam(CpuKernelContext &ctx) {
  auto output_tensor = ctx.Output(0);
  output_type_ = output_tensor->GetDataType();
  auto input_tensor = ctx.Input(0);
  input_type_ = input_tensor->GetDataType();
  return kAicpuKernelStateSucess;
}

uint32_t DCTNCpuKernel::DCTNGetInputs(CpuKernelContext &ctx) {
  op_name_ = GetOpName(ctx);
  tensor_shape_ = ctx.Input(kIndex0)->GetTensorShape()->GetDimSizes();
  dct_type_ = (op_name_ == kDCTN) ? kDCTType : kIDCTType;

  const auto *s_tensor = ctx.Input(kDCTSIndex);
  if (s_tensor != nullptr && CpuKernelUtils::GetTensorName(s_tensor) != kInputSName) {
    s_tensor = nullptr;
  }
  const auto *axis_tensor = ctx.Input(kDCTDimIndex - (s_tensor == nullptr));
  if (axis_tensor != nullptr && CpuKernelUtils::GetTensorName(axis_tensor) != kInputDimName) {
    axis_tensor = nullptr;
  }
  const auto *norm_tensor = ctx.Input(kDCTNormIndex - (s_tensor == nullptr));
  norm_ = NormMode::ORTHO;
  if (norm_tensor != nullptr && CpuKernelUtils::GetTensorName(norm_tensor) == kInputNormName) {
    norm_ = static_cast<NormMode>(static_cast<const int64_t *>(norm_tensor->GetData())[0]);
  }
  is_ortho_ = (norm_ == NormMode::ORTHO);

  s_.clear();
  dim_.clear();
  CUST_KERNEL_CHECK_FALSE(ctx, GetFftAxesAndLengths(tensor_shape_, axis_tensor, s_tensor, &dim_, &s_),
                          KERNEL_STATUS_PARAM_INVALID, "DCTN axes or transform lengths are invalid.");

  calculate_shape_ = tensor_shape_;
  for (size_t i = 0; i < dim_.size(); ++i) {
    calculate_shape_[dim_[i]] = s_[i];
  }
  CUST_KERNEL_CHECK_FALSE(
    ctx,
    std::all_of(tensor_shape_.begin(), tensor_shape_.end(), [](int64_t dim) { return dim > 0; }) &&
      GetFftElementCount(ctx, calculate_shape_, &calculate_element_nums_) && GetFftElementCount(ctx, s_, &fft_nums_),
    KERNEL_STATUS_PARAM_INVALID, "DCTN transform dimensions are invalid or too large.");
  const auto &output_shape = calculate_shape_;
  CUST_KERNEL_CHECK_FALSE(ctx,
                          ctx.Output(kIndex0)->GetTensorShape()->GetDimSizes() == output_shape &&
                            CheckFftTensorSize(ctx.Input(kIndex0)) && CheckFftTensorSize(ctx.Output(kIndex0)),
                          KERNEL_STATUS_PARAM_INVALID, "DCTN tensor sizes do not match the transform shape.");
  forward_ = IsForwardOp(op_name_);
  for (size_t i = 0; i < s_.size(); ++i) {
    CUST_KERNEL_CHECK_FALSE(ctx, MulWithoutOverflow(ctx, fft_nums_, kNormFactor, fft_nums_),
                            KERNEL_STATUS_PARAM_INVALID, "DCTN normalization size is too large.");
  }
  norm_weight_ = GetNormalized(fft_nums_, norm_, forward_);
  return KERNEL_STATUS_OK;
}

template <typename T_in, typename T_out>
uint32_t DCTNCompute(CpuKernelContext &ctx, int64_t dct_type, double norm_weight, int64_t calculate_element_nums,
                     std::vector<int64_t> tensor_shape, std::vector<int64_t> calculate_shape, std::vector<int64_t> dim,
                     bool is_ortho) {
  auto input_ptr = reinterpret_cast<T_in *>(ctx.Input(kIndex0)->GetData());
  auto output_ptr = reinterpret_cast<T_out *>(ctx.Output(kIndex0)->GetData());
  auto op_name_ = GetOpName(ctx);

  T_out fct = static_cast<T_out>(norm_weight);

  // Allocate temporary memory of the required type and size and copy the input into this space.
  T_out *calculate_input = static_cast<T_out *>(malloc(sizeof(T_out) * calculate_element_nums));
  auto ret =
    memset_s(calculate_input, sizeof(T_out) * calculate_element_nums, 0, sizeof(T_out) * calculate_element_nums);
  CUST_KERNEL_CHECK_FALSE(ctx, (ret == EOK), KERNEL_STATUS_PARAM_INVALID, "memset_s failed.");

  ShapeCopy<T_in, T_out>(input_ptr, calculate_input, tensor_shape, calculate_shape);

  // Run FFT according to parameters
  PocketFFTDCT<T_out>(calculate_input, output_ptr, dct_type, fct, calculate_shape, dim, is_ortho);

  // Release temporary memory
  free(calculate_input);
  calculate_input = nullptr;
  return KERNEL_STATUS_OK;
};

template <typename T_in, typename T_out>
uint32_t DCTNComputeComplex(CpuKernelContext &ctx, int64_t dct_type, double norm_weight, int64_t calculate_element_nums,
                            std::vector<int64_t> tensor_shape, std::vector<int64_t> calculate_shape,
                            std::vector<int64_t> dim, bool is_ortho) {
  auto input_ptr = reinterpret_cast<T_in *>(ctx.Input(kIndex0)->GetData());
  auto output_ptr = reinterpret_cast<T_in *>(ctx.Output(kIndex0)->GetData());
  auto op_name_ = GetOpName(ctx);

  T_out fct = static_cast<T_out>(norm_weight);

  // Allocate temporary memory of the required type and size and copy the input into this space.
  T_out *calculate_input_real = static_cast<T_out *>(malloc(sizeof(T_out) * calculate_element_nums));
  T_out *calculate_input_imag = static_cast<T_out *>(malloc(sizeof(T_out) * calculate_element_nums));
  auto ret_real =
    memset_s(calculate_input_real, sizeof(T_out) * calculate_element_nums, 0, sizeof(T_out) * calculate_element_nums);
  auto ret_imag =
    memset_s(calculate_input_imag, sizeof(T_out) * calculate_element_nums, 0, sizeof(T_out) * calculate_element_nums);
  CUST_KERNEL_CHECK_FALSE(ctx, (ret_real == EOK), KERNEL_STATUS_PARAM_INVALID, "memset_s failed.");
  CUST_KERNEL_CHECK_FALSE(ctx, (ret_imag == EOK), KERNEL_STATUS_PARAM_INVALID, "memset_s failed.");

  ShapeCopy<T_in, T_out>(input_ptr, calculate_input_real, tensor_shape, calculate_shape);
  ShapeCopy<T_in, T_out>(input_ptr, calculate_input_imag, tensor_shape, calculate_shape, false);

  // Run FFT according to parameters
  T_out *output_real = static_cast<T_out *>(malloc(sizeof(T_out) * calculate_element_nums));
  T_out *output_imag = static_cast<T_out *>(malloc(sizeof(T_out) * calculate_element_nums));
  PocketFFTDCT<T_out>(calculate_input_real, output_real, dct_type, fct, calculate_shape, dim, is_ortho);
  PocketFFTDCT<T_out>(calculate_input_imag, output_imag, dct_type, fct, calculate_shape, dim, is_ortho);

  for (int64_t i = 0; i < calculate_element_nums; ++i) {
    std::complex<T_out> temp_val{*(output_real + i), *(output_imag + i)};
    *(output_ptr + i) = temp_val;
  }

  // Release temporary memory
  free(calculate_input_real);
  free(calculate_input_imag);
  calculate_input_real = nullptr;
  calculate_input_imag = nullptr;
  return KERNEL_STATUS_OK;
};

uint32_t DCTNCpuKernel::Compute(CpuKernelContext &ctx) {
  CUST_KERNEL_HANDLE_ERROR(ctx, NormalCheck(ctx, kDCTSIndex, 1), "DCTN input or output check failed.");
  ParseKernelParam(ctx);
  CUST_KERNEL_HANDLE_ERROR(ctx, DCTNGetInputs(ctx), "DCTN parameter check failed.");
  std::map<int, std::map<int, std::function<uint32_t(CpuKernelContext &, int64_t, double, int64_t, std::vector<int64_t>,
                                                     std::vector<int64_t>, std::vector<int64_t>, bool)>>>
    calls;
  calls[DT_INT16][DT_FLOAT] = DCTNCompute<int16_t, float>;
  calls[DT_INT32][DT_FLOAT] = DCTNCompute<int32_t, float>;
  calls[DT_INT64][DT_FLOAT] = DCTNCompute<int64_t, float>;
  calls[DT_BFLOAT16][DT_FLOAT] = DCTNCompute<bfloat16, float>;
  calls[DT_FLOAT16][DT_FLOAT] = DCTNCompute<Eigen::half, float>;
  calls[DT_FLOAT][DT_FLOAT] = DCTNCompute<float, float>;
  calls[DT_DOUBLE][DT_DOUBLE] = DCTNCompute<double, double>;
  calls[DT_COMPLEX64][DT_COMPLEX64] = DCTNComputeComplex<complex64, float>;
  calls[DT_COMPLEX128][DT_COMPLEX128] = DCTNComputeComplex<complex128, double>;
  return calls[input_type_][output_type_](ctx, dct_type_, norm_weight_, calculate_element_nums_, tensor_shape_,
                                          calculate_shape_, dim_, is_ortho_);
}

REGISTER_MS_CPU_KERNEL(kDCTN, DCTNCpuKernel);
REGISTER_MS_CPU_KERNEL(kIDCTN, DCTNCpuKernel);
}  // namespace aicpu
