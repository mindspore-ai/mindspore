/**
 * Copyright 2021 Huawei Technologies Co., Ltd.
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
#include "cpu_kernel/ms_kernel/bias_add.h"
#include "cpu_kernel/ms_kernel/bias_add_index.h"

#include <algorithm>
#include <cinttypes>
#include <string>
#include "iomanip"
#include "iostream"

#if __has_include("context/common/cpu_kernel_utils.h")
#include "context/common/cpu_kernel_utils.h"
#else
#include "context/inc/cpu_kernel_utils.h"
#endif
#include "inc/kernel_log.h"
#if __has_include("context/utils/status.h")
#include "context/utils/status.h"
#else
#include "context/common/status.h"
#endif
#include "include/securec.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace aicpu {
namespace {
const char *kBiasAdd = "BiasAdd";
constexpr int64_t kParallelDataNum = 32 * 1024;

int64_t GetParallelGrainSize(CpuKernelContext &ctx, int64_t size) {
  constexpr int64_t kParallelDataNumMid = 256 * 1024;
  const uint32_t cpu_num = CpuKernelUtils::GetCPUNum(ctx);
  uint32_t max_core_num = cpu_num > kResvCpuNum ? cpu_num - kResvCpuNum : 1U;
  if (size <= kParallelDataNumMid) {
    max_core_num = std::min(max_core_num, 4U);
  }
  return std::max<int64_t>(1, size / max_core_num);
}
}  // namespace

uint32_t BiasAddCpuKernel::Compute(CpuKernelContext &ctx) {
  if (NormalMathCheck(ctx) != KERNEL_STATUS_OK) {
    return KERNEL_STATUS_PARAM_INVALID;
  }
  Tensor *input_0 = ctx.Input(kFirstInputIndex);
  Tensor *input_1 = ctx.Input(kSecondInputIndex);
  Tensor *output = ctx.Output(kFirstOutputIndex);
  auto data_type = static_cast<DataType>(input_0->GetDataType());
  if (output->GetDataType() != input_0->GetDataType()) {
    CUST_KERNEL_LOG_ERROR(ctx, "[%s] Output dtype [%d] does not match input dtype [%d].", ctx.GetOpType().c_str(),
                          output->GetDataType(), input_0->GetDataType());
    return KERNEL_STATUS_PARAM_INVALID;
  }
  auto input_shape_X = input_0->GetTensorShape();
  auto input_shape_B = input_1->GetTensorShape();
  auto output_shape = output->GetTensorShape();
  CUST_KERNEL_CHECK_NULLPTR(ctx, input_shape_X, KERNEL_STATUS_PARAM_INVALID, "Get input[0] tensor shape failed.");
  CUST_KERNEL_CHECK_NULLPTR(ctx, input_shape_B, KERNEL_STATUS_PARAM_INVALID, "Get input[1] tensor shape failed.");
  CUST_KERNEL_CHECK_NULLPTR(ctx, output_shape, KERNEL_STATUS_PARAM_INVALID, "Get output[0] tensor shape failed.");
  if (input_shape_B->GetDims() != 1) {
    CUST_KERNEL_LOG_ERROR(ctx, "bias should be 1-D.");
    return KERNEL_STATUS_PARAM_INVALID;
  }
  if (input_shape_X->GetDims() < 2) {
    CUST_KERNEL_LOG_ERROR(ctx, "Input tensor must be at least 2D");
    return KERNEL_STATUS_PARAM_INVALID;
  }
  switch (data_type) {
    case DT_FLOAT16:
      return BiasAddCompute<Eigen::half>(ctx);
    case DT_FLOAT:
      return BiasAddCompute<float>(ctx);
    case DT_DOUBLE:
      return BiasAddCompute<double>(ctx);
    case DT_INT8:
      return BiasAddCompute<int8_t>(ctx);
    case DT_INT16:
      return BiasAddCompute<int16_t>(ctx);
    case DT_INT32:
      return BiasAddCompute<int32_t>(ctx);
    case DT_INT64:
      return BiasAddCompute<int64_t>(ctx);
    case DT_UINT8:
      return BiasAddCompute<uint8_t>(ctx);
    case DT_UINT16:
      return BiasAddCompute<uint16_t>(ctx);
    case DT_UINT32:
      return BiasAddCompute<uint32_t>(ctx);
    case DT_UINT64:
      return BiasAddCompute<uint64_t>(ctx);
    case DT_COMPLEX64:
      return BiasAddCompute<std::complex<std::float_t>>(ctx);
    case DT_COMPLEX128:
      return BiasAddCompute<std::complex<std::double_t>>(ctx);
    default:
      CUST_KERNEL_LOG_ERROR(ctx, "[%s] Data type of input is not support, input data type is [%s].",
                            ctx.GetOpType().c_str(), DTypeStr(data_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }
}

template <typename T>
uint32_t BiasAddCpuKernel::BiasAddCompute(CpuKernelContext &ctx) {
  BCalcInfo calc_info;
  calc_info.input_0 = ctx.Input(kFirstInputIndex);
  calc_info.input_1 = ctx.Input(kSecondInputIndex);
  calc_info.output = ctx.Output(kFirstOutputIndex);
  auto attr_data_format = ctx.GetAttr("data_format");
  const std::string str_format = (attr_data_format == nullptr) ? "NHWC" : attr_data_format->GetString();
  const bool is_nchw = str_format == "NCHW";
  if (!is_nchw && str_format != "NHWC") {
    CUST_KERNEL_LOG_ERROR(ctx, "For BiasAdd, 'data_format' should be `NHWC` or `NCHW`, but got [%s].",
                          str_format.c_str());
    return KERNEL_STATUS_PARAM_INVALID;
  }
  const auto dims = calc_info.input_0->GetTensorShape()->GetDimSizes();
  const int64_t channels = is_nchw ? dims[1] : dims.back();
  if (calc_info.input_1->NumElements() != channels) {
    CUST_KERNEL_LOG_ERROR(ctx, "The number of biases must match the channel dimension of the input tensor.");
    return KERNEL_STATUS_PARAM_INVALID;
  }

  const int64_t size = calc_info.input_0->NumElements();
  if (size < 0) {
    CUST_KERNEL_LOG_ERROR(ctx, "Input tensor element count must be non-negative, but got [%" PRId64 "].", size);
    return KERNEL_STATUS_PARAM_INVALID;
  }
  if (size == 0) {
    CUST_KERNEL_LOG_INFO(ctx, "[%s] Input is empty tensor.", ctx.GetOpType().c_str());
    return KERNEL_STATUS_OK;
  }
  const int64_t output_size = calc_info.output->NumElements();
  if (output_size != size) {
    CUST_KERNEL_LOG_ERROR(ctx, "Output element count [%" PRId64 "] does not match input element count [%" PRId64 "].",
                          output_size, size);
    return KERNEL_STATUS_PARAM_INVALID;
  }

  auto input_x = static_cast<const T *>(calc_info.input_0->GetData());
  auto input_bias = static_cast<const T *>(calc_info.input_1->GetData());
  auto output_y = static_cast<T *>(calc_info.output->GetData());
  CUST_KERNEL_CHECK_NULLPTR(ctx, input_x, KERNEL_STATUS_PARAM_INVALID, "Get input[0] data failed.");
  CUST_KERNEL_CHECK_NULLPTR(ctx, input_bias, KERNEL_STATUS_PARAM_INVALID, "Get input[1] data failed.");
  CUST_KERNEL_CHECK_NULLPTR(ctx, output_y, KERNEL_STATUS_PARAM_INVALID, "Get output[0] data failed.");

  if (is_nchw) {
    const auto bias_index = MakeNchwBiasIndex(size, dims[0], channels);
    auto add_nchw = [&](int64_t start, int64_t end) {
      for (int64_t i = start; i < end; ++i) {
        output_y[i] = input_x[i] + input_bias[bias_index(i)];
      }
    };
    if (size >= kParallelDataNum) {
      CUST_KERNEL_HANDLE_ERROR(ctx, CpuKernelUtils::ParallelFor(ctx, size, GetParallelGrainSize(ctx, size), add_nchw),
                               "Biasadd Compute failed.");
    } else {
      add_nchw(0, size);
    }
    return KERNEL_STATUS_OK;
  }
  if (size >= kParallelDataNum) {
    auto add_nhwc = [&](int64_t start, int64_t end) {
      for (int64_t i = start; i < end; ++i) {
        output_y[i] = input_x[i] + input_bias[i % channels];
      }
    };
    CUST_KERNEL_HANDLE_ERROR(ctx, CpuKernelUtils::ParallelFor(ctx, size, GetParallelGrainSize(ctx, size), add_nhwc),
                             "Biasadd Compute failed.");
  } else {
    for (int64_t i = 0; i < size; ++i) {
      output_y[i] = input_x[i] + input_bias[i % channels];
    }
  }
  return KERNEL_STATUS_OK;
}

REGISTER_MS_CPU_KERNEL(kBiasAdd, BiasAddCpuKernel);
}  // namespace aicpu
