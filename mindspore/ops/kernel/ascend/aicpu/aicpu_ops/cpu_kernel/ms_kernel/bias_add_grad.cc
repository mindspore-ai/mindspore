/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2021. All rights reserved.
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
#include "cpu_kernel/ms_kernel/bias_add_grad.h"

#include <algorithm>
#include <cinttypes>
#include <iostream>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if __has_include("context/common/cpu_kernel_utils.h")
#include "context/common/cpu_kernel_utils.h"
#else
#include "context/inc/cpu_kernel_utils.h"
#endif
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const char *kBiasAddGrad = "BiasAddGrad";
const uint32_t kOutputNum = 1;
const uint32_t kInputNum = 1;
const size_t kDim2 = 2;
}  // namespace
namespace aicpu {
uint32_t BiasAddGradCpuKernel::Compute(CpuKernelContext &ctx) {
  // check params
  CUST_KERNEL_HANDLE_ERROR(ctx, NormalCheck(ctx, kInputNum, kOutputNum),
                           "BiasAddGrad check input and output number failed.");
  Tensor *input = ctx.Input(kFirstInputIndex);
  Tensor *output = ctx.Output(kFirstOutputIndex);
  if (output->GetDataType() != input->GetDataType()) {
    CUST_KERNEL_LOG_ERROR(ctx, "[%s] Output dtype [%d] does not match input dtype [%d].", ctx.GetOpType().c_str(),
                          output->GetDataType(), input->GetDataType());
    return KERNEL_STATUS_PARAM_INVALID;
  }
  // choose compute function depend on dataType
  auto data_type = static_cast<DataType>(ctx.Input(kFirstInputIndex)->GetDataType());
  switch (data_type) {
    case DT_FLOAT16:
      return BiasAddGradCompute<Eigen::half>(ctx);
    case DT_FLOAT:
      return BiasAddGradCompute<float>(ctx);
    case DT_DOUBLE:
      return BiasAddGradCompute<double>(ctx);
    case DT_INT8:
      return BiasAddGradCompute<int8_t>(ctx);
    case DT_INT16:
      return BiasAddGradCompute<int16_t>(ctx);
    case DT_INT32:
      return BiasAddGradCompute<int32_t>(ctx);
    case DT_INT64:
      return BiasAddGradCompute<int64_t>(ctx);
    case DT_UINT8:
      return BiasAddGradCompute<uint8_t>(ctx);
    case DT_UINT16:
      return BiasAddGradCompute<uint16_t>(ctx);
    case DT_UINT32:
      return BiasAddGradCompute<uint32_t>(ctx);
    case DT_UINT64:
      return BiasAddGradCompute<uint64_t>(ctx);
    case DT_COMPLEX64:
      return BiasAddGradCompute<std::complex<std::float_t>>(ctx);
    case DT_COMPLEX128:
      return BiasAddGradCompute<std::complex<std::double_t>>(ctx);
    default:
      CUST_KERNEL_LOG_ERROR(ctx, "[%s] Data type of input is not support, input data type is [%s].",
                            ctx.GetOpType().c_str(), DTypeStr(data_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }
}

template <typename T>
uint32_t BiasAddGradCpuKernel::BiasAddGradCompute(CpuKernelContext &ctx) {
  Tensor *input = ctx.Input(kFirstInputIndex);
  Tensor *output = ctx.Output(kFirstOutputIndex);

  CUST_KERNEL_LOG_DEBUG(ctx,
                        "[DEBUG] [%s] Input data NumElements is [%llu]"
                        "output data NumElements is [%llu].",
                        ctx.GetOpType().c_str(), input->NumElements(), output->NumElements());
  CUST_KERNEL_LOG_DEBUG(ctx,
                        "[DEBUG] [%s] Input data size is [%llu]"
                        "output data size is [%llu].",
                        ctx.GetOpType().c_str(), input->GetDataSize(), output->GetDataSize());

  auto input_shape = input->GetTensorShape();
  auto dims = input_shape->GetDimSizes();
  auto attr_data_format = ctx.GetAttr("data_format");
  std::string str_format = (attr_data_format == nullptr) ? "NHWC" : (attr_data_format->GetString());

  // check input's dim
  if (dims.size() < kDim2) {
    CUST_KERNEL_LOG_ERROR(ctx, "Input's dim should be at least 2, but got [%zu]", dims.size());
    return KERNEL_STATUS_PARAM_INVALID;
  }
  // check input's format
  if (dims.size() != kDim2 && str_format != "NHWC" && str_format != "NCHW") {
    CUST_KERNEL_LOG_ERROR(ctx, "Input's data format is invalid.");
    return KERNEL_STATUS_PARAM_INVALID;
  }

  size_t expected_data_num = 1;
  for (int64_t dim : dims) {
    if (dim < 0) {
      CUST_KERNEL_LOG_ERROR(ctx, "Input's dim size should be non-negative, but got [%" PRId64 "]", dim);
      return KERNEL_STATUS_PARAM_INVALID;
    }
    if (dim == 0) {
      expected_data_num = 0;
      break;
    }
    const size_t udim = static_cast<size_t>(dim);
    if (udim > std::numeric_limits<size_t>::max() / expected_data_num) {
      CUST_KERNEL_LOG_ERROR(ctx, "Input tensor shape product overflows size_t.");
      return KERNEL_STATUS_PARAM_INVALID;
    }
    expected_data_num *= udim;
  }

  const int64_t raw_data_num = input->NumElements();
  const int64_t raw_output_num = output->NumElements();
  if (raw_data_num < 0 || raw_output_num < 0) {
    CUST_KERNEL_LOG_ERROR(ctx, "Input or output element count is negative.");
    return KERNEL_STATUS_PARAM_INVALID;
  }
  const size_t data_num = static_cast<size_t>(raw_data_num);
  const size_t output_num = static_cast<size_t>(raw_output_num);

  size_t step = 0;
  size_t length = 1;
  if (dims.size() == kDim2) {
    step = static_cast<size_t>(dims[kSecondInputIndex]);
  } else if (str_format == "NHWC") {
    step = static_cast<size_t>(dims.back());
    CUST_KERNEL_LOG_DEBUG(ctx, "[DEBUG] data's format: NHWC");
  } else if (str_format == "NCHW") {
    step = static_cast<size_t>(dims[1]);
    for (size_t d = 2; d < dims.size(); ++d) {
      const size_t udim = static_cast<size_t>(dims[d]);
      if (udim == 0) {
        length = 0;
        break;
      }
      if (udim > std::numeric_limits<size_t>::max() / length) {
        CUST_KERNEL_LOG_ERROR(ctx, "Input spatial dimensions overflow size_t.");
        return KERNEL_STATUS_PARAM_INVALID;
      }
      length *= udim;
    }
    CUST_KERNEL_LOG_DEBUG(ctx, "[DEBUG] data's format: NCHW");
  }

  if (output_num != step) {
    CUST_KERNEL_LOG_ERROR(ctx, "Output element count [%zu] does not match channel size [%zu].", output_num, step);
    return KERNEL_STATUS_PARAM_INVALID;
  }
  if (data_num != expected_data_num || data_num > input->GetDataSize() / sizeof(T) ||
      output_num > output->GetDataSize() / sizeof(T)) {
    CUST_KERNEL_LOG_ERROR(ctx, "Input or output buffer size does not match the shape.");
    return KERNEL_STATUS_PARAM_INVALID;
  }

  auto input_x = reinterpret_cast<T *>(input->GetData());
  auto output_y = reinterpret_cast<T *>(output->GetData());

  try {
    // init
    if (output_num > 0) {
      CUST_KERNEL_CHECK_NULLPTR(ctx, output_y, KERNEL_STATUS_PARAM_INVALID, "Get output[0] data failed.");
      for (size_t i = 0; i < output_num; i++) {
        output_y[i] = static_cast<T>(0);
      }
    }
    if (data_num == 0) {
      return KERNEL_STATUS_OK;
    }
    CUST_KERNEL_CHECK_NULLPTR(ctx, input_x, KERNEL_STATUS_PARAM_INVALID, "Get input[0] data failed.");

    constexpr uint32_t min_core_num = 1;
    uint32_t max_core_num = std::max(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx));
    CUST_KERNEL_LOG_DEBUG(ctx, "[DEBUG] Cores Num: [%u].", max_core_num);

    if (dims.size() == kDim2) {
      const size_t dim0 = static_cast<size_t>(dims[kFirstInputIndex]);
      const size_t dim1 = static_cast<size_t>(dims[kSecondInputIndex]);
      auto task = [input_x, output_y, dim0, dim1](size_t start, size_t end) {
        for (size_t k = 0; k < end - start; k++) {
          const T *inner_src = input_x + start + k;
          T *inner_dst = output_y + start + k;
          T tmp = static_cast<T>(0);
          for (size_t i = 0; i < dim0; i++) {
            tmp += inner_src[i * dim1];
          }
          *inner_dst = tmp;
        }
      };
      CUST_KERNEL_HANDLE_ERROR(ctx,
                               CpuKernelUtils::ParallelFor(ctx, dim1, std::max<size_t>(1, dim1 / max_core_num), task),
                               "BiasAddGrad Compute failed.");
      return KERNEL_STATUS_OK;
    }

    // run
    if (data_num >= 4 * 1024) {
      std::unordered_map<std::thread::id, std::vector<T>> task_unit_res;
      std::mutex mtx;

      auto compute_task = [&](size_t start, size_t end) {
        std::thread::id tid = std::this_thread::get_id();
        T *res = nullptr;
        {
          std::lock_guard<std::mutex> lock(mtx);
          auto &buf = task_unit_res[tid];
          if (buf.empty()) {
            buf.assign(step, static_cast<T>(0));
          }
          res = buf.data();
        }

        // compute unit
        for (size_t i = start; i < end; i++) {
          res[(i / length) % step] += input_x[i];
        }
      };
      CUST_KERNEL_HANDLE_ERROR(
        ctx, CpuKernelUtils::ParallelFor(ctx, data_num, std::max<size_t>(1, data_num / max_core_num), compute_task),
        "BiasAddGrad Compute failed.");
      for (const auto &entry : task_unit_res) {
        const auto &unit_res = entry.second;
        for (size_t i = 0; i < step; i++) {
          output_y[i] += unit_res[i];
        }
      }
    } else {
      for (size_t i = 0; i < data_num; i++) {
        output_y[(i / length) % step] += input_x[i];
      }
    }
  } catch (...) {
    CUST_KERNEL_LOG_ERROR(ctx, "Compute Failed.");
    return KERNEL_STATUS_INNER_ERROR;
  }
  return KERNEL_STATUS_OK;
}
REGISTER_MS_CPU_KERNEL(kBiasAddGrad, BiasAddGradCpuKernel);
}  // namespace aicpu
