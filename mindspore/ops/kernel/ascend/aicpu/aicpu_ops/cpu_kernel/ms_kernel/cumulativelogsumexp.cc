/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2026. All rights reserved.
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
 **/
#include "cpu_kernel/ms_kernel/cumulativelogsumexp.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#if __has_include("context/common/cpu_kernel_utils.h")
#include "context/common/cpu_kernel_utils.h"
#else
#include "context/inc/cpu_kernel_utils.h"
#endif
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
constexpr uint32_t KCumulativeLogsumexpInputNum = 2;
constexpr uint32_t KCumulativeLogsumexpOutputNum = 1;
constexpr float kFloat16ExclusiveData = -65504.0f;
constexpr double kLn2 = 0.693147180559945309417232121458176568;
constexpr int64_t kParallelForSizeFloat16 = 16 * 1024;
constexpr int64_t kParallelForSizeFloat32 = 32 * 1024;
constexpr int64_t kParallelForSizeDouble = 64 * 1024;
const char *KCumulativeLogsumexp = "CumulativeLogsumexp";

#define CUMULATIVELOGSUMEXP_COMPUTE_CASE(DTYPE, IN_TYPE, CTX)                   \
  case (DTYPE): {                                                               \
    uint32_t result = CumulativeLogsumexpCompute<IN_TYPE>(CTX);                 \
    if (result != KERNEL_STATUS_OK) {                                           \
      CUST_KERNEL_LOG_ERROR(ctx, "CumulativeLogsumexp kernel compute failed."); \
      return result;                                                            \
    }                                                                           \
    break;                                                                      \
  }

inline int64_t ReadAxisValue(const aicpu::Tensor *axis_tensor) {
  if (axis_tensor->GetDataType() == aicpu::DT_INT16) {
    return static_cast<int64_t>(*reinterpret_cast<const int16_t *>(axis_tensor->GetData()));
  }
  return static_cast<int64_t>(*reinterpret_cast<const int32_t *>(axis_tensor->GetData()));
}

inline int64_t GetParallelForThreshold(aicpu::DataType data_type) {
  if (data_type == aicpu::DT_FLOAT16) {
    return kParallelForSizeFloat16;
  }
  if (data_type == aicpu::DT_FLOAT) {
    return kParallelForSizeFloat32;
  }
  return kParallelForSizeDouble;
}

inline double StableLogAddExp(double a, double b) {
  if (std::isnan(a) || std::isnan(b)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (a == b) {
    return std::isinf(a) ? a : (a + kLn2);
  }
  const double max_val = (a > b) ? a : b;
  const double min_val = (a > b) ? b : a;
  if (std::isinf(max_val) || std::isinf(min_val)) {
    return max_val;
  }
  return max_val + std::log1p(std::exp(min_val - max_val));
}

template <typename T>
inline T GetExclusiveInitValue() {
  return -std::numeric_limits<T>::max();
}

template <>
inline Eigen::half GetExclusiveInitValue<Eigen::half>() {
  return static_cast<Eigen::half>(kFloat16ExclusiveData);
}

template <typename T>
void CumulativeProcessSlice(const T *input_data, T *output_data, int64_t start_offset, int64_t stride, int64_t depth,
                            bool exclusive, T exclusive_init) {
  int64_t offset = start_offset;
  double acc = static_cast<double>(input_data[offset]);
  if (exclusive) {
    output_data[offset] = exclusive_init;
    for (int64_t d = 1; d < depth; ++d) {
      offset += stride;
      const double cur = static_cast<double>(input_data[offset]);
      output_data[offset] = static_cast<T>(acc);
      if (d + 1 < depth) {
        acc = StableLogAddExp(acc, cur);
      }
    }
  } else {
    output_data[offset] = input_data[offset];
    for (int64_t d = 1; d < depth; ++d) {
      offset += stride;
      const double cur = static_cast<double>(input_data[offset]);
      acc = StableLogAddExp(acc, cur);
      output_data[offset] = static_cast<T>(acc);
    }
  }
}

template <typename T>
void CumulativeProcessRange(int64_t start_slice, int64_t end_slice, int64_t outer, int64_t depth, bool reverse,
                            bool exclusive, const T *input_data, T *output_data) {
  const T exclusive_init = GetExclusiveInitValue<T>();
  const int64_t stride = reverse ? -outer : outer;
  const int64_t depth_start = reverse ? (depth - 1) : 0;
  const int64_t block_size = depth * outer;
  for (int64_t slice_idx = start_slice; slice_idx < end_slice; ++slice_idx) {
    const int64_t inner_idx = slice_idx / outer;
    const int64_t outer_idx = slice_idx % outer;
    const int64_t start_offset = inner_idx * block_size + depth_start * outer + outer_idx;
    CumulativeProcessSlice<T>(input_data, output_data, start_offset, stride, depth, exclusive, exclusive_init);
  }
}
}  // namespace

namespace aicpu {
uint32_t CumulativeLogsumexpCpuKernel::Compute(CpuKernelContext &ctx) {
  // check params
  CUST_KERNEL_HANDLE_ERROR(ctx, NormalCheck(ctx, KCumulativeLogsumexpInputNum, KCumulativeLogsumexpOutputNum),
                           "[%s] check input and output failed,", KCumulativeLogsumexp);
  CUST_KERNEL_HANDLE_ERROR(ctx, CumulativeLogsumexpCheck(ctx), "[%s] check params failed.", KCumulativeLogsumexp);
  auto data_type = ctx.Input(0)->GetDataType();
  switch (data_type) {
    CUMULATIVELOGSUMEXP_COMPUTE_CASE(DT_FLOAT16, Eigen::half, ctx)
    CUMULATIVELOGSUMEXP_COMPUTE_CASE(DT_FLOAT, float, ctx)
    CUMULATIVELOGSUMEXP_COMPUTE_CASE(DT_DOUBLE, double, ctx)
    default:
      CUST_KERNEL_LOG_ERROR(ctx, "CumulativeLogsumexp kernel data type [%s] not support.", DTypeStr(data_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }
  return KERNEL_STATUS_OK;
}

uint32_t CumulativeLogsumexpCpuKernel::CumulativeLogsumexpCheck(CpuKernelContext &ctx) {
  CUST_KERNEL_CHECK_FALSE(ctx, (ctx.Input(1)->GetDataType() == DT_INT16 || ctx.Input(1)->GetDataType() == DT_INT32),
                          KERNEL_STATUS_PARAM_INVALID, "Data type of axis is not support, axis data type is [%u].",
                          ctx.Input(1)->GetDataType())
  CUST_KERNEL_CHECK_FALSE(ctx, ctx.Input(1)->NumElements() == 1, KERNEL_STATUS_PARAM_INVALID, "axis is out of shape");
  const int64_t axis = ReadAxisValue(ctx.Input(1));
  CUST_KERNEL_CHECK_FALSE(ctx, (axis < ctx.Input(0)->GetTensorShape()->GetDims()), KERNEL_STATUS_PARAM_INVALID,
                          "axis is larger than input dims - 1")
  CUST_KERNEL_CHECK_FALSE(ctx, (axis >= -ctx.Input(0)->GetTensorShape()->GetDims()), KERNEL_STATUS_PARAM_INVALID,
                          "axis is lower than -input dims")
  std::vector<int64_t> shape_input = ctx.Input(0)->GetTensorShape()->GetDimSizes();
  std::vector<int64_t> shape_output = ctx.Output(0)->GetTensorShape()->GetDimSizes();
  CUST_KERNEL_CHECK_FALSE(ctx, (shape_input.size() != 0), KERNEL_STATUS_PARAM_INVALID,
                          "Input must be at least rank 1, got [%zu].", shape_input.size())
  CUST_KERNEL_CHECK_FALSE(ctx, (shape_input.size() == shape_output.size()), KERNEL_STATUS_PARAM_INVALID,
                          "The output shape size should be same as the output shape size")
  DataType input0_type = ctx.Input(0)->GetDataType();
  DataType output0_type = ctx.Output(0)->GetDataType();
  CUST_KERNEL_CHECK_FALSE(ctx, (input0_type == output0_type), KERNEL_STATUS_PARAM_INVALID,
                          "The data type of input0 [%s] need be same with output0 [%s] ", DTypeStr(input0_type).c_str(),
                          DTypeStr(output0_type).c_str())
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t CumulativeLogsumexpCpuKernel::CumulativeLogsumexpCompute(CpuKernelContext &ctx) {
  auto input_data = static_cast<const T *>(ctx.Input(0)->GetData());
  AttrValue *exclusive_attr = ctx.GetAttr("exclusive");
  const bool exclusive = (exclusive_attr != nullptr) ? exclusive_attr->GetBool() : false;
  AttrValue *reverse_attr = ctx.GetAttr("reverse");
  const bool reverse = (reverse_attr != nullptr) ? reverse_attr->GetBool() : false;
  int64_t axis = ReadAxisValue(ctx.Input(1));
  auto output_data = static_cast<T *>(ctx.Output(0)->GetData());
  auto shape = ctx.Input(0)->GetTensorShape();
  const int64_t rank = shape->GetDims();
  if (axis < 0) {
    axis += rank;
  }
  int64_t inner = 1;
  int64_t outer = 1;
  int64_t depth = 1;
  for (int64_t i = 0; i < rank; ++i) {
    if (i < axis) {
      inner *= shape->GetDimSize(i);
    } else if (i > axis) {
      outer *= shape->GetDimSize(i);
    } else {
      depth = shape->GetDimSize(i);
    }
  }
  const int64_t data_num = ctx.Input(0)->NumElements();
  if (data_num == 0 || inner == 0 || outer == 0 || depth == 0) {
    return KERNEL_STATUS_OK;
  }

  const int64_t total_slices = inner * outer;
  const int64_t data_size = data_num * static_cast<int64_t>(sizeof(T));
  const int64_t parallel_threshold = GetParallelForThreshold(ctx.Input(0)->GetDataType());
  if (total_slices <= 1 || data_size <= parallel_threshold) {
    CumulativeProcessRange<T>(0, total_slices, outer, depth, reverse, exclusive, input_data, output_data);
  } else {
    const uint32_t cpu_num = aicpu::CpuKernelUtils::GetCPUNum(ctx);
    const int64_t avail_cores = static_cast<int64_t>(cpu_num > kResvCpuNum ? (cpu_num - kResvCpuNum) : 1U);
    const int64_t max_core_num = std::min(total_slices, avail_cores);
    const int64_t per_unit_size = std::max<int64_t>(1, (total_slices + max_core_num - 1) / max_core_num);
    auto shard_cumulativelogsumexp = [&](int64_t start, int64_t end) {
      CumulativeProcessRange<T>(start, end, outer, depth, reverse, exclusive, input_data, output_data);
    };
    CUST_KERNEL_HANDLE_ERROR(ctx,
                             CpuKernelUtils::ParallelFor(ctx, total_slices, per_unit_size, shard_cumulativelogsumexp),
                             "CumulativeLogsumexp Compute failed.");
  }
  return KERNEL_STATUS_OK;
}
REGISTER_MS_CPU_KERNEL(KCumulativeLogsumexp, CumulativeLogsumexpCpuKernel);
}  // namespace aicpu
