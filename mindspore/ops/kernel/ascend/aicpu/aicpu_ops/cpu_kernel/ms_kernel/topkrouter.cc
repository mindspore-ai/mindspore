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

#include "inc/cpu_kernel.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"
#include "topkrouter.h"
#include <algorithm>
#include <vector>

namespace {
const uint32_t kOutputNum = 2;
const uint32_t kInputNum = 4;
const char *const kTopKRouter = "TopKRouter";
#define TOPKROUTER_COMPUTE_CASE(DTYPE, TYPE, CTX)                      \
  case (DTYPE): {                                                      \
    uint32_t result = TopKRouterCompute<TYPE>(CTX);                    \
    if (result != KERNEL_STATUS_OK) {                                  \
      CUST_KERNEL_LOG_ERROR(ctx, "TopKRouter kernel compute failed."); \
      return result;                                                   \
    }                                                                  \
    break;                                                             \
  }

}  // namespace

namespace aicpu {
uint32_t TopKRouterCpuKernel::Compute(CpuKernelContext &ctx) {
  // check params
  CUST_KERNEL_HANDLE_ERROR(ctx, NormalCheck(ctx, kInputNum, kOutputNum),
                           "TopKRouter check input and output number failed.");
  auto output_type = ctx.Output(0)->GetDataType();
  switch (output_type) {
    TOPKROUTER_COMPUTE_CASE(DT_INT32, int32_t, ctx)
    TOPKROUTER_COMPUTE_CASE(DT_INT64, int64_t, ctx)
    default:
      CUST_KERNEL_LOG_ERROR(ctx, "Output data type [%s] not support.", DTypeStr(output_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t TopKRouterCpuKernel::TopKRouterCompute(CpuKernelContext &ctx) {
  const auto *input = ctx.Input(0);
  const auto *dispatch = ctx.Output(0);
  const auto *combine = ctx.Output(1);
  int64_t capacity;
  int64_t expert_num;
  int64_t drop_type;
  CUST_KERNEL_CHECK_FALSE(ctx,
                          GetInt64Scalar(ctx.Input(1), &capacity) && GetInt64Scalar(ctx.Input(2), &expert_num) &&
                            GetInt64Scalar(ctx.Input(3), &drop_type) && capacity >= 0 && expert_num >= 0,
                          KERNEL_STATUS_PARAM_INVALID, "TopKRouter requires valid int64 scalar inputs.");
  const auto input_shape = input->GetTensorShape()->GetDimSizes();
  constexpr size_t kInputRank = 3;
  CUST_KERNEL_CHECK_FALSE(ctx, input_shape.size() == kInputRank, KERNEL_STATUS_PARAM_INVALID,
                          "TopKRouter requires a rank-3 input.");
  const auto batch = input_shape[0];
  const auto length = input_shape[1];
  const auto k = input_shape[2];
  const std::vector<int64_t> dispatch_shape = {batch, expert_num, capacity};
  CUST_KERNEL_CHECK_FALSE(ctx,
                          dispatch->GetTensorShape()->GetDimSizes() == dispatch_shape &&
                            combine->GetTensorShape()->GetDimSizes() == input_shape &&
                            input->GetDataType() == dispatch->GetDataType() &&
                            input->GetDataType() == combine->GetDataType(),
                          KERNEL_STATUS_PARAM_INVALID, "TopKRouter input and output tensors are inconsistent.");

  int64_t routes_per_batch;
  int64_t dispatch_per_batch;
  int64_t routes;
  int64_t dispatch_count;
  int64_t counters;
  int64_t expert_stride;
  int64_t combine_limit;
  CUST_KERNEL_CHECK_FALSE(ctx,
                          MulWithoutOverflow(ctx, length, k, routes_per_batch) &&
                            MulWithoutOverflow(ctx, expert_num, capacity, dispatch_per_batch) &&
                            MulWithoutOverflow(ctx, batch, routes_per_batch, routes) &&
                            MulWithoutOverflow(ctx, batch, dispatch_per_batch, dispatch_count) &&
                            MulWithoutOverflow(ctx, batch, expert_num, counters) &&
                            AddWithoutOverflow(capacity, 1, expert_stride) &&
                            MulWithoutOverflow(ctx, expert_num, expert_stride, combine_limit),
                          KERNEL_STATUS_PARAM_INVALID, "TopKRouter dimensions are invalid or too large.");
  CUST_KERNEL_CHECK_FALSE(ctx,
                          static_cast<uint64_t>(routes) <= input->GetDataSize() / sizeof(T) &&
                            static_cast<uint64_t>(routes) <= combine->GetDataSize() / sizeof(T) &&
                            static_cast<uint64_t>(dispatch_count) <= dispatch->GetDataSize() / sizeof(T),
                          KERNEL_STATUS_PARAM_INVALID, "TopKRouter buffer sizes do not match the tensor shapes.");

  const auto *input_data = static_cast<const T *>(input->GetData());
  auto *dispatch_index = static_cast<T *>(dispatch->GetData());
  auto *combine_index = static_cast<T *>(combine->GetData());
  if (routes > 0) {
    CUST_KERNEL_CHECK_FALSE(ctx,
                            std::all_of(input_data, input_data + routes,
                                        [expert_num](T id) { return id >= 0 && id < expert_num; }),
                            KERNEL_STATUS_PARAM_INVALID, "TopKRouter expert IDs must be in [0, expert_num).");
  }
  if (dispatch_count > 0) {
    std::fill_n(dispatch_index, dispatch_count, static_cast<T>(0));
  }
  if (routes == 0) {
    return KERNEL_STATUS_OK;
  }

  std::vector<int64_t> expert_counter(counters, 0);
  const bool token_first = drop_type == 0;
  const auto outer_size = token_first ? length : k;
  const auto inner_size = token_first ? k : length;
  for (int64_t bs = 0; bs < batch; ++bs) {
    for (int64_t outer = 0; outer < outer_size; ++outer) {
      for (int64_t inner = 0; inner < inner_size; ++inner) {
        const auto token_index = token_first ? outer : inner;
        const auto topk_index = token_first ? inner : outer;
        const auto route_index = bs * routes_per_batch + token_index * k + topk_index;
        const auto expert_id = input_data[route_index];
        auto &position = expert_counter[bs * expert_num + expert_id];
        auto combine_value = expert_id * expert_stride;
        if (position < capacity) {
          dispatch_index[bs * dispatch_per_batch + expert_id * capacity + position] = static_cast<T>(token_index + 1);
          combine_value += ++position;
        }
        combine_index[route_index] = static_cast<T>(combine_value);
      }
    }
  }
  return KERNEL_STATUS_OK;
}

REGISTER_MS_CPU_KERNEL(kTopKRouter, TopKRouterCpuKernel);

}  // namespace aicpu
