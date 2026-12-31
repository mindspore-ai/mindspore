/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "cpu_kernel/ms_kernel/layer_norm_grad_grad.h"

#include <cmath>
#include <vector>

#if __has_include("context/common/cpu_kernel_utils.h")
#include "context/common/cpu_kernel_utils.h"
#else
#include "context/inc/cpu_kernel_utils.h"
#endif
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const uint32_t kOutputNum = 3;
const uint32_t kInputNum = 10;
const char *kLayerNormGradGrad = "LayerNormGradGrad";

#define LAYERNORMGRADGRAD_COMPUTE_CASE(DTYPE, TYPE, CTX, NUM)                 \
  case (DTYPE): {                                                             \
    uint32_t result = LayerNormGradGradCompute<TYPE>(CTX, NUM);               \
    if (result != KERNEL_STATUS_OK) {                                         \
      CUST_KERNEL_LOG_ERROR(ctx, "LayerNormGradGrad kernel compute failed."); \
      return result;                                                          \
    }                                                                         \
    break;                                                                    \
  }

#define SWITCH_PARALLEL(ctx, SHARD, data_num, thread_num)                                 \
  if (data_num <= ParallelDataNums) {                                                     \
    for (size_t i = 0; i < thread_num; i++) {                                             \
      SHARD(i, i + 1);                                                                    \
    }                                                                                     \
  } else {                                                                                \
    CUST_KERNEL_HANDLE_ERROR(ctx, CpuKernelUtils::ParallelFor(ctx, thread_num, 1, SHARD), \
                             "LayerNormGradGrad ParallelFor Compute failed.");            \
  }
}  // namespace

namespace aicpu {
uint32_t LayerNormGradGradCpuKernel::Compute(CpuKernelContext &ctx) {
  // check params
  CUST_KERNEL_HANDLE_ERROR(ctx, NormalCheck(ctx, kInputNum, kOutputNum),
                           "LayerNormGradGrad check input and output number failed.");
  auto data_type = ctx.Input(0)->GetDataType();
  switch (data_type) {
    LAYERNORMGRADGRAD_COMPUTE_CASE(DT_FLOAT16, Eigen::half, ctx, 512)
    LAYERNORMGRADGRAD_COMPUTE_CASE(DT_FLOAT, float, ctx, 4 * 1024)
    default:
      CUST_KERNEL_LOG_ERROR(ctx, "LayerNormGradGrad kernel data type [%s] not support.", DTypeStr(data_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }

  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t SwitchParallelCompute0(CpuKernelContext &ctx, size_t ParallelDataNums, const size_t &num, const size_t &g_num,
                                const size_t &mean_num, const T *input_x, const T *input_dy, const T *input_mean,
                                const T *input_gamma, const T *input_d_dx, const float *inv_std, float *x_hat,
                                float *dy_gamma, float *sum1, float *sum2, float *sum3, float *sum4) {
  const float g_num_f = static_cast<float>(g_num);
  auto shard_inner_mean = [&](size_t start, size_t end) {
    for (size_t sum_idx = start; sum_idx < end; sum_idx++) {
      const float inv_std_val = inv_std[sum_idx];
      const float mean_val = static_cast<float>(input_mean[sum_idx]);
      float s1 = 0.0f;
      float s2 = 0.0f;
      float s3 = 0.0f;
      float s4 = 0.0f;
      for (size_t g_idx = 0; g_idx < g_num; g_idx++) {
        size_t i = g_idx + sum_idx * g_num;  // value of sum_idx = i / g_num;
        const float d_dx_val = static_cast<float>(input_d_dx[i]);
        s1 -= inv_std_val * d_dx_val;

        const float cur_x_hat = (static_cast<float>(input_x[i]) - mean_val) * inv_std_val;
        x_hat[i] = cur_x_hat;
        s2 -= cur_x_hat * inv_std_val * d_dx_val;

        const float cur_dy_gamma = static_cast<float>(input_dy[i]) * static_cast<float>(input_gamma[g_idx]);
        dy_gamma[i] = cur_dy_gamma;
        s3 += cur_dy_gamma;
        s4 += cur_dy_gamma * cur_x_hat;
      }
      sum1[sum_idx] = s1 / g_num_f;
      sum2[sum_idx] = s2 / g_num_f;
      sum3[sum_idx] = s3 / g_num_f;
      sum4[sum_idx] = s4 / g_num_f;
    }
  };
  SWITCH_PARALLEL(ctx, shard_inner_mean, num, mean_num);
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t SwitchParallelCompute1(CpuKernelContext &ctx, size_t ParallelDataNums, const size_t &num, const size_t &g_num,
                                const size_t &mean_num, const T *input_x, const T *input_dy, const T *input_mean,
                                const T *input_d_dx, const T *input_d_dg, const float *inv_std, const float *x_hat,
                                const float *dy_gamma, const float *sum2, const float *sum3, const float *sum4,
                                float *sum5, float *sum6, float *sum7, float *part3) {
  const float g_num_f = static_cast<float>(g_num);
  auto shard_outer_mean = [&](size_t start, size_t end) {
    for (size_t sum_idx = start; sum_idx < end; sum_idx++) {
      const float inv_std_val = inv_std[sum_idx];
      const float mean_val = static_cast<float>(input_mean[sum_idx]);
      const float sum2_val = sum2[sum_idx];
      const float sum3_val = sum3[sum_idx];
      const float sum4_val = sum4[sum_idx];
      float s5 = 0.0f;
      float s6 = 0.0f;
      float s7 = 0.0f;
      for (size_t g_idx = 0; g_idx < g_num; g_idx++) {
        size_t i = g_idx + sum_idx * g_num;  // value of sum_idx is i / g_num;
        const float d_dx_val = static_cast<float>(input_d_dx[i]);
        const float dy_val = static_cast<float>(input_dy[i]);
        const float d_dg_val = static_cast<float>(input_d_dg[g_idx]);
        const float part_sum1 = dy_gamma[i] - sum3_val - x_hat[i] * sum4_val;
        const float part_sum2 = dy_gamma[i] * sum2_val - sum4_val * d_dx_val * inv_std_val + dy_val * d_dg_val;
        s5 += d_dx_val * part_sum1;
        s6 += (static_cast<float>(input_x[i]) - mean_val) * part_sum2;

        const float cur_part3 = inv_std_val * part_sum2;
        part3[i] = cur_part3;
        s7 -= cur_part3;
      }
      sum5[sum_idx] = s5 / g_num_f;
      sum6[sum_idx] = s6 / g_num_f;
      sum7[sum_idx] = s7 / g_num_f;
    }
  };
  SWITCH_PARALLEL(ctx, shard_outer_mean, num, mean_num);
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t SwitchParallelCompute2(CpuKernelContext &ctx, size_t ParallelDataNums, const size_t &num, const size_t &g_num,
                                const size_t &mean_num, const T *input_gamma, const T *input_d_dx, const T *input_d_dg,
                                const T *input_d_db, const float *inv_std, T *output_sopd_x, T *output_sopd_dy,
                                const float *x_hat, const float *sum1, const float *sum2, const float *sum5,
                                const float *sum6, const float *sum7, const float *part3) {
  auto shard_input_prop = [&](size_t start, size_t end) {
    for (size_t sum_idx = start; sum_idx < end; sum_idx++) {
      const float inv_std_val = inv_std[sum_idx];
      const float inv_var_val = inv_std_val * inv_std_val;
      const float sum1_val = sum1[sum_idx];
      const float sum2_val = sum2[sum_idx];
      const float sum56_val = sum5[sum_idx] + sum6[sum_idx];
      const float sum7_val = sum7[sum_idx];
      for (size_t g_idx = 0; g_idx < g_num; g_idx++) {
        size_t i = g_idx + sum_idx * g_num;  // value of sum_idx is i / g_num;
        const float cur_x_hat = x_hat[i];
        const float cur_part4 = -cur_x_hat * inv_var_val * sum56_val;
        output_sopd_x[i] = static_cast<T>(part3[i] + cur_part4 + sum7_val);

        const float gamma_val = static_cast<float>(input_gamma[g_idx]);
        const float cur_part5 = gamma_val * static_cast<float>(input_d_dx[i]) * inv_std_val;
        const float cur_part6 = gamma_val * sum1_val;
        const float cur_part7 = gamma_val * cur_x_hat * sum2_val;
        const float cur_part8 = cur_x_hat * static_cast<float>(input_d_dg[g_idx]);
        output_sopd_dy[i] =
          static_cast<T>(cur_part5 + cur_part6 + cur_part7 + cur_part8 + static_cast<float>(input_d_db[g_idx]));
      }
    }
  };
  SWITCH_PARALLEL(ctx, shard_input_prop, num, mean_num);
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t SwitchParallelCompute3(CpuKernelContext &ctx, size_t ParallelDataNums, const size_t &num, const size_t &g_num,
                                const size_t &mean_num, const T *input_dy, const T *input_d_dx, const float *inv_std,
                                T *output_sopd_g, const float *x_hat, const float *sum1, const float *sum2) {
  auto shard_param_prop = [&](size_t start, size_t end) {
    for (size_t g_idx = start; g_idx < end; g_idx++) {
      float acc = 0.0f;
      for (size_t sum_idx = 0; sum_idx < mean_num; sum_idx++) {
        size_t i = g_idx + sum_idx * g_num;  // value of sum_idx is i / g_num;
        const float dy_val = static_cast<float>(input_dy[i]);
        const float cur_part9 = dy_val * x_hat[i] * sum2[sum_idx];
        const float cur_part10 = dy_val * sum1[sum_idx];
        const float cur_part11 = dy_val * static_cast<float>(input_d_dx[i]) * inv_std[sum_idx];
        acc += cur_part9 + cur_part10 + cur_part11;
      }
      output_sopd_g[g_idx] = static_cast<T>(acc);
    }
  };
  SWITCH_PARALLEL(ctx, shard_param_prop, num, g_num);
  return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t LayerNormGradGradCpuKernel::LayerNormGradGradCompute(CpuKernelContext &ctx, size_t ParallelDataNums) {
  const auto *input_x = reinterpret_cast<const T *>(ctx.Input(0)->GetData());
  const auto *input_dy = reinterpret_cast<const T *>(ctx.Input(1)->GetData());
  const auto *input_var = reinterpret_cast<const T *>(ctx.Input(2)->GetData());
  const auto *input_mean = reinterpret_cast<const T *>(ctx.Input(3)->GetData());
  const auto *input_gamma = reinterpret_cast<const T *>(ctx.Input(4)->GetData());
  const auto *input_d_dx = reinterpret_cast<const T *>(ctx.Input(5)->GetData());
  const auto *input_d_dg = reinterpret_cast<const T *>(ctx.Input(6)->GetData());
  const auto *input_d_db = reinterpret_cast<const T *>(ctx.Input(7)->GetData());
  auto *output_sopd_x = reinterpret_cast<T *>(ctx.Output(0)->GetData());
  auto *output_sopd_dy = reinterpret_cast<T *>(ctx.Output(1)->GetData());
  auto *output_sopd_g = reinterpret_cast<T *>(ctx.Output(2)->GetData());
  size_t num = static_cast<size_t>(ctx.Input(0)->NumElements());
  size_t g_num = static_cast<size_t>(ctx.Input(4)->NumElements());
  size_t mean_num = static_cast<size_t>(ctx.Input(3)->NumElements());

  CUST_KERNEL_CHECK_FALSE(ctx, (g_num > 0), KERNEL_STATUS_PARAM_INVALID, "gamma should not be empty");

  std::vector<float> inv_std(mean_num);
  for (size_t i = 0; i < mean_num; i++) {
    const float var_val = static_cast<float>(input_var[i]);
    if (var_val <= 0.0f) {
      CUST_KERNEL_LOG_ERROR(ctx, "variance must be greater than zero");
      return KERNEL_STATUS_PARAM_INVALID;
    }
    inv_std[i] = 1.0f / std::sqrt(var_val);
  }

  std::vector<float> x_hat(num);
  std::vector<float> dy_gamma(num);
  std::vector<float> sum1(mean_num, 0.0f);
  std::vector<float> sum2(mean_num, 0.0f);
  std::vector<float> sum3(mean_num, 0.0f);
  std::vector<float> sum4(mean_num, 0.0f);
  uint32_t res = SwitchParallelCompute0(ctx, ParallelDataNums, num, g_num, mean_num, input_x, input_dy, input_mean,
                                        input_gamma, input_d_dx, inv_std.data(), x_hat.data(), dy_gamma.data(),
                                        sum1.data(), sum2.data(), sum3.data(), sum4.data());
  if (res != static_cast<uint32_t>(KERNEL_STATUS_OK)) {
    CUST_KERNEL_LOG_ERROR(ctx, "LayerNormGradGrad kernel SwitchParallelCompute0 failed.");
    return res;
  }

  std::vector<float> sum5(mean_num, 0.0f);
  std::vector<float> sum6(mean_num, 0.0f);
  std::vector<float> sum7(mean_num, 0.0f);
  std::vector<float> part3(num);
  res = SwitchParallelCompute1(ctx, ParallelDataNums, num, g_num, mean_num, input_x, input_dy, input_mean, input_d_dx,
                               input_d_dg, inv_std.data(), x_hat.data(), dy_gamma.data(), sum2.data(), sum3.data(),
                               sum4.data(), sum5.data(), sum6.data(), sum7.data(), part3.data());
  std::vector<float>().swap(dy_gamma);
  std::vector<float>().swap(sum3);
  std::vector<float>().swap(sum4);
  if (res != static_cast<uint32_t>(KERNEL_STATUS_OK)) {
    CUST_KERNEL_LOG_ERROR(ctx, "LayerNormGradGrad kernel SwitchParallelCompute1 failed.");
    return res;
  }

  res = SwitchParallelCompute2(ctx, ParallelDataNums, num, g_num, mean_num, input_gamma, input_d_dx, input_d_dg,
                               input_d_db, inv_std.data(), output_sopd_x, output_sopd_dy, x_hat.data(), sum1.data(),
                               sum2.data(), sum5.data(), sum6.data(), sum7.data(), part3.data());
  std::vector<float>().swap(sum5);
  std::vector<float>().swap(sum6);
  std::vector<float>().swap(sum7);
  std::vector<float>().swap(part3);
  if (res != static_cast<uint32_t>(KERNEL_STATUS_OK)) {
    CUST_KERNEL_LOG_ERROR(ctx, "LayerNormGradGrad kernel SwitchParallelCompute2 failed.");
    return res;
  }

  res = SwitchParallelCompute3(ctx, ParallelDataNums, num, g_num, mean_num, input_dy, input_d_dx, inv_std.data(),
                               output_sopd_g, x_hat.data(), sum1.data(), sum2.data());
  if (res != static_cast<uint32_t>(KERNEL_STATUS_OK)) {
    CUST_KERNEL_LOG_ERROR(ctx, "LayerNormGradGrad kernel SwitchParallelCompute3 failed.");
    return res;
  }
  return KERNEL_STATUS_OK;
}

REGISTER_MS_CPU_KERNEL(kLayerNormGradGrad, LayerNormGradGradCpuKernel);
}  // namespace aicpu
