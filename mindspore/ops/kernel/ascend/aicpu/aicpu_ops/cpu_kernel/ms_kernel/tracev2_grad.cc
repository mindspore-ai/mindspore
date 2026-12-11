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

#include "cpu_kernel/ms_kernel/tracev2_grad.h"
#include <algorithm>
#include <utility>
#include "Eigen/Core"
#include "include/securec.h"
#if __has_include("context/common/cpu_kernel_utils.h")
#include "context/common/cpu_kernel_utils.h"
#else
#include "context/inc/cpu_kernel_utils.h"
#endif
#include "utils/kernel_util.h"
#include "utils/eigen_tensor.h"

namespace {
const uint32_t kOutputNum = 1;
const uint32_t kInputNum = 5;
constexpr size_t kIndexDOut = 0;
constexpr size_t kIndexInShape = 1;
constexpr size_t kIndexOffset = 2;
constexpr size_t kIndexAxis1 = 3;
constexpr size_t kIndexAxis2 = 4;
constexpr size_t kIndexDin = 0;
constexpr size_t kMaxDim = 8;
constexpr uint32_t kIndex0 = 0;
constexpr uint32_t kIndex1 = 1;
constexpr uint32_t kIndex2 = 2;
constexpr uint32_t kIndex3 = 3;
constexpr uint32_t kIndex4 = 4;
constexpr uint32_t kIndex5 = 5;
constexpr uint32_t kIndex6 = 6;
constexpr uint32_t kIndex7 = 7;
using complex64 = std::complex<float>;
using complex128 = std::complex<double>;
using float16 = Eigen::half;
using bfloat16 = Eigen::bfloat16;
const char *kTraceV2Grad = "TraceV2Grad";

}  // namespace

// 定义命名空间aicpu
namespace aicpu {
// 实现自定义算子类的Compute函数
uint32_t TraceV2GradCpuKernel::Compute(CpuKernelContext &ctx) {
  // check params
  CUST_KERNEL_HANDLE_ERROR(ctx, NormalCheck(ctx, kInputNum, kOutputNum),
                           "Tracev2grad check input and output number failed.");
  DataType data_type = ctx.Input(kIndexDOut)->GetDataType();
  uint32_t ret = KERNEL_STATUS_OK;
  switch (data_type) {
    case DT_FLOAT:
      ret = TraceV2GradCompute<float>(ctx);
      break;
    case DT_DOUBLE:
      ret = TraceV2GradCompute<double>(ctx);
      break;
    case DT_FLOAT16:
      ret = TraceV2GradCompute<float16>(ctx);
      break;
    case DT_INT8:
      ret = TraceV2GradCompute<int8_t>(ctx);
      break;
    case DT_INT16:
      ret = TraceV2GradCompute<int16_t>(ctx);
      break;
    case DT_INT32:
      ret = TraceV2GradCompute<int32_t>(ctx);
      break;
    case DT_INT64:
      ret = TraceV2GradCompute<int64_t>(ctx);
      break;
    case DT_UINT8:
      ret = TraceV2GradCompute<uint8_t>(ctx);
      break;
    case DT_UINT16:
      ret = TraceV2GradCompute<uint16_t>(ctx);
      break;
    case DT_UINT32:
      ret = TraceV2GradCompute<uint32_t>(ctx);
      break;
    case DT_UINT64:
      ret = TraceV2GradCompute<uint64_t>(ctx);
      break;
    case DT_COMPLEX64:
      ret = TraceV2GradCompute<complex64>(ctx);
      break;
    case DT_COMPLEX128:
      ret = TraceV2GradCompute<complex128>(ctx);
      break;
    case DT_BOOL:
      ret = TraceV2GradCompute<bool>(ctx);
      break;
    case DT_BFLOAT16:
      ret = TraceV2GradCompute<bfloat16>(ctx);
      break;
    default:
      CUST_KERNEL_LOG_ERROR(ctx, "TraceV2Grad kernel data type [%s] not support.", DTypeStr(data_type).c_str());
      return KERNEL_STATUS_PARAM_INVALID;
  }
  return ret;
}

template <typename T>
void transpose_step(T *in_addr, T *out_addr, const int64_t *shape_out, int64_t in_rank,
                    std::pair<int64_t, int64_t> axes) {
  const auto [axis1, axis2] = axes;
  size_t trans_offset = kMaxDim - in_rank;
  std::vector<int64_t> shape_in;
  std::vector<int64_t> perm_vec;
  std::vector<int64_t> trans_in_shape(kMaxDim, 1);
  std::vector<int64_t> trans_out_shape(kMaxDim, 1);
  int64_t idx = 0;
  for (int64_t i = 0; i < in_rank; i++) {
    if (i != axis1 && i != axis2) {
      shape_in.emplace_back(shape_out[i]);
      perm_vec.emplace_back(idx);
      idx += 1;
    } else if (i == axis1) {
      perm_vec.emplace_back(in_rank - kIndex2);
    } else {
      perm_vec.emplace_back(in_rank - kIndex1);
    }
  }
  shape_in.emplace_back(shape_out[axis1]);
  shape_in.emplace_back(shape_out[axis2]);

  for (int64_t i = 0; i < in_rank; i++) {
    trans_in_shape[i + trans_offset] = shape_in[i];
    trans_out_shape[i + trans_offset] = shape_out[i];
  }
  using Eigen_Tensor = Eigen::TensorMap<Eigen::Tensor<T, kMaxDim, Eigen::RowMajor>, Eigen::Aligned>;

  Eigen_Tensor trans_input(in_addr, trans_in_shape.at(kIndex0), trans_in_shape.at(kIndex1), trans_in_shape.at(kIndex2),
                           trans_in_shape.at(kIndex3), trans_in_shape.at(kIndex4), trans_in_shape.at(kIndex5),
                           trans_in_shape.at(kIndex6), trans_in_shape.at(kIndex7));
  Eigen_Tensor trans_output(out_addr, trans_out_shape.at(kIndex0), trans_out_shape.at(kIndex1),
                            trans_out_shape.at(kIndex2), trans_out_shape.at(kIndex3), trans_out_shape.at(kIndex4),
                            trans_out_shape.at(kIndex5), trans_out_shape.at(kIndex6), trans_out_shape.at(kIndex7));
  Eigen::array<Eigen::DenseIndex, kMaxDim> perm_compute;
  for (size_t j = 0; j < kMaxDim; ++j) {
    if (j < trans_offset) {
      perm_compute[j] = j;
    } else {
      perm_compute[j] = perm_vec.at(j - trans_offset) + trans_offset;
    }
  }
  trans_output = trans_input.shuffle(perm_compute);
}

namespace {
struct TraceV2GradParams {
  const int64_t *shape;
  int64_t rank;
  int64_t offset;
  int64_t axis1;
  int64_t axis2;
  int64_t batch_size;
  int64_t matrix_size;
  int64_t output_size;
};

uint32_t GetTraceV2GradParams(CpuKernelContext &ctx, size_t item_size, TraceV2GradParams *params) {
  CUST_KERNEL_CHECK_FALSE(ctx,
                          GetInt64TensorData(ctx.Input(kIndexInShape), &params->shape, &params->rank) &&
                            GetInt64Scalar(ctx.Input(kIndexOffset), &params->offset) &&
                            GetInt64Scalar(ctx.Input(kIndexAxis1), &params->axis1) &&
                            GetInt64Scalar(ctx.Input(kIndexAxis2), &params->axis2),
                          KERNEL_STATUS_PARAM_INVALID, "TraceV2Grad shape, axes and offset must be int64.");

  const auto *din = ctx.Output(kIndexDin);
  const auto output_shape = din->GetTensorShape()->GetDimSizes();
  CUST_KERNEL_CHECK_FALSE(ctx,
                          params->rank >= kIndex2 && params->rank <= static_cast<int64_t>(kMaxDim) &&
                            static_cast<size_t>(params->rank) == output_shape.size() &&
                            std::equal(output_shape.begin(), output_shape.end(), params->shape),
                          KERNEL_STATUS_PARAM_INVALID, "TraceV2Grad shape or rank is invalid.");
  CUST_KERNEL_CHECK_FALSE(ctx,
                          NormalizeKernelAxis(params->rank, &params->axis1) &&
                            NormalizeKernelAxis(params->rank, &params->axis2) && params->axis1 != params->axis2,
                          KERNEL_STATUS_PARAM_INVALID, "TraceV2Grad axes must be distinct and within the input rank.");

  params->batch_size = 1;
  for (int64_t i = 0; i < params->rank; ++i) {
    if (i != params->axis1 && i != params->axis2) {
      CUST_KERNEL_CHECK_FALSE(ctx, MulWithoutOverflow(ctx, params->batch_size, params->shape[i], params->batch_size),
                              KERNEL_STATUS_PARAM_INVALID, "TraceV2Grad batch dimensions are invalid.");
    }
  }
  const auto *dout = ctx.Input(kIndexDOut);
  CUST_KERNEL_CHECK_FALSE(
    ctx,
    MulWithoutOverflow(ctx, params->shape[params->axis1], params->shape[params->axis2], params->matrix_size) &&
      MulWithoutOverflow(ctx, params->batch_size, params->matrix_size, params->output_size) &&
      dout->NumElements() == params->batch_size && dout->GetDataType() == din->GetDataType() &&
      static_cast<uint64_t>(params->batch_size) <= dout->GetDataSize() / item_size &&
      static_cast<uint64_t>(params->output_size) <= din->GetDataSize() / item_size,
    KERNEL_STATUS_PARAM_INVALID, "TraceV2Grad gradient buffers do not match the shape.");
  return KERNEL_STATUS_OK;
}
}  // namespace

template <typename T>
uint32_t TraceV2GradCpuKernel::TraceV2GradCompute(CpuKernelContext &ctx) {
  TraceV2GradParams params;
  CUST_KERNEL_HANDLE_ERROR(ctx, GetTraceV2GradParams(ctx, sizeof(T), &params), "TraceV2Grad parameter check failed.");
  if (params.output_size == 0) {
    return KERNEL_STATUS_OK;
  }
  const auto *dout_addr = static_cast<const T *>(ctx.Input(kIndexDOut)->GetData());
  auto *din_addr = static_cast<T *>(ctx.Output(kIndexDin)->GetData());
  const auto mat_row_size = params.shape[params.axis2];
  const auto mat_col_size = params.shape[params.axis1];
  const auto din_size = params.output_size;
  const auto offset = params.offset;
  T *trans_din_addr = static_cast<T *>(malloc(sizeof(T) * din_size));
  CUST_KERNEL_CHECK_NULLPTR(ctx, trans_din_addr, KERNEL_STATUS_PARAM_INVALID,
                            "[Tracev2Grad] Malloc memory [trans_din_addr] failed!")
  auto ret = memset_s(trans_din_addr, din_size * sizeof(T), 0x00, din_size * sizeof(T));
  CUST_KERNEL_CHECK_FALSE(ctx, (ret == EOK), KERNEL_STATUS_PARAM_INVALID, "TraceV2 memset_s failed.");

  const bool has_diagonal = offset > -mat_col_size && offset < mat_row_size;
  for (int64_t i = 0; has_diagonal && i < params.batch_size; i++) {
    int64_t row_idx;
    int64_t col_idx;
    if (offset > 0) {
      row_idx = 0;
      col_idx = offset;
    } else {
      col_idx = 0;
      row_idx = -offset;
    }
    while (row_idx < mat_col_size && col_idx < mat_row_size) {
      int64_t idx = row_idx * mat_row_size + col_idx + i * params.matrix_size;
      trans_din_addr[idx] = dout_addr[i];
      row_idx++;
      col_idx++;
    }
  }
  transpose_step(trans_din_addr, din_addr, params.shape, params.rank, {params.axis1, params.axis2});
  free(trans_din_addr);
  return KERNEL_STATUS_OK;
}
REGISTER_MS_CPU_KERNEL(kTraceV2Grad, TraceV2GradCpuKernel);
}  // namespace aicpu
