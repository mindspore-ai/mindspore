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
#include "Eigen/Core"
#include "ops_utils/tracev2_grad_utils.h"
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
uint32_t TraceV2GradCpuKernel::TraceV2GradCompute(CpuKernelContext &ctx) {
  const int64_t *shape_data;
  int64_t rank;
  int64_t offset;
  int64_t axis1;
  int64_t axis2;
  CUST_KERNEL_CHECK_FALSE(ctx,
                          GetInt64TensorData(ctx.Input(kIndexInShape), &shape_data, &rank) &&
                            GetInt64Scalar(ctx.Input(kIndexOffset), &offset) &&
                            GetInt64Scalar(ctx.Input(kIndexAxis1), &axis1) &&
                            GetInt64Scalar(ctx.Input(kIndexAxis2), &axis2),
                          KERNEL_STATUS_PARAM_INVALID, "TraceV2Grad requires int64 shape and scalar parameters.");
  const auto *din = ctx.Output(kIndexDin);
  const auto *dout = ctx.Input(kIndexDOut);
  const auto shape = din->GetTensorShape()->GetDimSizes();
  CUST_KERNEL_CHECK_FALSE(ctx, static_cast<size_t>(rank) == shape.size() &&
                                std::equal(shape.begin(), shape.end(), shape_data),
                          KERNEL_STATUS_PARAM_INVALID, "TraceV2Grad input shape must match the output shape.");

  mindspore::kernel::TraceV2GradLayout layout;
  CUST_KERNEL_CHECK_FALSE(ctx, mindspore::kernel::GetTraceV2GradLayout(shape, axis1, axis2, offset, &layout),
                          KERNEL_STATUS_PARAM_INVALID, "TraceV2Grad shape or trace axes are invalid.");
  size_t dout_count;
  CUST_KERNEL_CHECK_FALSE(ctx,
                          mindspore::kernel::GetTraceV2GradElementCount(dout->GetTensorShape()->GetDimSizes(),
                                                                        &dout_count) &&
                            dout_count == layout.batch_size && dout_count <= dout->GetDataSize() / sizeof(T) &&
                            layout.element_count <= din->GetDataSize() / sizeof(T) &&
                            din->GetDataType() == dout->GetDataType(),
                          KERNEL_STATUS_PARAM_INVALID, "TraceV2Grad gradient tensors do not match the trace layout.");
  mindspore::kernel::ScatterTraceV2Grad(layout, static_cast<const T *>(dout->GetData()),
                                       static_cast<T *>(din->GetData()));
  return KERNEL_STATUS_OK;
}

REGISTER_MS_CPU_KERNEL(kTraceV2Grad, TraceV2GradCpuKernel);
}  // namespace aicpu
