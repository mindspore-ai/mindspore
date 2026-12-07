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

#include "tracev2_grad_impl.cuh"

using mindspore::kernel::GetTraceV2GradBatchOffset;
using mindspore::kernel::TraceV2GradLayout;

template <typename T>
__global__ void Tracev2GradKernel(T *din_addr, const T *dout_addr, TraceV2GradLayout layout) {
  const size_t step = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t batch = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; batch < layout.batch_size;
       batch += step) {
    const auto batch_offset = GetTraceV2GradBatchOffset(layout, batch);
    const T grad = dout_addr[batch];
    for (size_t i = 0; i < layout.diagonal_size; ++i) {
      const auto row = layout.row_start + i;
      const auto col = layout.col_start + i;
      din_addr[batch_offset + row * layout.row_stride + col * layout.col_stride] = grad;
    }
  }
}

template <typename T>
cudaError_t Tracev2GradCalc(T *din_addr, const T *dout_addr, size_t dout_size, const TraceV2GradLayout &layout,
                           const uint32_t &device_id, cudaStream_t stream) {
  if (dout_size != layout.batch_size) {
    return cudaErrorInvalidValue;
  }
  if (layout.batch_size == 0 || layout.diagonal_size == 0) {
    return cudaSuccess;
  }
  Tracev2GradKernel<<<CUDA_BLOCKS(device_id, layout.batch_size), CUDA_THREADS(device_id), 0, stream>>>(din_addr,
                                                                                                    dout_addr, layout);
  return GetCudaStatus();
}

#define REGISTER_TRACEV2_GRAD(T)                                                                                     \
  template CUDA_LIB_EXPORT cudaError_t Tracev2GradCalc(T *din_addr, const T *dout_addr, size_t dout_size,                \
                                                       const TraceV2GradLayout &layout, const uint32_t &device_id,     \
                                                       cudaStream_t stream)

REGISTER_TRACEV2_GRAD(half);
REGISTER_TRACEV2_GRAD(float);
REGISTER_TRACEV2_GRAD(double);
REGISTER_TRACEV2_GRAD(Complex<float>);
REGISTER_TRACEV2_GRAD(Complex<double>);
REGISTER_TRACEV2_GRAD(int8_t);
REGISTER_TRACEV2_GRAD(int16_t);
REGISTER_TRACEV2_GRAD(int32_t);
REGISTER_TRACEV2_GRAD(int64_t);
REGISTER_TRACEV2_GRAD(uint8_t);
REGISTER_TRACEV2_GRAD(uint16_t);
REGISTER_TRACEV2_GRAD(uint32_t);
REGISTER_TRACEV2_GRAD(uint64_t);
