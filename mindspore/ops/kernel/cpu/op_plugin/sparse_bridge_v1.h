/**
 * Copyright 2026 Huawei Technologies Co., Ltd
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

#ifndef MS_OP_PLUGIN_SPARSE_BRIDGE_V1_H_
#define MS_OP_PLUGIN_SPARSE_BRIDGE_V1_H_
#include <stdint.h>
#include <stddef.h>

// Optional C ABI, independent of KernelInputInfo and the dense plugin ABI.
// Every pointer is borrowed for the duration of the call. Result metadata is
// borrowed until release; the caller never frees memory allocated by the plugin.
#define MS_SPARSE_BRIDGE_VERSION 1u
struct MsSparseTensorV1 {
  uint32_t version;
  uint32_t struct_size;
  uint32_t layout;  // 0=strided, 1=COO, 2=CSR
  uint32_t coalesced;
  const char *dtype;
  const int64_t *shape;
  uint64_t ndim;
  void *data;  // strided only, base storage pointer
  uint64_t capacity_bytes;
  const int64_t *strides;
  uint64_t storage_offset;
  const struct MsSparseTensorV1 *components;
  uint64_t component_count;  // COO: indices,values; CSR: crow,col,values
};
struct MsSparseArgV1 {
  uint32_t kind;  // 0=None, 1=Tensor, 2=int/bool, 3=float, 4=int list, 5=dtype
  uint32_t reserved;
  const struct MsSparseTensorV1 *tensor;
  int64_t integer;
  double real;
  const int64_t *integers;
  uint64_t count;
  const char *text;
};
struct MsSparseBridgeV1 {
  uint32_t version;
  uint32_t struct_size;
  int (*supports)(const char *op);
  int (*execute)(const char *op, const struct MsSparseArgV1 *args, uint64_t count, void **result, char *error,
                 uint64_t error_size);
  int (*describe)(void *result, struct MsSparseTensorV1 *desc, char *error, uint64_t error_size);
  int (*copy_result)(void *result, const struct MsSparseTensorV1 *dest, char *error, uint64_t error_size);
  void (*release)(void *result);
  // Optional tail, detected via struct_size. The caller owns all output buffers.
  // Kernels must preserve output bindings; unsupported operations return an error.
  int (*execute_out)(const char *op, const struct MsSparseArgV1 *args, uint64_t count,
                     const struct MsSparseTensorV1 *dest, char *error, uint64_t error_size);
  // Optional dynamic-output tail. dest holds caller-owned capacity buffers.
  // Returns actual metadata through describe/release; no result storage is adopted.
  int (*execute_dynamic_out)(const char *op, const struct MsSparseArgV1 *args, uint64_t count,
                             const struct MsSparseTensorV1 *dest, void **result, char *error, uint64_t error_size);
};
// Optional symbol: const MsSparseBridgeV1 *OpPluginGetSparseBridgeV1();
#endif  // MS_OP_PLUGIN_SPARSE_BRIDGE_V1_H_
