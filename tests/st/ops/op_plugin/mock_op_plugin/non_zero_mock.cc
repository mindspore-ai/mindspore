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
#include <atomic>
#include <cstdint>
#include <cstring>

#include "custom_kernel_input_info.h"

namespace {
std::atomic<int> g_nonzero_calls{0};
}  // namespace

extern "C" {
int GetNonZeroCallCount() { return g_nonzero_calls.load(); }

// Only contiguous, one-dimensional boolean masks are used by the shape test.
int NonZero(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *, void *extra) {
  if (nparam != 2 || params == nullptr || ndims == nullptr || shapes == nullptr || dtypes == nullptr ||
      extra == nullptr || params[0] == nullptr || params[1] == nullptr || ndims[0] != 1 || ndims[1] != 2 ||
      shapes[0] == nullptr || shapes[1] == nullptr || shapes[1][0] < shapes[0][0] || shapes[1][1] != 1 ||
      dtypes[0] == nullptr || dtypes[1] == nullptr || shapes[0][0] < 0 ||
      std::strcmp(dtypes[0], "bool") != 0 || std::strcmp(dtypes[1], "int64") != 0) {
    return -1;
  }
  auto *info = static_cast<mindspore::kernel::op_plugin::KernelInputInfo *>(extra)->GetOutputShapeInfo();
  if (info == nullptr) {
    return -1;
  }
  const auto *mask = static_cast<const bool *>(params[0]);
  auto *indices = static_cast<int64_t *>(params[1]);
  int64_t count = 0;
  for (int64_t i = 0; i < shapes[0][0]; ++i) {
    if (mask[i]) {
      indices[count++] = i;
    }
  }
  info->output_shapes = {{count, 1}};
  info->shape_calculated = {true};
  ++g_nonzero_calls;
  return 0;
}
}  // extern "C"
