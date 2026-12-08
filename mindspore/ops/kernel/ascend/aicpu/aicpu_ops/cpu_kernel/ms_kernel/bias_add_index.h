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
#ifndef AICPU_KERNELS_BIAS_ADD_INDEX_H_
#define AICPU_KERNELS_BIAS_ADD_INDEX_H_

#include <cstdint>

namespace aicpu {
// The caller has validated the shape and handled empty tensors.
inline auto MakeNchwBiasIndex(int64_t elements, int64_t batches, int64_t channels) {
  const int64_t batch_stride = elements / batches;
  const int64_t channel_stride = batch_stride / channels;
  return [batch_stride, channel_stride](int64_t offset) { return (offset % batch_stride) / channel_stride; };
}
}  // namespace aicpu
#endif  // AICPU_KERNELS_BIAS_ADD_INDEX_H_
