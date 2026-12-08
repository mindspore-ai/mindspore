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

#include <cstdint>
#include <limits>
#include "gtest/gtest.h"
#include "mindspore/ops/kernel/ascend/aicpu/aicpu_ops/cpu_kernel/ms_kernel/bias_add_index.h"

namespace aicpu {
/// Feature: NCHW bias indexing with a 64-bit batch stride.
/// Description: Look up offsets 2^31 - 1 and 2^31 in a two-channel tensor with 2^31 elements per batch.
/// Expectation: The offsets select channel 1 of the first batch and channel 0 of the second.
TEST(BiasAddIndexTest, BatchStrideAboveInt32MaxWrapsToFirstChannel) {
  constexpr int64_t batch_stride = int64_t{1} << 31;
  const auto channel_at = MakeNchwBiasIndex(2 * batch_stride, 2, 2);

  EXPECT_EQ(channel_at(batch_stride - 1), 1);
  EXPECT_EQ(channel_at(batch_stride), 0);
}

/// Feature: NCHW bias indexing with a 64-bit channel stride.
/// Description: With a stride of INT32_MAX + 2, look up the end of channel 0 and the next two channel starts.
/// Expectation: The three offsets select bias indices 0, 1, and 2.
TEST(BiasAddIndexTest, ChannelStrideAboveInt32MaxSelectsTheNextChannel) {
  constexpr int64_t channel_stride = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 2;
  const auto channel_at = MakeNchwBiasIndex(3 * channel_stride, 1, 3);

  EXPECT_EQ(channel_at(channel_stride - 1), 0);
  EXPECT_EQ(channel_at(channel_stride), 1);
  EXPECT_EQ(channel_at(2 * channel_stride), 2);
}
}  // namespace aicpu
