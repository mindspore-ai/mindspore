/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MS_PLUGIN_RANDOM_UTILS_H_
#define MS_PLUGIN_RANDOM_UTILS_H_

#include <torch/extension.h>
#include <cstdint>

namespace op_plugin {
inline int64_t SplitMix64(int64_t a, int64_t b) {
  int64_t z = (a ^ (b + 0x9e3779b97f4a7c15)) & 0xffffffffffffffff;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9 & 0xffffffffffffffff;
  z = (z ^ (z >> 27)) * 0x94d049bb133111eb & 0xffffffffffffffff;
  return z ^ (z >> 31);
}

inline at::Generator MakeCPUGenerator(const at::Tensor &seed_param, const at::Tensor &offset_param) {
  auto seed_value = seed_param.item<int64_t>();
  auto offset_value = offset_param.item<int64_t>();
  auto real_seed = SplitMix64(seed_value, offset_value);
  auto gen = at::make_generator<at::CPUGeneratorImpl>();
  gen.set_current_seed(real_seed);
  offset_param.add_(10);  // default step length used also in cann
  return gen;
}
}  // namespace op_plugin
#endif  // MS_PLUGIN_RANDOM_UTILS_H_
