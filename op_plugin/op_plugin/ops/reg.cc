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

#include <cstring>
#include "ops/generated_reg.h"

namespace op_plugin {

extern "C" bool IsKernelRegistered(const char *op_name) {
  for (size_t i = 0; i < kRegisteredOpCount; ++i) {
    if (std::strcmp(kRegisteredOpNames[i], op_name) == 0) {
      return true;
    }
  }
  return false;
}

extern "C" int GetRegisteredOpCount() { return static_cast<int>(kRegisteredOpCount); }

extern "C" const char **GetAllRegisteredOps() { return const_cast<const char **>(kRegisteredOpNames); }

extern "C" int GetComputeDependOpCount() { return static_cast<int>(kComputeDependOpCount); }

extern "C" const char **GetAllOpPluginComputeDependOps() { return const_cast<const char **>(kComputeDependOpNames); }
}  // namespace op_plugin
