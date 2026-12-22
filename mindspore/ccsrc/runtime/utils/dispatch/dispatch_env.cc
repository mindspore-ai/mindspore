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

#include "include/runtime/utils/dispatch/dispatch_env.h"
#include <atomic>
#include "utils/ms_utils.h"

namespace mindspore {
namespace {
int InitialDispatchMode() {
  const auto mode = common::GetEnv("MS_DEV_DISABLE_AUTO_H2D");
  if (mode == "1" || mode == "2" || mode == "3") {
    return mode[0] - '0';
  }
  return 0;
}

// The Adapter may enable dispatch after PyNative workers have started.
std::atomic<int> g_dispatch_mode{InitialDispatchMode()};
}  // namespace

void SetDispatchMode(int mode) {
  if (mode < 0 || mode > 3) {
    MS_EXCEPTION(ValueError) << "Dispatch mode must be an integer from 0 to 3, but got " << mode;
  }
  g_dispatch_mode.store(mode, std::memory_order_relaxed);
}

bool EnableDispatch() { return g_dispatch_mode.load(std::memory_order_relaxed) != 0; }

bool EnableDispatchWithStack() { return g_dispatch_mode.load(std::memory_order_relaxed) == 2; }

bool EnableDispatchWithCheck() { return g_dispatch_mode.load(std::memory_order_relaxed) == 1; }

bool EnableDispatchWithoutCheck() { return g_dispatch_mode.load(std::memory_order_relaxed) == 3; }
}  // namespace mindspore
