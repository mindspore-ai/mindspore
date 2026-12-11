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

#include <ATen/Parallel.h>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace op_plugin {
namespace {

constexpr uint32_t kOpPluginConfigVersion = 1;
constexpr char kOpThreadsNumKey[] = "op_threads_num";
constexpr int kOpPluginOk = 0;
constexpr int kOpPluginInvalid = -1;
std::atomic<int> g_op_threads_num{0};

struct OpPluginConfigEntry {
  const char *key;
  const char *value;
};

struct OpPluginConfig {
  uint32_t size;
  uint32_t version;
  uint64_t entry_count;
  const OpPluginConfigEntry *entries;
  uint64_t reserved;
};

bool ParsePositiveInt(const char *value, int *result) {
  if (value == nullptr || result == nullptr) {
    return false;
  }
  char *end = nullptr;
  errno = 0;
  auto parsed = std::strtol(value, &end, 10);
  if (errno == ERANGE) {
    return false;
  }
  if (end == value || *end != '\0') {
    return false;
  }
  if (parsed <= 0 || parsed > std::numeric_limits<int>::max()) {
    return false;
  }
  *result = static_cast<int>(parsed);
  return true;
}

void HandleThreadsEntry(const OpPluginConfigEntry &entry) {
  int threads = 0;
  if (ParsePositiveInt(entry.value, &threads) && threads > 0) {
    g_op_threads_num.store(threads, std::memory_order_release);
    at::set_num_threads(threads);
  }
}

void ApplyConfigEntry(const OpPluginConfigEntry &entry) {
  if (entry.key == nullptr || entry.value == nullptr) {
    return;
  }

  if (std::strcmp(entry.key, kOpThreadsNumKey) == 0) {
    HandleThreadsEntry(entry);
  }
}

}  // namespace

extern "C" int OpPluginGetConfiguredThreads() {
  return g_op_threads_num.load(std::memory_order_acquire);
}

extern "C" int OpPluginConfSetup(const OpPluginConfig *cfg) {
  if (cfg == nullptr) {
    return kOpPluginOk;
  }
  if (cfg->size < sizeof(OpPluginConfig) || cfg->version != kOpPluginConfigVersion) {
    return kOpPluginInvalid;
  }
  if (cfg->entries == nullptr || cfg->entry_count == 0) {
    return kOpPluginOk;
  }

  for (uint64_t i = 0; i < cfg->entry_count; ++i) {
    ApplyConfigEntry(cfg->entries[i]);
  }
  return kOpPluginOk;
}

}  // namespace op_plugin
