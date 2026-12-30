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

#ifndef MS_PLUGIN_CPU_GENERATOR_H_
#define MS_PLUGIN_CPU_GENERATOR_H_

#include <cstdint>

// C ABI for the persistent libtorch CPU generator owned by the framework.
// A handle is an opaque pointer to a plugin-owned at::Generator (MT19937, the
// same state format PyTorch exposes through torch.get_rng_state()). The
// framework stores the handle and calls these functions; it never inspects the
// generator. Every function returns 0 on success and non-zero on failure; the
// error text is available through MSOpPluginGetLastError().
extern "C" {
// Version of this ABI. Missing or smaller versions mean the plugin predates
// persistent CPU generator support.
int MSOpPluginCpuGeneratorAbiVersion();
void *MSOpPluginCreateCpuGenerator();
void MSOpPluginDestroyCpuGenerator(void *handle);
int MSOpPluginCpuGeneratorStateSize(void *handle);
int MSOpPluginGetCpuGeneratorState(void *handle, uint8_t *buffer, int buffer_size);
int MSOpPluginSetCpuGeneratorState(void *handle, const uint8_t *buffer, int size);
int MSOpPluginCpuGeneratorManualSeed(void *handle, uint64_t seed);
int MSOpPluginCpuGeneratorInitialSeed(void *handle, uint64_t *seed_out);
int MSOpPluginCpuGeneratorNextUint64(void *handle, uint64_t *value_out);
void *MSOpPluginCloneCpuGenerator(void *handle);
const char *MSOpPluginGetLastError();
}
#endif  // MS_PLUGIN_CPU_GENERATOR_H_
