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

#ifndef MINDSPORE_CORE_INCLUDE_UTILS_ASCEND_SOC_VERSION_H_
#define MINDSPORE_CORE_INCLUDE_UTILS_ASCEND_SOC_VERSION_H_

#include <cstdint>
#include "mindapi/base/macros.h"

namespace mindspore::ascend_soc {
// Ordered hardware generations, following torch_npu's SocVersion ordering.
// New generations must be registered by the Ascend device initialization path.
enum class SocVersion : int32_t {
  UnsupportedSocVersion = -1,
  Ascend310 = 0,
  Ascend910 = 100,
  Ascend310P = 200,
  Ascend910B = 220,
  Ascend310B = 240,
  Ascend910_93 = 250,
  Ascend950 = 260,
};

MS_CORE_API void SetSocVersion(SocVersion version);
MS_CORE_API SocVersion GetSocVersion();
constexpr bool IsAclnnOnly(SocVersion version) { return version >= SocVersion::Ascend950; }
MS_CORE_API bool IsAclnnOnly();
}  // namespace mindspore::ascend_soc
#endif  // MINDSPORE_CORE_INCLUDE_UTILS_ASCEND_SOC_VERSION_H_
