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

#include "utils/ascend_soc_version.h"

#include <atomic>
#include "utils/ms_context.h"

namespace mindspore::ascend_soc {
namespace {
std::atomic<SocVersion> soc_version{SocVersion::UnsupportedSocVersion};
}  // namespace

void SetSocVersion(SocVersion version) { soc_version.store(version); }

SocVersion GetSocVersion() {
  // Reuse MsContext's single, thread-safe Ascend device discovery path.
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  (void)context->ascend_soc_name();
  auto version = soc_version.load();
  if (version == SocVersion::UnsupportedSocVersion) {
    MS_EXCEPTION(ValueError) << "Unsupported Ascend SoC: " << context->ascend_soc_name();
  }
  return version;
}

bool IsAclnnOnly() { return IsAclnnOnly(GetSocVersion()); }
}  // namespace mindspore::ascend_soc
