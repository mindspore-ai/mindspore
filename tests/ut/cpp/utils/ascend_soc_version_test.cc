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

#include "common/common_test.h"
#include "utils/ascend_soc_version.h"

namespace mindspore {
class TestAscendSocVersion : public UT::Common {};

/// Feature: Ascend ACLNN-only chip selection.
/// Description: Check existing chip versions and Ascend950.
/// Expectation: Only the supported ACLNN-only versions enable the branch.
TEST_F(TestAscendSocVersion, AclnnOnlyUsesOrderedGeneration) {
  using ascend_soc::IsAclnnOnly;
  using ascend_soc::SocVersion;
  for (auto version :
       {SocVersion::UnsupportedSocVersion, SocVersion::Ascend310, SocVersion::Ascend910, SocVersion::Ascend310P,
        SocVersion::Ascend910B, SocVersion::Ascend310B, SocVersion::Ascend910_93}) {
    EXPECT_FALSE(IsAclnnOnly(version));
  }
  EXPECT_TRUE(IsAclnnOnly(SocVersion::Ascend950));
  // A later registered generation must not require changes in RNG operators.
  EXPECT_TRUE(IsAclnnOnly(static_cast<SocVersion>(static_cast<int32_t>(SocVersion::Ascend950) + 1)));
}
}  // namespace mindspore
