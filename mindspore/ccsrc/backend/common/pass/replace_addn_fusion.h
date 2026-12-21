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
#ifndef MINDSPORE_CCSRC_BACKEND_COMMON_PASS_REPLACE_ADDN_FUSION_H_
#define MINDSPORE_CCSRC_BACKEND_COMMON_PASS_REPLACE_ADDN_FUSION_H_

#include <memory>
#include "include/backend/common/pass_manager/pattern_to_pattern.h"

namespace mindspore {
namespace opt {
class BACKEND_COMMON_EXPORT ReplaceAddNFusion : public PatternToPatternPass {
 public:
  // Restrict the additional Ascend950 placement to static equal-shape Float16/Float32 inputs.
  explicit ReplaceAddNFusion(bool static_float_only = false)
      : PatternToPatternPass("replace_addn"), static_float_only_(static_float_only) {}
  ~ReplaceAddNFusion() override = default;
  void DefineSrcPattern(SrcPattern *src_pattern) override;
  void DefineDstPattern(DstPattern *dst_pattern) override;
  bool CheckMatchedDAG(const PatternMap &, const FuncGraphPtr &, const AnfNodePtr &) const override;

 private:
  bool static_float_only_;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_COMMON_PASS_REPLACE_ADDN_FUSION_H_
