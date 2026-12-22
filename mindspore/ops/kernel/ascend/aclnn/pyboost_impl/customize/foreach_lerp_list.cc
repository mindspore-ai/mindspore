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

#include "kernel/ascend/aclnn/pyboost_impl/customize/foreach_lerp_list.h"
#include <vector>
#include "kernel/ascend/aclnn/pyboost_impl/customize/foreach_lerp_utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "plugin/ascend/res_manager/stream_manager/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
std::vector<tensor::TensorPtr> ForeachLerpListAscendCustomize(const ValueTuplePtr &self, const ValueTuplePtr &tensors1,
                                                              const ValueTuplePtr &weight) {
  auto self_list = ForeachTupleToVector(self);
  auto other_list = ForeachTupleToVector(tensors1);
  auto weight_list = ForeachTupleToVector(weight);
  if (self_list.size() != other_list.size() || self_list.size() != weight_list.size()) {
    MS_EXCEPTION(ValueError) << "For '_foreach_lerp', 'self', 'tensors1' and 'weight' must have the same "
                             << "length, but got " << self_list.size() << ", " << other_list.size() << " and "
                             << weight_list.size() << ".";
  }
  auto outputs = AllocForeachOutputs({self_list, other_list, weight_list});
  TensorToDevice(self_list, other_list, weight_list);
  TensorMalloc(outputs);
  DISPATCH_ACLNN(aclnnForeachLerpList, self_list, other_list, weight_list, outputs);
  return outputs;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
