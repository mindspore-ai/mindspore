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
 * limitations under the License.plugin/device/cpu/hal/device
 */

#include "mindspore/ops/kernel/cpu/pyboost/customize/inplace_copy.h"
#include <memory>
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "infer/ops_func_impl/inplace_copy.h"
#include "mindspore/ops/ops_utils/memory_overlap.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void InplaceCopyCPUCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &src,
                             const BoolImmPtr &non_blocking) {
  MS_LOG(DEBUG) << "InplaceCopy cpu pyboost call start";
  op->set_outputs({dst});
  if (dst == src) {
    return;
  }
  if (dst->DataSize() == 0) {
    ops::CheckInplaceCopyShape(dst->shape(), src->shape());
    return;
  }

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), dst, src);
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, dst, src, non_blocking]() {
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(device_context, dst, src);
    // Identical views are a no-op even if the destination has broadcast dimensions.
    if (dst->unsafe_data() == src->unsafe_data() && dst->data_type() == src->data_type() &&
        dst->storage_offset() == src->storage_offset() && dst->shape() == src->shape() &&
        dst->stride() == src->stride()) {
      return;
    }
    ThrowExpectionWhenInternalOverlap(dst);
    ThrowExpectionWhenPartialOverlap(dst, src);

    const auto &input_address_info =
      PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), op->input_abs(), dst, src, non_blocking);
    const auto &output_address_info =
      PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), {op->input_abs()}, outputs);

    PyBoostUtils::LaunchKernel(op->primitive(), op->device_context(), input_address_info, output_address_info);
    MS_LOG(DEBUG) << "InplaceCopy cpu pyboost launch end";
  }));
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
