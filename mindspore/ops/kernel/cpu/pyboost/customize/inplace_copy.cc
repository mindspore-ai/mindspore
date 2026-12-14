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
#include "ir/tensor_new.h"
#include "mindspore/ops/kernel/cpu/copy_with_slice_cpu_kernel.h"
#include "mindspore/ops/ops_utils/memory_overlap.h"
#include "utils/ms_utils.h"
#include "view/broadcast_to_strides_calc.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
bool HasCompactStorage(const TensorPtr &tensor) {
  return tensor->is_contiguous() && tensor->storage_offset() == 0 &&
         tensor->device_address()->GetSize() == tensor->Size();
}

TensorPtr BroadcastCopySource(const TensorPtr &src, const ShapeVector &shape) {
  if (src->shape() == shape) {
    return src;
  }
  auto layouts = ops::BroadcastToBasicTypeCalc(src, shape);
  auto view = tensor::from_spec(src->data_type(), shape, device::DeviceType::kNone);
  view->set_device_address(src->device_address());
  view->set_storage_info(layouts.front());
  return view;
}

TensorPtr MakeCompactCopyBuffer(const std::shared_ptr<OpRunner> &op, const TensorPtr &like) {
  auto buffer = PyBoostUtils::CreateOutTensor(like->data_type(), like->shape());
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), {buffer});
  return buffer;
}

void CopyWithSliceOnCpu(const TensorPtr &dst, const TensorPtr &src) {
  auto dst_storage = dst->storage_info();
  if (dst_storage == nullptr) {
    dst_storage = std::make_shared<TensorStorageInfo>(dst->shape(), dst->stride(), dst->shape(), dst->stride(), true);
  }
  CopyWithSliceCpuKernel copy_kernel;
  if (!copy_kernel.LaunchCopyWithSlice(dst->data_type(), src->storage_info(), src->device_address(), dst_storage,
                                       dst->device_address())) {
    MS_LOG(EXCEPTION) << "CPU InplaceCopy could not copy the tensor view.";
  }
}

void LaunchCompactCopy(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &src,
                       const BoolImmPtr &non_blocking) {
  const auto device_context = op->device_context();
  const auto inputs = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), {}, dst, src, non_blocking);
  const auto outputs = PyBoostUtils::GetAddressInfo(device_context, op->stream_id(), {}, dst);
  PyBoostUtils::LaunchKernel(op->primitive(), device_context, inputs, outputs);
}
}  // namespace

void InplaceCopyCPUCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &src,
                             const BoolImmPtr &non_blocking) {
  MS_LOG(DEBUG) << "InplaceCopy cpu pyboost call start";
  const auto &dst_address = dst->device_address();
  const auto &src_address = src->device_address();
  MS_EXCEPTION_IF_NULL(dst_address);
  MS_EXCEPTION_IF_NULL(src_address);
  if (dst_address->GetDeviceType() != device::DeviceType::kCPU ||
      src_address->GetDeviceType() != device::DeviceType::kCPU) {
    MS_LOG(EXCEPTION) << "CPU InplaceCopy requires both tensors to be on CPU.";
  }

  ThrowExpectionWhenInternalOverlap(dst);
  op->set_outputs({dst});
  if (dst->Size() == 0 || dst == src) {
    return;
  }

  const auto source_view = BroadcastCopySource(src, dst->shape());
  const bool src_compact = HasCompactStorage(source_view);
  const bool dst_compact = HasCompactStorage(dst);
  const bool has_view_storage = !src_compact || !dst_compact;
  const bool copy_view_directly = has_view_storage && dst->data_type() == source_view->data_type();
  // The flat kernel uses backing byte sizes. Give it compact storage when casting a view.
  const auto copy_src = src_compact || copy_view_directly ? source_view : MakeCompactCopyBuffer(op, source_view);
  const auto copy_dst = dst_compact || copy_view_directly ? dst : MakeCompactCopyBuffer(op, dst);

  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(
    [op, dst, src, source_view, copy_dst, copy_src, non_blocking, has_view_storage, copy_view_directly]() {
      auto device_context = op->device_context();
      PyBoostUtils::MallocOpInputs(device_context, dst, src);
      if (has_view_storage) {
        if (common::IsCompileSimulation()) {
          return;
        }
        ThrowExpectionWhenPartialOverlap(dst, src);
      }
      if (copy_view_directly) {
        CopyWithSliceOnCpu(dst, source_view);
        return;
      }

      if (copy_src != source_view) {
        PyBoostUtils::MallocOpOutputs(device_context, {copy_src});
        CopyWithSliceOnCpu(copy_src, source_view);
      }
      if (copy_dst != dst) {
        PyBoostUtils::MallocOpOutputs(device_context, {copy_dst});
      }
      LaunchCompactCopy(op, copy_dst, copy_src, non_blocking);
      if (copy_dst != dst) {
        CopyWithSliceOnCpu(dst, copy_dst);
      }
      MS_LOG(DEBUG) << "InplaceCopy cpu pyboost launch end";
    }));
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
