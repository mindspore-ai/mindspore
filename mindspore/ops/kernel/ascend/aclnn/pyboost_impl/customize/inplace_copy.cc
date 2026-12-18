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

#include "kernel/ascend/aclnn/pyboost_impl/customize/inplace_copy.h"
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "mindapi/base/types.h"
#include "utils/current_state.h"
#include "include/pynative/utils/runtime/op_runner.h"
#include "include/pynative/utils/pyboost/op_register.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/pyboost/functions/composite/empty.h"
#include "include/pynative/utils/pyboost/functions/composite/empty_like.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "include/pynative/utils/pyboost/auto_generate/inplace_copy.h"
#include "include/runtime/pipeline/pipeline.h"
#include "mindspore/ops/ops_utils/memory_overlap.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_i.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
device::DeviceType GetTensorDeviceType(const TensorPtr &tensor, const std::string &name) {
  auto addr = tensor->device_address();
  if (addr == nullptr) {
    MS_LOG(EXCEPTION) << "For InplaceCopy, " << name << " don't have device_address.";
  }
  auto device_type = addr->GetDeviceType();
  if (MS_UNLIKELY(device_type != device::DeviceType::kAscend && device_type != device::DeviceType::kCPU)) {
    MS_LOG(EXCEPTION) << "For InplaceCopy, device_type must be Ascend or CPU, but got "
                      << GetDeviceNameByType(device_type);
  }
  return device_type;
}

void *GetDeviceCopyPointer(const TensorPtr &tensor, size_t byte_offset) {
  auto ptr = tensor->device_address()->GetMutablePtr();
  return ptr == nullptr || byte_offset == 0 ? ptr : static_cast<char *>(ptr) + byte_offset;
}

bool IsComplexTensor(const TensorPtr &tensor) {
  return tensor->data_type() == kNumberTypeComplex || tensor->data_type() == kNumberTypeComplex64 ||
         tensor->data_type() == kNumberTypeComplex128;
}

tensor::TensorPtr InplaceCopyOnAscend(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &src) {
  MS_LOG(DEBUG) << "Run Ascend InplaceCopy kernel";
  op->set_outputs({dst});
  mindspore::pyboost::CheckMemoryOverlap({src}, {dst});
  DISPATCH_LAUNCH_ACLNN(aclnnInplaceCopy, dst, src);
  return op->output(0);
}

void TransferHostToDevice(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &src, size_t bytes,
                          size_t dst_byte_offset, bool non_blocking) {
  dst->set_sync_status(kNeedSyncDeviceToHost);

  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, dst, src, bytes, dst_byte_offset,
                                                                          non_blocking]() {
    auto device_context = op->device_context();
    auto stream_id = op->stream_id();

    if (bytes > 0 && !common::IsCompileSimulation()) {
      void *dst_ptr = GetDeviceCopyPointer(dst, dst_byte_offset);
      runtime::OpExecutor::DispatchLaunchTask([device_context, stream_id, dst, src, dst_ptr, bytes, non_blocking]() {
        runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative,
                                           runtime::ProfilerEvent::kPyNativeLaunchTask, "InplaceCopyH2D", false);
        device_context->device_res_manager_->BindDeviceToCurrentThread(false);
        void *src_ptr = src->data_c();
        MS_EXCEPTION_IF_NULL(src_ptr);

        if (MS_UNLIKELY(dst_ptr == nullptr)) {
          MS_LOG(ERROR) << "dst device_ptr: " << dst_ptr << ", Maybe you free the device memory before InplaceCopyH2D"
                        << ", Check if dst.storage().resize_(0) is used before copy_.";
        }

        if (!non_blocking) {
          if (!device_context->device_res_manager_->SyncStream(stream_id)) {
            MS_LOG(EXCEPTION) << "For InplaceCopyH2D, SyncStream failed with non_blocking = " << non_blocking;
          }
          auto ret_rt_memcpy = CALL_ASCEND_API(aclrtMemcpy, dst_ptr, bytes, src_ptr, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
          if (ret_rt_memcpy != ACL_SUCCESS) {
            MS_LOG(EXCEPTION) << "For InplaceCopyH2D, aclrtMemcpy call failed with error = " << ret_rt_memcpy
                              << ", src_ptr: " << src_ptr << ", dst_ptr: " << dst_ptr << ", copySize: " << bytes;
          }
          MS_LOG(DEBUG) << "Launch InplaceCopyH2D SyncCopy end";
        } else {
          // call aclrtMemcpyAsync to copy host tor device async
          auto stream_ptr = device_context->device_res_manager_->GetStream(stream_id);
          auto ret_rt_memcpy =
            CALL_ASCEND_API(aclrtMemcpyAsync, dst_ptr, bytes, src_ptr, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream_ptr);
          if (ret_rt_memcpy != ACL_SUCCESS) {
            MS_LOG(EXCEPTION) << "For InplaceCopyH2D, aclrtMemcpyAsync call failed with error = " << ret_rt_memcpy
                              << ", src_ptr: " << src_ptr << ", dst_ptr: " << dst_ptr << ", copySize: " << bytes;
          }

          auto keep_buffers = [source_address = src->device_address(), target_address = dst->device_address()]() {
            (void)source_address;
            (void)target_address;
          };
          if (!device_context->device_res_manager_->LaunchCallback(keep_buffers, stream_id)) {
            MS_LOG(EXCEPTION) << "InplaceCopyH2D LaunchCallback failed, stream id:" << stream_id;
          }

          auto sync_mode = runtime::RuntimeConf::GetInstance()->launch_blocking();
          if (sync_mode && !device_context->device_res_manager_->SyncStream(stream_id)) {
            MS_LOG(EXCEPTION) << "SyncStream failed for InplaceCopyH2D AsyncCopy.";
          }
          MS_LOG(DEBUG) << "Launch InplaceCopyH2D AsyncCopy end";
        }
      });
      runtime::DeviceAddressUtils::ProcessCrossStreamAddress("inplace_copy_h2d", device_context, stream_id, dst, src);
    }
  }));
}

void TransferDeviceToHost(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &src, size_t bytes,
                          size_t src_byte_offset, bool non_blocking) {
  dst->set_sync_status(kNeedSyncHostToDevice);

  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, dst, src, bytes, src_byte_offset,
                                                                          non_blocking]() {
    auto device_context = op->device_context();
    auto stream_id = op->stream_id();

    if (bytes > 0 && !common::IsCompileSimulation()) {
      void *src_ptr = GetDeviceCopyPointer(src, src_byte_offset);
      runtime::OpExecutor::DispatchLaunchTask([device_context, stream_id, dst, src, src_ptr, bytes, non_blocking]() {
        runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative,
                                           runtime::ProfilerEvent::kPyNativeLaunchTask, "InplaceCopyD2H", false);
        device_context->device_res_manager_->BindDeviceToCurrentThread(false);
        void *dst_ptr = dst->data_c();
        MS_EXCEPTION_IF_NULL(dst_ptr);

        if (MS_UNLIKELY(src_ptr == nullptr)) {
          MS_LOG(ERROR) << "src device_ptr: " << src_ptr << ", Maybe you free the device memory before InplaceCopyD2H"
                        << ", Check if src.storage().resize_(0) is used before copy_.";
        }

        if (!non_blocking) {
          if (!device_context->device_res_manager_->SyncStream(stream_id)) {
            MS_LOG(EXCEPTION) << "For InplaceCopyD2H, SyncStream failed with non_blocking = " << non_blocking;
          }
          auto ret_rt_memcpy = CALL_ASCEND_API(aclrtMemcpy, dst_ptr, bytes, src_ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
          if (ret_rt_memcpy != ACL_SUCCESS) {
            MS_LOG(EXCEPTION) << "For InplaceCopyD2H, aclrtMemcpy call failed with error = " << ret_rt_memcpy
                              << ", src_ptr: " << src_ptr << ", dst_ptr: " << dst_ptr << ", copySize: " << bytes;
          }
          MS_LOG(DEBUG) << "Launch InplaceCopyD2H SyncCopy end";
        } else {
          auto stream_ptr = device_context->device_res_manager_->GetStream(stream_id);
          auto ret_rt_memcpy =
            CALL_ASCEND_API(aclrtMemcpyAsync, dst_ptr, bytes, src_ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream_ptr);
          if (ret_rt_memcpy != ACL_SUCCESS) {
            MS_LOG(EXCEPTION) << "For InplaceCopyD2H, aclrtMemcpyAsync call failed with error = " << ret_rt_memcpy
                              << ", src_ptr: " << src_ptr << ", dst_ptr: " << dst_ptr << ", copySize: " << bytes;
          }
          auto sync_mode = runtime::RuntimeConf::GetInstance()->launch_blocking();
          if (sync_mode && !device_context->device_res_manager_->SyncStream(stream_id)) {
            MS_LOG(EXCEPTION) << "SyncStream failed for InplaceCopyD2H AsyncCopy.";
          }
          MS_LOG(DEBUG) << "Launch InplaceCopyD2H AsyncCopy end";
        }
      });
      runtime::DeviceAddressUtils::ProcessCrossStreamAddress("inplace_copy_d2h", device_context, stream_id, dst, src);
    }
  }));
}

bool HasPlainCopyFormat(const TensorPtr &tensor) {
  const auto format = tensor->format();
  return format == Format::DEFAULT_FORMAT || format == Format::ND;
}

bool CanCopyDirectly(const TensorPtr &dst, const TensorPtr &src, size_t cpu_offset) {
  // data_c() addresses the start of CPU backing storage.
  return cpu_offset == 0 && dst->shape() == src->shape() && dst->data_type() == src->data_type() &&
         src->is_contiguous() && dst->is_contiguous();
}

TensorPtr MakePrivateStorageView(const TensorPtr &src, Device device, size_t bytes) {
  const auto item_size = src->DataItemSize();
  MS_EXCEPTION_IF_CHECK_FAIL(item_size > 0, "InplaceCopy cannot stage a source with an invalid element size.");
  const auto item_bytes = static_cast<size_t>(item_size);
  const auto elements = bytes / item_bytes + (bytes % item_bytes != 0);
  if (elements > static_cast<size_t>(std::numeric_limits<int64_t>::max()) ||
      elements > std::numeric_limits<size_t>::max() / item_bytes) {
    MS_LOG(EXCEPTION) << "InplaceCopy cannot allocate a private buffer for " << bytes << " source bytes.";
  }

  const auto extent = static_cast<int64_t>(elements);
  auto size = std::make_shared<ValueTuple>(std::vector<ValuePtr>{MakeValue(extent)});
  auto dtype = std::make_shared<Int64Imm>(static_cast<int64_t>(src->data_type()));
  auto target = std::make_shared<Int64Imm>(static_cast<int64_t>(device));
  auto backing = empty(size, dtype, target);
  auto view = tensor::from_spec(src->data_type(), src->shape(), device::DeviceType::kNone);
  view->set_device_address(backing->device_address());
  // Only the private view's backing is flat. Logical indexing must match the source.
  view->set_storage_info(std::make_shared<TensorStorageInfo>(
    src->shape(), src->stride(), src->storage_offset(), ShapeVector{extent}, ShapeVector{1}, src->is_contiguous()));
  return view;
}

TensorPtr CopyDeviceToDevice(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &src) {
  return InplaceCopyOnAscend(op, dst, src);
}

TensorPtr CopyHostToHost(const TensorPtr &dst, const TensorPtr &src) {
  auto cpu_copy = CREATE_PYBOOST_OP(InplaceCopy, device::DeviceType::kCPU);
  return cpu_copy->Call(dst, src, std::make_shared<BoolImm>(false));
}

TensorPtr CopyHostToDevice(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &host_src,
                           bool non_blocking) {
  auto src = host_src;
  if (src->data_type() != dst->data_type()) {
    // Convert logical elements on CPU to preserve NaN payloads and keep broadcasting on the device.
    auto dtype = std::make_shared<Int64Imm>(static_cast<int64_t>(dst->data_type()));
    auto converted = empty_like(src, dtype, std::nullopt);
    src = CopyHostToHost(converted, src);
  }
  if (CanCopyDirectly(dst, src, src->storage_offset()) && !IsComplexTensor(src)) {
    const auto dst_byte_offset = mindspore::abstract::TypeIdSize(dst->data_type()) * dst->storage_offset();
    TransferHostToDevice(op, dst, src, src->Size(), dst_byte_offset, non_blocking);
    return dst;
  }

  const auto bytes = src->device_address()->GetSize();
  auto device_view = MakePrivateStorageView(src, DEVICE_ASCEND, bytes);
  // Transfer all source backing bytes from base to base. Only ACLNN writes the real destination.
  TransferHostToDevice(op, device_view, src, bytes, /*dst_byte_offset=*/0, non_blocking);
  return CopyDeviceToDevice(op, dst, device_view);
}

TensorPtr CopyDeviceToHost(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &src,
                           bool non_blocking) {
  if (CanCopyDirectly(dst, src, dst->storage_offset())) {
    const auto src_byte_offset = mindspore::abstract::TypeIdSize(src->data_type()) * src->storage_offset();
    TransferDeviceToHost(op, dst, src, src->Size(), src_byte_offset, non_blocking);
    return dst;
  }

  const auto bytes = src->device_address()->GetSize();
  auto host_view = MakePrivateStorageView(src, DEVICE_CPU, bytes);
  TransferDeviceToHost(op, host_view, src, bytes, /*src_byte_offset=*/0, /*non_blocking=*/false);
  // CPU copy reads on the backend queue after the synchronous DMA has completed on the launch queue.
  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([]() { runtime::Pipeline::Get().launch_stage()->Wait(); }));
  return CopyHostToHost(dst, host_view);
}
}  // namespace

tensor::TensorPtr InplaceCopyAscendCustomize(const tensor::TensorPtr &dst, const tensor::TensorPtr &src,
                                             const BoolImmPtr &non_blocking) {
  const auto dst_device_type = GetTensorDeviceType(dst, "dst");
  const auto src_device_type = GetTensorDeviceType(src, "src");
  MS_LOG(DEBUG) << "InplaceCopy Launch with dst tensor on " << GetDeviceNameByType(dst_device_type)
                << " and src tensor on " << GetDeviceNameByType(src_device_type)
                << " with non_blocking=" << non_blocking->value();

  if (dst->DataSize() == 0) {
    return dst;
  }
  if (dst_device_type == device::DeviceType::kCPU) {
    // The native CPU callback would replace a non-contiguous destination before writing it.
    if (!dst->is_contiguous() && !ops::IsOpPluginKernel("InplaceCopy")) {
      MS_LOG(EXCEPTION) << "InplaceCopy requires the CPU plugin to write a non-contiguous CPU destination.";
    }
    if (src_device_type == device::DeviceType::kCPU) {
      return CopyHostToHost(dst, src);
    }
  }

  auto op = std::make_shared<OpRunner>(prim::kPrimInplaceCopy,
                                       runtime::OpRunner::GetDeviceContext(device::DeviceType::kAscend));
  op->set_stream_id(CurrentStream::id());
  if (dst_device_type == src_device_type) {
    return CopyDeviceToDevice(op, dst, src);
  }
  if (!HasPlainCopyFormat(dst) || !HasPlainCopyFormat(src)) {
    MS_LOG(EXCEPTION) << "InplaceCopy between CPU and Ascend requires Default or ND tensor formats.";
  }
  if (dst_device_type == device::DeviceType::kAscend) {
    return CopyHostToDevice(op, dst, src, non_blocking->value());
  }
  return CopyDeviceToHost(op, dst, src, non_blocking->value());
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
