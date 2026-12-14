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
#include <memory>
#include <string>
#include "mindapi/base/types.h"
#include "utils/current_state.h"
#include "include/pynative/utils/runtime/op_runner.h"
#include "include/pynative/utils/pyboost/op_register.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/pyboost/functions/composite/empty.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "include/pynative/utils/pyboost/auto_generate/inplace_copy.h"
#include "include/runtime/pipeline/pipeline.h"
#include "infer/ops_func_impl/inplace_copy.h"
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

void CheckCrossDeviceCopyFormat(const TensorPtr &dst, const TensorPtr &src) {
  // These formats preserve the logical order of the dimensions in storage.
  const auto is_plain = [](Format format) {
    return format == Format::DEFAULT_FORMAT || format == Format::ND || format == Format::NCHW ||
           format == Format::NCDHW;
  };
  if (!is_plain(dst->format()) || !is_plain(src->format())) {
    MS_LOG(EXCEPTION) << "InplaceCopy between CPU and Ascend requires Default, ND, NCHW or NCDHW tensor formats.";
  }
}

std::shared_ptr<OpRunner> CreateAscendCopyRunner() {
  auto op = std::make_shared<OpRunner>(prim::kPrimInplaceCopy,
                                       runtime::OpRunner::GetDeviceContext(device::DeviceType::kAscend));
  op->set_stream_id(CurrentStream::id());
  return op;
}

bool CanCopyDirectly(const TensorPtr &dst, const TensorPtr &src) {
  if (dst->shape() != src->shape() || dst->data_type() != src->data_type()) {
    return false;
  }
  if (src->is_contiguous() && dst->is_contiguous()) {
    return true;
  }
  // Equal strides preserve element order. Density rules out holes that DMA would overwrite.
  const auto strides = src->stride();
  return strides == dst->stride() && IsNonOverlappingAndDense(src->shape(), strides);
}

void *GetCopyPointer(const TensorPtr &tensor, size_t bytes) {
  const auto &address = tensor->device_address();
  const auto item_size = abstract::TypeIdSize(tensor->data_type());
  const auto offset = tensor->storage_offset();
  const auto capacity = address->GetSize();
  if (item_size == 0 || bytes > capacity || offset > (capacity - bytes) / item_size) {
    MS_EXCEPTION(RuntimeError) << "InplaceCopy cannot transfer " << bytes << " bytes at element offset " << offset
                               << " within a storage of " << capacity << " bytes.";
  }
  // Both data_c() and GetMutablePtr() return the base of the allocation.
  auto *base = address->GetDeviceType() == device::DeviceType::kCPU ? tensor->data_c() : address->GetMutablePtr();
  MS_EXCEPTION_IF_NULL(base);
  return static_cast<char *>(base) + offset * item_size;
}

void KeepBuffersUntilCopyCompletes(const device::DeviceContext *device_context, size_t stream_id, const TensorPtr &dst,
                                   const TensorPtr &src) {
  // A packed source can lose its last Tensor reference as soon as the launch task returns.
  auto keep_buffers = [source_address = src->device_address(), target_address = dst->device_address()]() {
    (void)source_address;
    (void)target_address;
  };
  if (!device_context->device_res_manager_->LaunchCallback(keep_buffers, stream_id)) {
    MS_EXCEPTION(RuntimeError) << "InplaceCopy LaunchCallback failed, stream id: " << stream_id;
  }
}

bool IsComplexTensor(const TensorPtr &tensor) {
  return tensor->data_type() == kNumberTypeComplex || tensor->data_type() == kNumberTypeComplex64 ||
         tensor->data_type() == kNumberTypeComplex128;
}

void TransferHostToDevice(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &src,
                          bool non_blocking) {
  dst->set_sync_status(kNeedSyncDeviceToHost);
  const auto bytes = src->Size();

  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, dst, src, bytes, non_blocking]() {
    auto device_context = op->device_context();
    auto stream_id = op->stream_id();

    if (bytes > 0 && !common::IsCompileSimulation()) {
      void *dst_ptr = GetCopyPointer(dst, bytes);
      runtime::OpExecutor::DispatchLaunchTask([device_context, stream_id, dst, src, dst_ptr, bytes, non_blocking]() {
        runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative,
                                           runtime::ProfilerEvent::kPyNativeLaunchTask, "InplaceCopyH2D", false);
        device_context->device_res_manager_->BindDeviceToCurrentThread(false);
        void *src_ptr = GetCopyPointer(src, bytes);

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
          auto stream_ptr = device_context->device_res_manager_->GetStream(stream_id);
          auto ret_rt_memcpy =
            CALL_ASCEND_API(aclrtMemcpyAsync, dst_ptr, bytes, src_ptr, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream_ptr);
          if (ret_rt_memcpy != ACL_SUCCESS) {
            MS_LOG(EXCEPTION) << "For InplaceCopyH2D, aclrtMemcpyAsync call failed with error = " << ret_rt_memcpy
                              << ", src_ptr: " << src_ptr << ", dst_ptr: " << dst_ptr << ", copySize: " << bytes;
          }

          KeepBuffersUntilCopyCompletes(device_context, stream_id, dst, src);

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

void TransferDeviceToHost(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &src,
                          bool non_blocking, bool needs_writeback) {
  dst->set_sync_status(kNeedSyncHostToDevice);
  const auto bytes = src->Size();
  // A CPU writeback needs the data to be ready when the launch task returns.
  const bool async_copy = non_blocking && !needs_writeback;

  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, dst, src, bytes, async_copy,
                                                                          needs_writeback]() {
    auto device_context = op->device_context();
    auto stream_id = op->stream_id();

    if (bytes > 0 && !common::IsCompileSimulation()) {
      void *src_ptr = GetCopyPointer(src, bytes);
      runtime::OpExecutor::DispatchLaunchTask([device_context, stream_id, dst, src, src_ptr, bytes, async_copy]() {
        runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative,
                                           runtime::ProfilerEvent::kPyNativeLaunchTask, "InplaceCopyD2H", false);
        device_context->device_res_manager_->BindDeviceToCurrentThread(false);
        void *dst_ptr = GetCopyPointer(dst, bytes);

        if (!async_copy) {
          if (!device_context->device_res_manager_->SyncStream(stream_id)) {
            MS_LOG(EXCEPTION) << "SyncStream failed before blocking InplaceCopyD2H.";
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
          KeepBuffersUntilCopyCompletes(device_context, stream_id, dst, src);
          auto sync_mode = runtime::RuntimeConf::GetInstance()->launch_blocking();
          if (sync_mode && !device_context->device_res_manager_->SyncStream(stream_id)) {
            MS_LOG(EXCEPTION) << "SyncStream failed for InplaceCopyD2H AsyncCopy.";
          }
          MS_LOG(DEBUG) << "Launch InplaceCopyD2H AsyncCopy end";
        }
      });
      runtime::DeviceAddressUtils::ProcessCrossStreamAddress("inplace_copy_d2h", device_context, stream_id, dst, src);
      if (needs_writeback) {
        // Finish aclrtMemcpy on the launch queue before the next backend task reads the staging buffer.
        runtime::Pipeline::Get().launch_stage()->Wait();
      }
    }
  }));
}

TensorPtr CopyHostToHost(const TensorPtr &dst, const TensorPtr &src) {
  auto cpu_copy = CREATE_PYBOOST_OP(InplaceCopy, device::DeviceType::kCPU);
  return cpu_copy->Call(dst, src, std::make_shared<BoolImm>(false));
}

TensorPtr CopyDeviceToDevice(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &src) {
  MS_LOG(DEBUG) << "Run Ascend InplaceCopy kernel";
  op->set_outputs({dst});
  mindspore::pyboost::CheckMemoryOverlap({src}, {dst});
  DISPATCH_LAUNCH_ACLNN(aclnnInplaceCopy, dst, src);
  return op->output(0);
}

TensorPtr AllocateContiguousBuffer(const ShapeVector &shape, TypeId dtype, Device device) {
  return empty(ops::ConvertShapeVectorToValueTuple(shape), std::make_shared<Int64Imm>(static_cast<int64_t>(dtype)),
               std::make_shared<Int64Imm>(static_cast<int64_t>(device)));
}

TensorPtr CopyHostToDevice(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &host_src,
                           bool non_blocking) {
  // Preserve the existing H2D policy of writing complex destinations through ACLNN.
  const bool complex_dst = IsComplexTensor(dst);
  if (!complex_dst && CanCopyDirectly(dst, host_src)) {
    TransferHostToDevice(op, dst, host_src, non_blocking);
    return dst;
  }

  // Pack and convert in one CPU pass to preserve NaN payloads.
  auto dma_src = host_src;
  if (!host_src->is_contiguous() || host_src->data_type() != dst->data_type()) {
    auto packed = AllocateContiguousBuffer(host_src->shape(), dst->data_type(), DEVICE_CPU);
    dma_src = CopyHostToHost(packed, host_src);
  }

  // DMA transfers the source shape. ACLNN handles broadcasting and strided writes into dst.
  const bool needs_writeback = complex_dst || !dst->is_contiguous() || dst->shape() != dma_src->shape();
  const auto dma_dst =
    needs_writeback ? AllocateContiguousBuffer(dma_src->shape(), dma_src->data_type(), DEVICE_ASCEND) : dst;
  TransferHostToDevice(op, dma_dst, dma_src, non_blocking);
  return needs_writeback ? CopyDeviceToDevice(op, dst, dma_dst) : dst;
}

TensorPtr CopyDeviceToHost(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &device_src,
                           bool non_blocking) {
  if (CanCopyDirectly(dst, device_src)) {
    TransferDeviceToHost(op, dst, device_src, non_blocking, /*needs_writeback=*/false);
    return dst;
  }

  // Pack only the logical elements on the same stream as the subsequent DMA.
  auto dma_src = device_src;
  if (!device_src->is_contiguous()) {
    auto packed = AllocateContiguousBuffer(device_src->shape(), device_src->data_type(), DEVICE_ASCEND);
    dma_src = CopyDeviceToDevice(op, packed, device_src);
  }

  // Only a CPU writeback needs to wait for the DMA buffer before reading it.
  const bool needs_writeback =
    !dst->is_contiguous() || dst->shape() != dma_src->shape() || dst->data_type() != dma_src->data_type();
  const auto dma_dst =
    needs_writeback ? AllocateContiguousBuffer(dma_src->shape(), dma_src->data_type(), DEVICE_CPU) : dst;
  TransferDeviceToHost(op, dma_dst, dma_src, non_blocking, needs_writeback);
  return needs_writeback ? CopyHostToHost(dst, dma_dst) : dst;
}
}  // namespace

tensor::TensorPtr InplaceCopyAscendCustomize(const tensor::TensorPtr &dst, const tensor::TensorPtr &src,
                                             const BoolImmPtr &non_blocking) {
  using device::DeviceType;
  const auto dst_device = GetTensorDeviceType(dst, "dst");
  const auto src_device = GetTensorDeviceType(src, "src");
  MS_LOG(DEBUG) << "InplaceCopy Launch with dst tensor on " << GetDeviceNameByType(dst_device) << " and src tensor on "
                << GetDeviceNameByType(src_device) << " with non_blocking=" << non_blocking->value();

  ops::CheckInplaceCopyShape(dst->shape(), src->shape());
  if (dst->DataSize() == 0) {
    return dst;
  }

  if (src_device == DeviceType::kCPU && dst_device == DeviceType::kCPU) {
    return CopyHostToHost(dst, src);
  }

  const auto op = CreateAscendCopyRunner();
  if (src_device == DeviceType::kAscend && dst_device == DeviceType::kAscend) {
    return CopyDeviceToDevice(op, dst, src);
  }

  CheckCrossDeviceCopyFormat(dst, src);
  if (src_device == DeviceType::kCPU) {
    return CopyHostToDevice(op, dst, src, non_blocking->value());
  }
  return CopyDeviceToHost(op, dst, src, non_blocking->value());
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
