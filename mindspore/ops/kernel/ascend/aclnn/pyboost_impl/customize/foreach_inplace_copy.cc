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

#include "kernel/ascend/aclnn/pyboost_impl/customize/foreach_inplace_copy.h"
#include "infer/ops_func_impl/foreach_inplace_copy.h"
#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <utility>
#include "include/backend/common/device_address_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "include/pynative/utils/runtime/op_runner.h"
#include "include/runtime/hardware_abstract/device_context/device_context_manager.h"
#include "include/runtime/pipeline/pipeline.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "mindspore/ops/ops_utils/memory_overlap.h"
#include "plugin/ascend/res_manager/symbol_interface/acl_rt_symbol.h"
#include "runtime/hardware_abstract/utils.h"
#include "utils/current_state.h"
#include "utils/ms_context.h"
#include "utils/ms_utils_secure.h"
#include "utils/value_utils.h"

namespace mindspore::kernel::pyboost {
namespace {
constexpr size_t kCopyChunk = 48;
using Tensors = std::vector<TensorPtr>;

bool OnDevice(const TensorPtr &value) { return value->device_type() == device::DeviceType::kAscend; }

bool SupportsND() {
  const auto soc = MsContext::GetInstance()->ascend_soc_version();
  return soc == "ascend910b" || soc == "ascend910_93" || soc == "ascend950";
}

bool Dense(const TensorPtr &value) {
  if (value->is_contiguous()) {
    return true;
  }
  const auto &shape = value->shape();
  const auto &stride = value->stride();
  std::vector<size_t> axes(shape.size());
  std::iota(axes.begin(), axes.end(), 0);
  std::sort(axes.begin(), axes.end(), [&stride](size_t a, size_t b) { return stride[a] < stride[b]; });
  int64_t expected = 1;
  for (auto axis : axes) {
    if (shape[axis] == 0) {
      return true;
    }
    if (shape[axis] != 1) {
      if (stride[axis] != expected) {
        return false;
      }
      expected *= shape[axis];
    }
  }
  return true;
}

bool MatchingDense(const Tensors &dst, const Tensors &src) {
  const auto type = dst.front()->data_type();
  const auto device_id = dst.front()->device_address()->device_id();
  for (size_t i = 0; i < dst.size(); ++i) {
    if (!OnDevice(dst[i]) || !OnDevice(src[i]) || dst[i]->data_type() != type || src[i]->data_type() != type ||
        dst[i]->device_address()->device_id() != device_id || src[i]->device_address()->device_id() != device_id ||
        dst[i]->shape() != src[i]->shape() || !Dense(dst[i]) || !Dense(src[i])) {
      return false;
    }
    for (size_t axis = 0; axis < dst[i]->shape().size(); ++axis) {
      if (dst[i]->shape()[axis] != 1 && dst[i]->stride()[axis] != src[i]->stride()[axis]) {
        return false;
      }
    }
  }
  return true;
}

bool FastType(TypeId type) {
  return type == kNumberTypeFloat16 || type == kNumberTypeFloat32 || type == kNumberTypeBFloat16 ||
         type == kNumberTypeInt32 || type == kNumberTypeInt64 || type == kNumberTypeFloat64 ||
         type == kNumberTypeBool || type == kNumberTypeInt8 || type == kNumberTypeUInt8 || type == kNumberTypeInt16;
}

bool CrossDtype(const Tensors &dst, const Tensors &src) {
#if defined(CANN_VERSION_NUM) && CANN_VERSION_NUM >= 90100000
  return std::equal(dst.begin(), dst.end(), src.begin(), [](const auto &d, const auto &s) {
    const auto dt = d->data_type();
    const auto st = s->data_type();
    return (st == kNumberTypeFloat32 && (dt == kNumberTypeFloat16 || dt == kNumberTypeBFloat16)) ||
           (dt == kNumberTypeFloat32 && (st == kNumberTypeFloat16 || st == kNumberTypeBFloat16));
  });
#else
  return false;
#endif
}

void *DataPtr(const TensorPtr &value) {
  const auto &address = value->device_address();
  MS_EXCEPTION_IF_NULL(address);
  auto pointer = static_cast<char *>(address->GetMutablePtr());
  return pointer == nullptr ? nullptr
                            : pointer + LongToSize(value->storage_offset()) * abstract::TypeIdSize(value->data_type());
}

// Expand/contiguous is part of PTA's non-contiguous host copy path. Use the
// existing generic storage task on the input's actual device, not an old ops primitive.
TensorPtr ExpandContiguous(const TensorPtr &value, const ShapeVector &shape) {
  if (value->shape() == shape && value->is_contiguous() && value->storage_offset() == 0) {
    return value;
  }
  if (value->shape().size() > shape.size()) {
    MS_EXCEPTION(RuntimeError) << "For '_foreach_copy_', source cannot broadcast to destination.";
  }
  const auto offset = shape.size() - value->shape().size();
  ShapeVector strides(shape.size(), 0);
  for (size_t i = 0; i < value->shape().size(); ++i) {
    if (value->shape()[i] != shape[i + offset] && value->shape()[i] != 1) {
      MS_EXCEPTION(RuntimeError) << "For '_foreach_copy_', source cannot broadcast to destination.";
    }
    if (value->shape()[i] != 1) {
      strides[i + offset] = value->stride()[i];
    }
  }
  auto expanded = std::make_shared<tensor::Tensor>(*value);
  expanded->set_shape(shape);
  const auto &storage = value->storage_info();
  const auto &original_shape = storage == nullptr ? value->shape() : storage->ori_shape;
  const auto &original_strides = storage == nullptr ? value->stride() : storage->ori_strides;
  expanded->set_storage_info(std::make_shared<TensorStorageInfo>(shape, strides, LongToSize(value->storage_offset()),
                                                                 original_shape, original_strides, false));
  const auto address = PyBoostUtils::MakeContiguousDeviceAddress(expanded);
  return std::make_shared<tensor::Tensor>(value->data_type(), shape, address);
}

TensorPtr HostCast(const TensorPtr &value, TypeId type) {
  if (value->data_type() == type) {
    return value;
  }
  auto contiguous = ExpandContiguous(value, value->shape());
  return std::make_shared<tensor::Tensor>(*contiguous, type);
}

void HostCopy(const TensorPtr &dst, const TensorPtr &src) {
  mindspore::pyboost::CheckMemoryOverlap({src}, {dst});
  auto source = HostCast(ExpandContiguous(src, dst->shape()), dst->data_type());
  if (dst->is_contiguous()) {
    const auto size = LongToSize(source->DataNBytes());
    if (size == 0 || DataPtr(dst) == DataPtr(source)) {
      return;
    }
    // The generic CPU slice kernel requires destination storage metadata. A
    // contiguous host copy uses its ordinary byte copy path instead, as PTA CPU copy_.
    if (common::huge_memcpy(static_cast<uint8_t *>(DataPtr(dst)), LongToSize(dst->DataNBytes()),
                            static_cast<const uint8_t *>(DataPtr(source)), size) != EOK) {
      MS_EXCEPTION(RuntimeError) << "For '_foreach_copy_', contiguous host copy failed.";
    }
    return;
  }
  const auto cpu = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext({device::DeviceType::kCPU, 0});
  cpu->Initialize();
  if (!cpu->GetKernelExecutor()->ExecuteKernelTask(runtime::KernelTaskType::kCOPY_TASK, {dst, source}, {dst},
                                                   CurrentStream::id())) {
    MS_EXCEPTION(RuntimeError) << "For '_foreach_copy_', host storage copy failed.";
  }
}

bool CanBatch(const Tensors &dst, const Tensors &src, bool non_blocking) {
#if defined(CANN_VERSION_NUM) && CANN_VERSION_NUM >= 90200000
  if (!SupportsND() || !(non_blocking ? static_cast<bool>(device::ascend::aclrtMemcpyBatchAsync_)
                                      : static_cast<bool>(device::ascend::aclrtMemcpyBatch_))) {
    return false;
  }
  const bool to_device = OnDevice(dst.front());
  const auto current_id = CurrentDeviceContext::get()->device_context_key().device_id_;
  const auto id = (to_device ? dst.front() : src.front())->device_address()->device_id();
  if (to_device == OnDevice(src.front()) || (non_blocking && id != current_id)) {
    return false;
  }
  for (size_t i = 0; i < dst.size(); ++i) {
    if (OnDevice(dst[i]) != to_device || OnDevice(src[i]) == to_device || !dst[i]->is_contiguous() ||
        !src[i]->is_contiguous() || (to_device ? dst[i] : src[i])->device_address()->device_id() != id) {
      return false;
    }
  }
  return true;
#else
  return false;
#endif
}

void Transfer(const Tensors &dst, const Tensors &src, bool non_blocking, bool batch,
              const std::function<void()> &after = nullptr) {
  const auto context = CurrentDeviceContext::get();
  const auto stream_id = CurrentStream::id();
  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>([context, stream_id, dst, src, non_blocking, batch, after]() {
      runtime::OpExecutor::DispatchLaunchTask([context, stream_id, dst, src, non_blocking, batch, after]() {
        context->device_res_manager_->BindDeviceToCurrentThread(false);
        const auto stream = context->device_res_manager_->GetStream(stream_id);
        if (!non_blocking && !context->device_res_manager_->SyncStream(stream_id)) {
          MS_EXCEPTION(RuntimeError) << "For '_foreach_copy_', stream synchronization failed.";
        }
        aclError ret = ACL_SUCCESS;
#if defined(CANN_VERSION_NUM) && CANN_VERSION_NUM >= 90200000
        if (batch) {
          std::vector<void *> destinations;
          std::vector<void *> sources;
          std::vector<size_t> capacities;
          std::vector<size_t> sizes;
          std::vector<size_t> indexes;
          std::vector<aclrtMemcpyBatchAttr> attributes(dst.size());
          for (size_t i = 0; i < dst.size(); ++i) {
            destinations.push_back(DataPtr(dst[i]));
            sources.push_back(DataPtr(src[i]));
            capacities.push_back(LongToSize(dst[i]->DataNBytes()));
            sizes.push_back(LongToSize(src[i]->DataNBytes()));
            indexes.push_back(i);
            attributes[i].dstLoc.type = OnDevice(dst[i]) ? ACL_MEM_LOCATION_TYPE_DEVICE : ACL_MEM_LOCATION_TYPE_HOST;
            attributes[i].srcLoc.type = OnDevice(src[i]) ? ACL_MEM_LOCATION_TYPE_DEVICE : ACL_MEM_LOCATION_TYPE_HOST;
            attributes[i].dstLoc.id = static_cast<int32_t>(dst[i]->device_address()->device_id());
            attributes[i].srcLoc.id = static_cast<int32_t>(src[i]->device_address()->device_id());
          }
          size_t failed = std::numeric_limits<size_t>::max();
          if (non_blocking) {
            ret =
              CALL_ASCEND_API(aclrtMemcpyBatchAsync, destinations.data(), capacities.data(), sources.data(),
                              sizes.data(), dst.size(), attributes.data(), indexes.data(), dst.size(), &failed, stream);
          } else {
            ret = CALL_ASCEND_API(aclrtMemcpyBatch, destinations.data(), capacities.data(), sources.data(),
                                  sizes.data(), dst.size(), attributes.data(), indexes.data(), dst.size(), &failed);
          }
        } else {
#endif
          const auto kind = OnDevice(dst.front()) ? ACL_MEMCPY_HOST_TO_DEVICE : ACL_MEMCPY_DEVICE_TO_HOST;
          if (non_blocking) {
            ret = CALL_ASCEND_API(aclrtMemcpyAsync, DataPtr(dst.front()), LongToSize(dst.front()->DataNBytes()),
                                  DataPtr(src.front()), LongToSize(src.front()->DataNBytes()), kind, stream);
          } else {
            ret = CALL_ASCEND_API(aclrtMemcpy, DataPtr(dst.front()), LongToSize(dst.front()->DataNBytes()),
                                  DataPtr(src.front()), LongToSize(src.front()->DataNBytes()), kind);
          }
#if defined(CANN_VERSION_NUM) && CANN_VERSION_NUM >= 90200000
        }
#endif
        if (ret != ACL_SUCCESS) {
          MS_EXCEPTION(RuntimeError) << "For '_foreach_copy_', " << (batch ? "batch " : "")
                                     << "memory copy failed with error " << ret << ".";
        }
        if (non_blocking) {
          auto keep_alive = [dst, src, after]() {
            (void)dst;
            (void)src;
            if (after) {
              after();
            }
          };
          if (!context->device_res_manager_->LaunchCallback(keep_alive, stream_id)) {
            MS_EXCEPTION(RuntimeError) << "For '_foreach_copy_', transfer callback registration failed.";
          }
        } else if (after) {
          after();
        }
      });
      for (size_t i = 0; i < dst.size(); ++i) {
        runtime::DeviceAddressUtils::ProcessCrossStreamAddress("foreach_copy", context, stream_id, dst[i], src[i]);
      }
    }));
}

void SlowCopy(const TensorPtr &dst, const TensorPtr &src, bool non_blocking) {
  if (OnDevice(dst) && OnDevice(src)) {
    mindspore::pyboost::CheckMemoryOverlap({src}, {dst});
    DISPATCH_ACLNN(aclnnInplaceCopy, dst, src);
    return;
  }
  if (!OnDevice(dst) && !OnDevice(src)) {
    HostCopy(dst, src);
    return;
  }
  if (dst->shape() == src->shape() && dst->data_type() == src->data_type() && dst->is_contiguous() &&
      src->is_contiguous()) {
    Transfer({dst}, {src}, non_blocking, false);
    return;
  }
  if (OnDevice(dst)) {
    // PTA casts a blocking H2D input on host, while nonblocking casts after DMA.
    auto host = non_blocking ? src : HostCast(src, dst->data_type());
    host = ExpandContiguous(host, dst->shape());
    if (dst->is_contiguous() && dst->data_type() == host->data_type()) {
      Transfer({dst}, {host}, non_blocking, false);
      return;
    }
    auto temp = std::make_shared<tensor::Tensor>(host->data_type(), dst->shape());
    TensorMalloc(temp);
    Transfer({temp}, {host}, non_blocking, false);
    if (temp->data_type() == dst->data_type()) {
      DISPATCH_ACLNN(aclnnInplaceCopy, dst, temp);
    } else {
      DISPATCH_ACLNN(aclnnCast, temp, dst->data_type(), dst);
    }
    return;
  }
  // PTA's nonblocking D2H casts on device before transfer. A blocking copy casts
  // the returned host temporary during its final CPU storage copy.
  auto source = src;
  if (non_blocking && source->data_type() != dst->data_type()) {
    source = ExpandContiguous(source, source->shape());
    auto cast = std::make_shared<tensor::Tensor>(dst->data_type(), source->shape());
    TensorMalloc(cast);
    DISPATCH_ACLNN(aclnnCast, source, dst->data_type(), cast);
    source = cast;
  }
  source = ExpandContiguous(source, dst->shape());
  if (dst->is_contiguous() && source->data_type() == dst->data_type()) {
    Transfer({dst}, {source}, non_blocking, false);
    return;
  }
  auto host = std::make_shared<tensor::Tensor>(source->data_type(), dst->shape());
  Transfer({host}, {source}, non_blocking, false, [dst, host]() { HostCopy(dst, host); });
}

void CopyGroup(const Tensors &dst, const Tensors &src, bool non_blocking, bool has_foreach, bool can_batch) {
  const bool cross_dtype = CrossDtype(dst, src);
  if (has_foreach && SupportsND() && (MatchingDense(dst, src) || cross_dtype) && FastType(src.front()->data_type())) {
    if (!std::all_of(dst.begin(), dst.end(), OnDevice) || !std::all_of(src.begin(), src.end(), OnDevice)) {
      MS_EXCEPTION(RuntimeError) << "Expected all tensors to be on the same NPU device for foreach copy fast route.";
    }
    for (size_t start = 0; start < dst.size(); start += kCopyChunk) {
      const auto end = std::min(start + kCopyChunk, dst.size());
      const Tensors inputs(src.begin() + start, src.begin() + end);
      const Tensors outputs(dst.begin() + start, dst.begin() + end);
      DISPATCH_ACLNN(aclnnForeachCopy, inputs, outputs);
    }
    return;
  }
  if (can_batch) {
    Transfer(dst, src, non_blocking, true);
    return;
  }
  for (size_t i = 0; i < dst.size(); ++i) {
    SlowCopy(dst[i], src[i], non_blocking);
  }
}
}  // namespace

std::vector<TensorPtr> ForeachInplaceCopyAscendCustomize(const ValueTuplePtr &self, const ValueTuplePtr &src,
                                                         const BoolImmPtr &non_blocking) {
  const auto dst = ConvertValueTupleToVector<TensorPtr>(self);
  const auto sources = ConvertValueTupleToVector<TensorPtr>(src);
  if (dst.empty() || dst.size() != sources.size()) {
    MS_EXCEPTION(RuntimeError) << "For '_foreach_copy_', expected nonempty Tensor lists with equal lengths.";
  }
  static const bool has_foreach = device::ascend::GetOpApiFunc("aclnnForeachCopy") != nullptr &&
                                  device::ascend::GetOpApiFunc("aclnnForeachCopyGetWorkspaceSize") != nullptr;
  const bool can_batch = has_foreach && CanBatch(dst, sources, non_blocking->value());
  auto value_infer_primitive = std::make_shared<Primitive>("ForeachInplaceCopy");
  value_infer_primitive->AddAttr(ops::kForeachCopyHostFallbackAttr, MakeValue(!can_batch));
  (void)ops::ForeachInplaceCopyFuncImpl().InferType(value_infer_primitive, ValuePtrList{self, src, non_blocking});
  const auto device_type = dst.front()->device_type();
  const auto id = dst.front()->device_address()->device_id();
  const auto type = dst.front()->data_type();
  bool same_device = true;
  bool mismatch = false;
  for (size_t i = 0; i < dst.size(); ++i) {
    same_device = same_device && dst[i]->device_type() == device_type && sources[i]->device_type() == device_type &&
                  dst[i]->device_address()->device_id() == id && sources[i]->device_address()->device_id() == id;
    mismatch = mismatch || dst[i]->data_type() != type || sources[i]->data_type() != type;
  }
  if (same_device && device_type == device::DeviceType::kAscend && mismatch) {
    std::map<TypeId, std::pair<Tensors, Tensors>> groups;
    for (size_t i = 0; i < dst.size(); ++i) {
      auto &group = groups[sources[i]->data_type()];
      group.first.push_back(dst[i]);
      group.second.push_back(sources[i]);
    }
    for (const auto &item : groups) {
      CopyGroup(item.second.first, item.second.second, non_blocking->value(), has_foreach, false);
    }
  } else {
    CopyGroup(dst, sources, non_blocking->value(), has_foreach, can_batch);
  }
  return dst;
}
}  // namespace mindspore::kernel::pyboost
