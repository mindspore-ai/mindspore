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

#include "mindspore/ops/kernel/cpu/pyboost/customize/dist_comm_all_gather.h"
#include <memory>
#include <utility>
#include <string>
#include "mindspore/ops/kernel/cpu/pyboost/pyboost_cpu_kernel_extra_func.h"
#include "include/pynative/utils/pyboost/customize/op_common.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/runtime/hardware_abstract/device_context/device_context_manager.h"

#if defined(__linux__) && defined(WITH_BACKEND)
#include "include/runtime/hardware_abstract/collective/collective_manager.h"
#include "utils/misc.h"
#endif

namespace mindspore {
namespace kernel {
namespace pyboost {
void DistCommAllGatherCPUCustomize(const std::shared_ptr<OpRunner> &op, const ValueTuplePtr &gather_list,
                                   const TensorPtr &input, const Int64ImmPtr &rank_size, const StringImmPtr &group,
                                   const BoolImmPtr &async_op) {
#if defined(__linux__) && defined(WITH_BACKEND)
  MS_EXCEPTION_IF_NULL(input);
  const auto rank_count = GetValue<int64_t>(rank_size);
  std::vector<TensorPtr> gather_tensors = ConvertValueTupleToVector<TensorPtr>(gather_list);
  // MCCL uses one fixed-size block per rank. Validate the list before inferring the receive buffer shape.
  if (rank_count <= 0 || gather_tensors.size() != static_cast<size_t>(rank_count)) {
    MS_EXCEPTION(ValueError) << "For 'DistCommAllGather' on CPU, tensor_list length must equal rank_size and both must "
                             << "be positive, but got length " << gather_tensors.size() << " and rank_size "
                             << rank_count << ".";
  }
  for (size_t i = 0; i < gather_tensors.size(); ++i) {
    MS_EXCEPTION_IF_NULL(gather_tensors[i]);
    if (gather_tensors[i]->shape() != input->shape()) {
      MS_EXCEPTION(ValueError) << "For 'DistCommAllGather' on CPU, tensor_list[" << i
                               << "] must have the same shape as input " << input->shape() << ", but got "
                               << gather_tensors[i]->shape() << ".";
    }
    // A contiguous copy of an output view would discard the write to the caller's storage.
    if (!gather_tensors[i]->is_contiguous()) {
      MS_EXCEPTION(ValueError) << "For 'DistCommAllGather' on CPU, tensor_list[" << i << "] must be contiguous.";
    }
  }
  const auto input_tensor = input->is_contiguous() ? input : MakeCpuFallbackContiguous(input);
  OpRunner::InferOpOutput(op, gather_list, input_tensor, rank_size, group, async_op);
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), gather_tensors, input_tensor);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), op->stream_id(), op->outputs());

  auto launch_func = [op, gather_tensors, input_tensor, group]() {
    PyBoostUtils::MallocOpInputs(op->device_context(), input_tensor);
    PyBoostUtils::MallocOpOutputs(op->device_context(), gather_tensors);
    PyBoostUtils::MallocOpOutputs(op->device_context(), op->outputs());

    const auto &input_address_info =
      PyBoostUtils::GetAddressInfo(op->device_context(), op->stream_id(), op->input_abs(), input_tensor);
    const auto &output_address_info =
      PyBoostUtils::GetAddressInfo(op->device_context(), op->stream_id(), {op->output_abs()}, op->outputs());

    auto in_addr = input_address_info.first;
    const auto data_size = input_tensor->Size();
    auto out_addr = output_address_info.first;
    const auto &group_str = GetValue<std::string>(group);
    auto type_len = GetDataTypeSize(in_addr[0]->dtype_id());
    auto comm_lib = distributed::collective::CollectiveManager::instance()->host_comm_lib();
    const auto input_offset = input_tensor->storage_offset() * type_len;
    auto send_buff = static_cast<char *>(in_addr[0]->device_ptr()) + input_offset;
    bool ret = comm_lib->AllGather(send_buff, out_addr[0]->device_ptr(), data_size / type_len, in_addr[0]->dtype_id(),
                                   group_str);
    if (!ret) {
      MS_LOG(EXCEPTION) << "AllGather failed.";
    }
    const auto &gather_address_info =
      PyBoostUtils::GetAddressInfo(op->device_context(), op->stream_id(), op->input_abs(), gather_tensors);
    for (size_t r = 0; r < gather_tensors.size(); r++) {
      // Object collectives pass disjoint views of one buffer for sizes and serialized bytes.
      const auto dst_offset = gather_tensors[r]->storage_offset() * type_len;
      auto gather_addr = static_cast<char *>(gather_address_info.first[r]->device_ptr()) + dst_offset;
      auto output_addr = out_addr[0]->device_ptr();
      auto offset = static_cast<size_t>(r * data_size);
      auto mem_ret = Memcpy(gather_addr, data_size, static_cast<char *>(output_addr) + offset, data_size);
      if (mem_ret != EOK) {
        MS_LOG(EXCEPTION) << "Memcpy failed. ret is " << mem_ret;
      }
    }
  };

  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>(launch_func));
#else
  MS_LOG(EXCEPTION) << "The CPU op allgather is only supported on linux platform.";
#endif
}

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
