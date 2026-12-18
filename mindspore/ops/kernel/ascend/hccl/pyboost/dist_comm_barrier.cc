/**
 * Copyright 2024-2026 Huawei Technologies Co., Ltd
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

#include "kernel/ascend/hccl/pyboost/dist_comm_barrier.h"

#include <memory>
#include <string>
#include "ir/tensor_new.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "kernel/ascend/hccl/hcom_util.h"
#include "plugin/ascend/res_manager/hccl_adapter/hccl_adapter.h"
#include "kernel/ascend/hccl/pyboost/comm_common.h"
#include "plugin/ascend/res_manager/symbol_interface/acl_rt_symbol.h"
#include "plugin/ascend/res_manager/symbol_interface/symbol_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void DistCommBarrierAscendCustomize(const std::shared_ptr<OpRunner> &op, const StringImmPtr &group,
                                    const BoolImmPtr &async_op) {
  auto op_type_enum = HCCL_REDUCE_SUM;
  // The barrier owns its scratch buffer; it must not enter input preparation with a CPU scalar address.
  TensorPtr input_tensor = tensor::from_spec(kNumberTypeFloat32, {}, device::DeviceType::kNone);
  PyBoostUtils::PrepareOpOutputs(op->device_context(), kDefaultStreamIndex, {input_tensor});
  op->set_outputs({input_tensor});

  const bool is_async_op = GetValue<bool>(async_op);

  auto run_func = [op, input_tensor, op_type_enum, group]() {
    PyBoostUtils::MallocOpOutputsWithStream(op->device_context(), kDefaultStreamIndex, {input_tensor});
    auto [hccl_count, hccl_data_type] = HcomUtil::GetHcclCountAndTypeFromTensor(op->primitive(), input_tensor);

    const auto &op_name = op->primitive()->name();
    auto input_data_ptr = GetDevicePtrFromTensor(op_name, input_tensor);
    const auto input_size = input_tensor->Size();
    auto launch_func = [input_data_ptr, input_size, hccl_count, hccl_data_type, op_type_enum](const HcclComm &hccl_comm,
                                                                                              void *comm_stream_ptr) {
      // Initialize on the same stream as the collective so no host copy or extra synchronization is needed.
      auto memset_result =
        CALL_ASCEND_API(aclrtMemsetAsync, input_data_ptr, input_size, 0, input_size, comm_stream_ptr);
      if (memset_result != ACL_SUCCESS) {
        MS_LOG(EXCEPTION) << "aclrtMemsetAsync failed for barrier buffer, ret:" << memset_result;
      }
      auto hccl_result = hccl::HcclAdapter::GetInstance().HcclAllReduce(
        input_data_ptr, input_data_ptr, hccl_count, hccl_data_type, op_type_enum, comm_stream_ptr, hccl_comm);
      if (hccl_result != HCCL_SUCCESS) {
        MS_LOG(EXCEPTION) << "HcclAllReduce failed, ret:" << hccl_result;
      }
    };
    auto post_func = [input_tensor, op](const DeviceEventPtr &event, size_t comm_stream_id) {
      runtime::DeviceAddressUtils::ProcessCrossStreamAddressWithEvent(op->primitive()->name(), op->device_context(),
                                                                      comm_stream_id, event, input_tensor);
      auto comm_handle = op->comm_handle();
      comm_handle->UpdateMemoryStreamId(input_tensor);
    };
    CommonCommAscendFunc(op, input_tensor, group, launch_func, post_func);
  };
  CommonCommRunTask(run_func);

  if (!is_async_op) {
    // Sync mode stream-level wait; the host-blocking synchronize() is added by the Python wrapper
    // for barrier semantics (full pipeline drain across processes).
    op->comm_handle()->Wait();
  }
}

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
