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

#include "kernel/ascend/hccl/pyboost/dist_comm_all_gather_into_tensor.h"

#include <memory>
#include <string>
#include <vector>
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "kernel/ascend/hccl/hcom_util.h"
#include "plugin/ascend/res_manager/hccl_adapter/hccl_adapter.h"
#include "kernel/ascend/hccl/pyboost/comm_common.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
// CANN/HCCL A5 switches HcclAllGather to a concurrent channel algorithm for large
// messages, which can fail channel setup. Route large equal-split gathers through
// HcclAllGatherV, which uses the same rank-major output layout without that switch.
constexpr size_t kLargeAllGatherThresholdBytes = 4 * 1024 * 1024;
}  // namespace

void DistCommAllGatherIntoTensorAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &other_tensor,
                                                const TensorPtr &input_tensor, const Int64ImmPtr &rank_size,
                                                const StringImmPtr &group, const BoolImmPtr &async_op) {
  OpRunner::InferOpOutput(op, other_tensor, input_tensor, rank_size, group, async_op);

  PyBoostUtils::PrepareOpInputs(op->device_context(), kDefaultStreamIndex, other_tensor, input_tensor);
  op->set_outputs({other_tensor});

  const bool is_async_op = GetValue<bool>(async_op);
  const auto rank_size_val = GetValue<int64_t>(rank_size);

  auto run_func = [op, other_tensor, input_tensor, group, rank_size_val]() {
    PyBoostUtils::MallocOpInputsWithStream(op->device_context(), kDefaultStreamIndex, input_tensor);
    PyBoostUtils::MallocOpOutputsWithStream(op->device_context(), kDefaultStreamIndex, {other_tensor});
    auto [hccl_count, hccl_data_type] = HcomUtil::GetHcclCountAndTypeFromTensor(op->primitive(), input_tensor);
    const bool use_all_gather_v =
      rank_size_val > 1 && input_tensor->Size() >= kLargeAllGatherThresholdBytes;

    const auto &op_name = op->primitive()->name();
    auto input_data_ptr = GetDevicePtrFromTensor(op_name, input_tensor);
    auto output_data_ptr = GetDevicePtrFromTensor(op_name, op->output(0));
    const auto send_count = static_cast<uint64_t>(input_tensor->DataSize());
    auto launch_func = [input_data_ptr, output_data_ptr, hccl_count, hccl_data_type, rank_size_val, send_count,
                        use_all_gather_v](const HcclComm &hccl_comm, void *comm_stream_ptr) {
      HcclResult hccl_result = HCCL_SUCCESS;
      if (use_all_gather_v) {
        hccl::HcclAllGatherVParams params;
        params.send_count = send_count;
        params.recv_counts.assign(static_cast<size_t>(rank_size_val), send_count);
        params.rdispls.resize(static_cast<size_t>(rank_size_val));
        for (int64_t i = 0; i < rank_size_val; ++i) {
          params.rdispls[static_cast<size_t>(i)] = static_cast<uint64_t>(i) * send_count;
        }
        hccl_result = hccl::HcclAdapter::GetInstance().HcclAllGatherV(
          input_data_ptr, output_data_ptr, params, hccl_data_type, comm_stream_ptr, hccl_comm);
        if (hccl_result != HCCL_SUCCESS) {
          MS_LOG(EXCEPTION) << "HcclAllGatherV failed, ret:" << hccl_result;
        }
        return;
      }
      hccl_result = hccl::HcclAdapter::GetInstance().HcclAllGather(
        input_data_ptr, output_data_ptr, hccl_count, hccl_data_type, comm_stream_ptr, hccl_comm);
      if (hccl_result != HCCL_SUCCESS) {
        MS_LOG(EXCEPTION) << "HcclAllGather failed, ret:" << hccl_result;
      }
    };

    CommonCommAscendFunc(op, input_tensor, group, launch_func, nullptr);
  };
  CommonCommRunTask(run_func);

  if (!is_async_op) {
    op->comm_handle()->Wait();
  }
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
