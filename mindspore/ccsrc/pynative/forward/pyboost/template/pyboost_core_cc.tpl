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
 * limitations under the License.
 */
#include "include/pynative/forward/pyboost/auto_generate/pyboost_core.h"
#include "pybind_api/pynative/pynative_api.h"
#include "include/pynative/utils/pynative_execute.h"
#include "pynative/backward/grad_utils.h"
#include "pynative/backward/hook/hook_py.h"
#include "include/pynative/utils/pynative_utils.h"
#include "include/pynative/forward/pyboost/converter.h"
#include "include/utils/tensor_py.h"
#include "include/utils/tensor_utils.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "pynative/utils/predict_out_type_map.h"
#include "include/pynative/forward/pyboost/forward_task.h"
#include "include/runtime/pipeline/pipeline.h"
#include "include/frontend/jit/trace/trace_recorder_interface.h"
#include "primitive/auto_generate/gen_ops_def.h"
#include "pynative/forward/pyboost/comm_handle_py.h"
#include "mindspore/ccsrc/pynative/forward/pyboost/auto_generate/tensor_func_utils.h"
#include "include/pynative/utils/pyboost/functions/auto_grad_guard.h"
#include "include/pynative/utils/pyboost/functions/composite/to_device.h"
#include "include/runtime/utils/dispatch/dispatch_env.h"
#include "mindspore/ccsrc/include/pynative/utils/pyboost/functions/auto_generate/functions.h"
#include "mindspore/ops/include/view/view_infer_function.h"
#include "include/utils/pynative/dispatch/dispatch_stack.h"
${include_op_header}

namespace mindspore::pynative {
namespace {
bool IsAscendTensor(const tensor::TensorPtr &value) {
  return value && value->device_address() && value->device_address()->GetDeviceType() == device::DeviceType::kAscend;
}

bool IsAscendTensor(const std::optional<tensor::TensorPtr> &value) {
  return value && IsAscendTensor(*value);
}

void CopyCpuScalar(tensor::TensorPtr &value) {
  if (!value || !value->shape().empty() || !value->device_address() ||
      value->device_address()->GetDeviceType() != device::DeviceType::kCPU) {
    return;
  }
  static const auto cpu = std::make_shared<Int64Imm>(static_cast<int64_t>(Device::DEVICE_CPU));
  static const auto ascend = std::make_shared<Int64Imm>(static_cast<int64_t>(Device::DEVICE_ASCEND));
  static const auto enabled = std::make_shared<BoolImm>(true);
  // A non-blocking CPU copy allocates pinned memory. Keep both copies on the gradient tape.
  auto pinned = kernel::pyboost::to_device(value, cpu, std::nullopt, enabled, enabled);
  // InplaceCopy backward forwards dout on its current device. Restore only this temporary copy.
  if (pinned->requires_grad()) {
    (void)autograd::RegisterHook::RegisterCppTensorBackwardHook(pinned, [](const tensor::TensorPtr &grad) {
      static const auto disabled = std::make_shared<BoolImm>(false);
      return kernel::pyboost::to_device(grad, cpu, std::nullopt, disabled, disabled);
    });
  }
  value = kernel::pyboost::to_device(pinned, ascend, std::nullopt, enabled, enabled);
}

void CopyCpuScalar(std::optional<tensor::TensorPtr> &value) {
  if (value) {
    CopyCpuScalar(*value);
  }
}

template <typename... Args>
void PlaceCpuScalars(Args &...args) {
  if (EnableDispatch() && (IsAscendTensor(args) || ...)) {
    (CopyCpuScalar(args), ...);
  }
}
}  // namespace

AsyncStatus GetAsyncStatus() {
  const auto &op_status = kernel::pyboost::OpRunStatus::Get().op_status();
  AsyncStatus status = {
    op_status.disable_mix_precision
  };
  return status;
}

${function_body}
}// namespace mindspore::pynative
