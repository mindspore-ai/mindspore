/**
 * Copyright 2025-2026 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PYNATIVE_UTILS_PYBOOST_FUNCTIONS_DISPATCH_H_
#define MINDSPORE_MINDSPORE_CCSRC_PYNATIVE_UTILS_PYBOOST_FUNCTIONS_DISPATCH_H_

#include <optional>
#include <string>
#include "runtime/utils/visible.h"
#include "ir/tensor.h"
#include "ir/anf.h"
#include "ir/scalar.h"
#include "mindapi/base/types.h"
#include "include/pynative/utils/pyboost/functions/auto_grad_guard.h"
#include "include/runtime/utils/dispatch/dispatch_env.h"

namespace mindspore {
constexpr int kDeviceTypeCount = static_cast<int>(device::DeviceType::kDeviceEnd);
static_assert(kDeviceTypeCount <= 16, "DeviceType count must be <= 16.");

template <typename T>
struct is_tensor_ptr : std::false_type {};

template <>
struct is_tensor_ptr<mindspore::tensor::TensorPtr> : std::true_type {};

template <typename T>
struct is_value_ptr : std::false_type {};

template <>
struct is_value_ptr<mindspore::ValuePtr> : std::true_type {};

template <typename T>
struct is_value_tuple : std::false_type {};

template <>
struct is_value_tuple<ValueTuplePtr> : std::true_type {};

template <typename T>
struct is_vector_value : std::false_type {};

template <>
struct is_vector_value<std::vector<mindspore::ValuePtr>> : std::true_type {};

PYBOOST_API std::string GetPythonStackTrace();

template <typename T>
device::DeviceType get_device_from_container(const T &container) {
  auto result = device::DeviceType::kUnknown;
  for (const auto &elem : container) {
    auto dev = get_device_single(elem);
    if (dev > result) {
      result = dev;
      MS_LOG(DEBUG) << "[Dispatch]Set device to " << device::GetDeviceNameByType(result);
    }
  }
  return result;
}

template <typename T>
device::DeviceType get_device_single(const T &input) {
  if constexpr (is_tensor_ptr<T>::value) {
    MS_EXCEPTION_IF_NULL(input);
    const auto device_type = input->device_type();
    MS_LOG(DEBUG) << "[Dispatch]Get tensor device " << device::GetDeviceNameByType(device_type);
    return device_type;
  }

  if constexpr (is_value_ptr<T>::value) {
    MS_EXCEPTION_IF_NULL(input);
    MS_LOG(DEBUG) << "[Dispatch]Get device from Value.";
    if (input->template isa<mindspore::tensor::Tensor>()) {
      MS_LOG(DEBUG) << "[Dispatch]Cast to Tensor.";
      return get_device_single(input->template cast<mindspore::tensor::TensorPtr>());
    }
    if (input->template isa<ValueTuple>()) {
      MS_LOG(DEBUG) << "[Dispatch]Cast to ValueTuple.";
      return get_device_single(input->template cast<mindspore::ValueTuplePtr>());
    }
    return device::DeviceType::kUnknown;
  }

  if constexpr (is_value_tuple<T>::value) {
    MS_EXCEPTION_IF_NULL(input);
    MS_LOG(DEBUG) << "[Dispatch]Get device from ValueTuple.";
    return get_device_from_container(input->value());
  }

  if constexpr (is_vector_value<T>::value) {
    MS_LOG(DEBUG) << "[Dispatch]Get device from vector<ValuePtr>.";
    return get_device_from_container(input);
  }

  MS_LOG(DEBUG) << "[Dispatch]Unknown input type.";
  return device::DeviceType::kUnknown;
}

template <typename T>
bool IsMetaInput(const T &input) {
  if constexpr (is_tensor_ptr<T>::value) {
    return input != nullptr && input->device_type() == device::DeviceType::kMeta;
  } else if constexpr (is_value_ptr<T>::value) {
    if (input == nullptr) {
      return false;
    }
    if (input->template isa<tensor::Tensor>()) {
      return IsMetaInput(input->template cast<tensor::TensorPtr>());
    }
    if (input->template isa<ValueTuple>()) {
      return IsMetaInput(input->template cast<ValueTuplePtr>());
    }
  } else if constexpr (is_value_tuple<T>::value) {
    return input != nullptr && IsMetaInput(input->value());
  } else if constexpr (is_vector_value<T>::value) {
    for (const auto &value : input) {
      if (IsMetaInput(value)) {
        return true;
      }
    }
  }
  return false;
}

template <typename... Args>
bool HasMetaInput(const Args &...args) {
  return (IsMetaInput(args) || ...);
}

inline device::DeviceType GetDeviceTargetFromDeviceArg(device::DeviceType device_target,
                                                       device::DeviceType current_device,
                                                       const std::optional<Int64ImmPtr> &device,
                                                       const std::string &op_name) {
  if (!device.has_value()) {
    return device_target;
  }
  device::DeviceType requested_device;
  switch (GetValue<int64_t>(device.value())) {
    case DEVICE_ASCEND:
    case DEVICE_NPU_LOWER:
      requested_device = device::DeviceType::kAscend;
      break;
    case DEVICE_CPU:
    case DEVICE_CPU_LOWER:
      requested_device = device::DeviceType::kCPU;
      break;
    case DEVICE_META_LOWER:
      return device::DeviceType::kMeta;
    default:
      MS_LOG(EXCEPTION) << "Only support ['CPU', 'Ascend', 'cpu', 'npu', 'meta'] for device";
  }

  if (requested_device != current_device) {
    MS_EXCEPTION(RuntimeError) << "For '" << op_name << "', creating a tensor on '"
                               << device::GetDeviceNameByType(requested_device)
                               << "' is not supported when the current "
                               << "device is '" << device::GetDeviceNameByType(current_device) << "'.";
  }
  return requested_device;
}

inline void CheckDeviceCount(uint32_t device_mask) {
  // Meta device can coexist with real device inputs (meta only uses shape/type for inference),
  // so exclude meta bit when checking for multi-device conflicts among real devices.
  constexpr uint32_t kMetaBit = uint32_t(1u) << static_cast<int>(device::DeviceType::kMeta);
  uint32_t real_mask = device_mask & ~kMetaBit;
  if (real_mask == 0) {
    return;
  }

  int device_count = 0;
  for (int i = 0; i < kDeviceTypeCount; ++i) {
    if (real_mask & (uint32_t(1u) << i)) {
      ++device_count;
    }
  }

  if (device_count > 1) {
    std::ostringstream oss;
    oss << "[Dispatch]Found multiple device types in inputs: ";
    bool first = true;
    for (int i = 0; i < kDeviceTypeCount; ++i) {
      if (!(device_mask & (uint32_t(1u) << i))) {
        continue;
      }
      if (!first) {
        oss << ", ";
      }
      first = false;
      auto d = static_cast<device::DeviceType>(i);
      oss << device::GetDeviceNameByType(d);
    }
    oss << ".";
    if (EnableDispatchWithStack()) {
      oss << " Stack:\n" << GetPythonStackTrace();
    }
    if (EnableDispatchWithCheck()) {
      MS_LOG(EXCEPTION) << oss.str();
    } else {
      MS_LOG(INFO) << oss.str();
    }
  }
}

inline int GetHighPriorityDevice(uint32_t device_mask) {
  int highest_idx = -1;
  for (int i = kDeviceTypeCount - 1; i >= 0; --i) {
    if (device_mask & (uint32_t(1u) << i)) {
      highest_idx = i;
      break;
    }
  }
  return highest_idx;
}

inline void LogDefaultDeviceFallback(device::DeviceType target) {
  // Share the diagnostic across argument packs, but never cache the dispatch decision.
  static thread_local std::optional<device::DeviceType> last_target;
  if (last_target != target) {
    MS_LOG(WARNING) << "[Dispatch]No input device found. Use default device " << device::GetDeviceNameByType(target);
    last_target = target;
  }
}

template <bool check_devices = true, typename... Args>
device::DeviceType get_device(const Args &...args) {
  uint32_t device_mask = 0;

  auto collect = [&](device::DeviceType d) {
    if (d == device::DeviceType::kUnknown || d == device::DeviceType::kNone) {
      return;
    }
    int idx = static_cast<int>(d);
    device_mask |= (uint32_t(1u) << idx);
  };

  (collect(get_device_single(args)), ...);

  if (device_mask == 0) {
    auto result = kernel::pyboost::OpRunStatus::Get().device_target();
    LogDefaultDeviceFallback(result);
    return result;
  }

  if constexpr (check_devices) {
    CheckDeviceCount(device_mask);
  }

  int highest_idx = GetHighPriorityDevice(device_mask);
  if (highest_idx < 0) {
    auto result = kernel::pyboost::OpRunStatus::Get().device_target();
    MS_LOG(WARNING) << "[Dispatch]Device mask is invalid. Use default device " << device::GetDeviceNameByType(result);
    return result;
  }

  auto result = static_cast<device::DeviceType>(highest_idx);
  MS_LOG(DEBUG) << "[Dispatch]Dispatch device " << device::GetDeviceNameByType(result);
  return result;
}

}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PYNATIVE_UTILS_PYBOOST_FUNCTIONS_DISPATCH_H_
