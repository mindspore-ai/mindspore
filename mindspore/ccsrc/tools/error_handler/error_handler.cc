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

#include "tools/error_handler/error_handler.h"
#include <chrono>
#include <string>
#include <utility>
#include <vector>
#include "utils/ms_exception.h"
#include "utils/distributed_meta.h"

namespace mindspore {
namespace tools {
namespace {
constexpr int32_t kFakeUceLevelHbmMultiBitEcc = 1;
constexpr int32_t kFakeUceLevelDeviceMemError = 2;
constexpr int kFakeUceHbmMultiBitEccErrorCode = 507054;
constexpr int kFakeUceDeviceMemErrorCode = 507053;
SNAPSHOT_MANAGER_REG(kCPUDevice, SnapshotMgr);
SNAPSHOT_MANAGER_REG(kGPUDevice, SnapshotMgr);
}  // namespace

ErrorHandler &ErrorHandler::GetInstance() {
  static ErrorHandler instance;
  return instance;
}

void ErrorHandler::SaveConstants(const std::vector<KernelGraphPtr> &graphs) {
  if (!UCEException::IsEnableUCE()) {
    MS_LOG(INFO) << "Not enable UCE, skip saving constants.";
    return;
  }
  MS_LOG(INFO) << "Save constants of graphs for UCE recovery";
  for (auto &graph : graphs) {
    MS_EXCEPTION_IF_NULL(graph);
    for (const auto &value_node : graph->graph_value_nodes()) {
      auto node_value = value_node->value();
      MS_EXCEPTION_IF_NULL(node_value);
      if (node_value->isa<tensor::Tensor>()) {
        auto tensor = node_value->cast<tensor::TensorPtr>();
        const_values_[value_node] = std::make_shared<tensor::Tensor>(*tensor);
      } else {
        const_values_[value_node] = value_node->value();
      }
    }
  }
}

const ValuePtr &ErrorHandler::GetConstant(const AnfNodePtr &node) {
  auto iter = const_values_.find(node);
  if (iter == const_values_.end()) {
    MS_LOG(EXCEPTION) << "Can not find tensor for node " << node->fullname_with_scope();
  }
  return iter->second;
}

void ErrorHandler::Clear() { const_values_.clear(); }

void ErrorHandler::TriggerFakeUce(int level) {
  if (level == kFakeUceLevelHbmMultiBitEcc) {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    uint64_t uce_time_us = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(now).count());
    uint32_t device_id = DistributedMeta::GetInstance()->local_rank_id();
    std::string msg = "HBM MULTI BIT ECC, Uncorrectable ECC, device_id=" + std::to_string(device_id) +
                      ", event_id=0x80e01801, time us=" + std::to_string(uce_time_us) + ".";
    auto get_msg = [&msg]() -> const char * { return msg.c_str(); };
    UCEException::GetInstance().ProcessApiUceError(FuncInfo{__FILE__, __LINE__, __func__, "aclrtFakeUce"},
                                                   kFakeUceHbmMultiBitEccErrorCode, get_msg,
                                                   UCEError::kHbmMultBitEccError, true);
  } else {
    UCEException::GetInstance().ProcessApiUceError(FuncInfo{__FILE__, __LINE__, __func__, "aclrtFakeUce"},
                                                   kFakeUceDeviceMemErrorCode, nullptr, UCEError::kDeviceMemError,
                                                   true);
  }
}

void ErrorHandler::ArmFakeUce(int32_t level, int32_t delay_launches, int32_t target_rank) {
  if (level != kFakeUceLevelHbmMultiBitEcc && level != kFakeUceLevelDeviceMemError) {
    MS_LOG(WARNING) << "Invalid fake uce level " << level << ", supported levels are " << kFakeUceLevelHbmMultiBitEcc
                    << " (HBM multi-bit ECC) and " << kFakeUceLevelDeviceMemError << " (device memory error), skip.";
    return;
  }
  if (target_rank >= 0) {
    const auto &distributed_meta = DistributedMeta::GetInstance();
    uint32_t cur_rank = distributed_meta->initialized() ? distributed_meta->global_rank_id() : 0;
    if (static_cast<uint32_t>(target_rank) != cur_rank) {
      MS_LOG(WARNING) << "Fake uce target rank " << target_rank << " does not match current rank " << cur_rank
                      << ", skip.";
      return;
    }
  }
  std::lock_guard<std::mutex> lock(fake_lock_mutex_);
  if (fake_uce_fired_) {
    MS_LOG(WARNING) << "Fake uce already triggered, call _reset_error_state to reset it before arming again, skip.";
    return;
  }
  fake_uce_level_ = level;
  fake_uce_pending_ = delay_launches > 0 ? delay_launches : 0;
  fake_uce_armed_ = true;
  MS_LOG(WARNING) << "Fake uce armed, level: " << level << ", delay launches: " << delay_launches
                  << ", target rank: " << target_rank << ".";
}

bool ErrorHandler::TriggerFakeUceIfArmed(const std::string &op_name) {
  if (!fake_uce_armed_.load()) {
    return false;
  }
  int level = 0;
  {
    std::lock_guard<std::mutex> lock(fake_lock_mutex_);
    if (!fake_uce_armed_) {
      return false;
    }
    if (fake_uce_pending_ > 0) {
      --fake_uce_pending_;
      return false;
    }
    fake_uce_pending_ = -1;
    fake_uce_fired_ = true;
    fake_uce_armed_ = false;
    level = fake_uce_level_;
  }
  MS_LOG(WARNING) << "Fake uce error triggered before launch op: " << op_name << ", level: " << level;
  TriggerFakeUce(level);
  return true;
}

void ErrorHandler::ResetFakeUce() {
  std::lock_guard<std::mutex> lock(fake_lock_mutex_);
  fake_uce_armed_ = false;
  fake_uce_pending_ = -1;
  fake_uce_fired_ = false;
  fake_uce_level_ = 0;
  MS_LOG(INFO) << "Fake uce state reset.";
}

SnapshotMgrPtr SnapshotMgr::GetInstance(const std::string &device) {
  auto iter = GetInstanceMap().find(device);
  if (iter == GetInstanceMap().end()) {
    MS_LOG(EXCEPTION) << "Can not find SnapshotMgr for device " << device;
  }
  auto snapshot_mgr = iter->second;
  MS_EXCEPTION_IF_NULL(snapshot_mgr);
  return snapshot_mgr;
}

std::map<std::string, SnapshotMgrPtr> &SnapshotMgr::GetInstanceMap() {
  static std::map<std::string, SnapshotMgrPtr> instance_map = {};
  return instance_map;
}

bool SnapshotMgr::Register(const std::string &device, const SnapshotMgrPtr &instance) {
  auto ret = GetInstanceMap().insert(std::pair<std::string, SnapshotMgrPtr>(device, instance));
  if (ret.second) {
    MS_LOG(INFO) << "SnapshotMgr for device " << device << " is registered successfully.";
  } else {
    MS_LOG(WARNING) << "SnapshotMgr for device " << device << " has already been registered.";
  }
  return true;
}

void SnapshotMgr::Clear() { GetInstanceMap().clear(); }
}  // namespace tools
}  // namespace mindspore
