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

#include <thread>

#include "gtest/gtest.h"
#include "include/pynative/utils/runtime/op_executor.h"
#include "include/runtime/pipeline/pipeline.h"
#include "include/runtime/utils/runtime_conf/runtime_conf.h"
#include "utils/ms_context.h"
#include "utils/ms_utils.h"

namespace mindspore::runtime {
/// Feature: Runtime launch blocking.
/// Description: Change launch blocking after a worker has run a launch task.
/// Expectation: Dispatch switches to the caller and back to the same worker.
TEST(LaunchBlockingTest, SwitchAfterWarmup) {
  auto conf = RuntimeConf::GetInstance();
  auto context = MsContext::GetInstance();
  if (context->get_param<bool>(MS_CTX_ENABLE_PYNATIVE_SYNCHRONIZE) || common::GetEnv(kSimulationLevelKey) == "3") {
    GTEST_SKIP() << "Synchronous execution is forced by the runtime context.";
  }
  auto &pipeline = Pipeline::Get();
  pipeline.WaitAll();
  const auto launch = conf->launch_blocking_requested();
  const auto host = conf->host_blocking();
  const auto mode = context->get_param<int>(MS_CTX_EXECUTION_MODE);
  const auto disabled = pipeline.launch_stage()->IsMultiThreadDisabled();
  conf->set_launch_blocking(false);
  conf->set_host_blocking(false);
  context->set_param<int>(MS_CTX_EXECUTION_MODE, kPynativeMode);
  pipeline.launch_stage()->SetMultiThreadDisabled(false);

  auto run = [&pipeline]() {
    std::thread::id executed_on;
    OpExecutor::DispatchLaunchTask([&executed_on]() { executed_on = std::this_thread::get_id(); });
    pipeline.WaitAll();
    return executed_on;
  };
  const auto caller = std::this_thread::get_id();
  const auto worker = run();
  EXPECT_NE(worker, caller);
  conf->set_launch_blocking();
  EXPECT_EQ(run(), caller);
  conf->set_launch_blocking(false);
  EXPECT_EQ(run(), worker);

  pipeline.launch_stage()->SetMultiThreadDisabled(disabled);
  context->set_param<int>(MS_CTX_EXECUTION_MODE, mode);
  conf->set_host_blocking(host);
  conf->set_launch_blocking(launch);
}
}  // namespace mindspore::runtime
