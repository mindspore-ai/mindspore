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

#include <limits>
#include <memory>

#include "backend/ms_backend/graph_fusion/common/graph_kernel_common_test_suite.h"
#include "backend/ms_backend/graph_fusion/core/graph_kernel_pass_manager.h"
#include "backend/ms_backend/graph_fusion/core/update_state_formatter.h"
#include "include/backend/common/pass_manager/optimizer.h"
#ifdef ENABLE_INTERNAL_KERNELS
#include "pre_activate/common/pattern_to_pattern_pass_utils.h"
#include "plugin/ascend/graph_optimizer/pass/ir_fusion_infer/add_layer_norm_fusion.h"
#endif

namespace mindspore::graphkernel::test {
struct PassSwitchParams {
  bool switch_off;
};

class TestPassSwitch : public GraphKernelCommonTestSuite, public testing::WithParamInterface<PassSwitchParams> {
 public:
  void SetUp() override { SetDeviceTarget(kAscendDevice); }

  void RunFusionPass(const FuncGraphPtr &graph, const opt::PassPtr &pass) {
    SetGraphKernelFlags(GetParam().switch_off ? "--disable_pass=" + pass->name() : "");
    // The fusion stage accepts a pass name without a stage prefix.
    auto pm = std::make_shared<GraphKernelPassManager>(std::numeric_limits<size_t>::max(), "test_fusion");
    pm->Add(pass, OptLevel_0);
    opt::GraphOptimizer optimizer;
    optimizer.AddPassManager(pm);
    (void)optimizer.Optimize(graph);
  }
};

/// Feature: Test graph kernel fusion pass switch.
/// Description: Control a pass by name even when internal kernels are unavailable.
/// Expectation: Only the enabled pass flattens the tuple input of UpdateState.
TEST_P(TestPassSwitch, pass_switch) {
  ConstructGraph c;
  auto x = c.NewTensorInput("x", kFloat32, {2});
  auto y = c.NewTensorInput("y", kFloat32, {2});
  auto tuple = c.NewCNode("MakeTuple", {x, y});
  auto u = c.NewValueNode(kUMonad);
  u->set_abstract(kUMonad->ToAbstract());
  auto update = c.NewCNode("UpdateState", {u, tuple});
  c.SetOutput(update);

  const auto expected =
    GetParam().switch_off ? AnfNodePtrList{update->input(0), u, tuple} : AnfNodePtrList{update->input(0), u, x, y};
  RunFusionPass(c.GetGraph(), std::make_shared<SpreadUpdateState>());
  auto output = c.GetGraph()->output()->cast<CNodePtr>();
  ASSERT_NE(output, nullptr);
  EXPECT_EQ(output->inputs(), expected);
}

#ifdef ENABLE_INTERNAL_KERNELS
/// Feature: Test the switch with the Ascend AddLayerNorm fusion.
/// Description: Enable or disable AddLayernormFusion by name.
/// Expectation: Add and LayerNorm are fused only when the pass is enabled.
TEST_P(TestPassSwitch, add_layer_norm_fusion) {
  auto context = MsContext::GetInstance();
  ASSERT_NE(context, nullptr);
  context->SetMsInternalEnableCustomKernelList();
  ConstructGraph c;
  auto input_0 = c.NewTensorInput("input_0", kFloat16, {1, 1024, 11264});
  auto input_1 = c.NewTensorInput("input_1", kFloat16, {1, 1024, 11264});
  auto gamma = c.NewTensorInput("gamma", kFloat16, {11264});
  auto beta = c.NewTensorInput("beta", kFloat16, {11264});
  auto add = c.NewCNode("Add", {input_0, input_1}, {});
  auto begin_norm_axis = c.NewValueNode(MakeValue<int64_t>(-1));
  auto begin_params_axis = c.NewValueNode(MakeValue<int64_t>(-1));
  auto eps = c.NewValueNode(MakeValue<float>(1e-5));
  auto layernorm = c.NewCNode("LayerNorm", {add, gamma, beta, begin_norm_axis, begin_params_axis, eps}, {});
  c.SetOutput(layernorm);

  RunFusionPass(c.GetGraph(), std::make_shared<opt::AddLayernormFusion>());

  opt::CheckPattern checker;
  checker.src_pattern_.AddVar("input_0")
    .AddVar("input_1")
    .AddVar("gamma")
    .AddVar("beta")
    .AddVar("eps")
    .AddVar("additional_output")
    .AddCNode("add_layer_norm", {std::make_shared<Primitive>("AddLayerNormV2"), "input_0", "input_1", "gamma", "beta",
                                 "eps", "additional_output"});

  EXPECT_EQ(checker.build_pattern_map(c.GetGraph()->output()), !GetParam().switch_off);
}

#endif

INSTANTIATE_TEST_CASE_P(TestPassSwitchCases, TestPassSwitch,
                        testing::Values(PassSwitchParams{true}, PassSwitchParams{false}));
}  // namespace mindspore::graphkernel::test
