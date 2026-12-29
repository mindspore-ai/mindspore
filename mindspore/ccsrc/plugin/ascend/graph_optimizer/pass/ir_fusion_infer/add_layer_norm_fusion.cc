/**
 * Copyright 2024-2025 Huawei Technologies Co., Ltd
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

#include "plugin/ascend/graph_optimizer/pass/ir_fusion_infer/add_layer_norm_fusion.h"

#include <vector>
#include <string>

#include "utils/ms_context.h"
#include "primitive/nn_optimizer_ops.h"
#include "primitive/math_ops.h"
#include "include/backend/common/kernel_graph/anf_runtime_algorithm.h"
#include "include/utils/anfalgo.h"
#include "ir/primitive.h"
#include "include/utils/utils.h"
#include "include/backend/common/pass_manager/helper.h"
#include "include/backend/common/pass_manager/optimizer.h"
#include "primitive/auto_generate/gen_ops_primitive_a.h"
#include "primitive/auto_generate/gen_ops_primitive_l.h"

namespace mindspore {
namespace opt {
const AnfNodePtr AddLayernormFusionBase::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                 const EquivPtr &equiv) const {
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  const auto &enabled = ms_context->ms_internal_enable_custom_kernel_list();
  if (enabled.count("AddLayerNorm") == 0) {
    return nullptr;
  }
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(equiv);
  auto x1 = utils::cast<AnfNodePtr>((*equiv)[x1_]);
  auto x2 = utils::cast<AnfNodePtr>((*equiv)[x2_]);
  auto gamma = utils::cast<AnfNodePtr>((*equiv)[gamma_]);
  auto beta = utils::cast<AnfNodePtr>((*equiv)[beta_]);
  auto eps = utils::cast<AnfNodePtr>((*equiv)[eps_]);
  MS_EXCEPTION_IF_NULL(x1);
  MS_EXCEPTION_IF_NULL(x2);

  auto tensor_add = common::AnfAlgo::GetInputNode(utils::cast<CNodePtr>(node), 0);
  MS_EXCEPTION_IF_NULL(tensor_add);

  auto shape1 = common::AnfAlgo::GetPrevNodeOutputInferShape(tensor_add, 0);
  auto shape2 = common::AnfAlgo::GetPrevNodeOutputInferShape(tensor_add, 1);
  if (shape1 != shape2 || AnfAlgo::GetOutputElementNum(node) != kSizeThree) {
    return nullptr;
  }

  auto x_dtype = common::AnfAlgo::GetPrevNodeOutputInferDataType(node, 0);
  auto gamma_dtype = common::AnfAlgo::GetPrevNodeOutputInferDataType(node, gamma_idx_);
  auto beta_dtype = common::AnfAlgo::GetPrevNodeOutputInferDataType(node, gamma_idx_ + 1);
  if (x_dtype != gamma_dtype || x_dtype != beta_dtype) {
    return nullptr;
  }

  std::vector<TypeId> add_result_types;
  std::vector<BaseShapePtr> add_result_shapes;
  add_result_types.push_back(common::AnfAlgo::GetOutputInferDataType(tensor_add, 0));
  add_result_shapes.push_back(AnfAlgo::GetOutputDetailShape(tensor_add, 0));

  auto prim = std::make_shared<Primitive>("AddLayerNormV2");
  // The residual is used by other consumers of the original Add.
  auto additional_output = CreateValueNodeWithKernelInfo(graph, MakeValue<bool>(true));
  std::vector<AnfNodePtr> inputs = {NewValueNode(prim), x1, x2, gamma, beta, eps, additional_output};
  auto add_layernorm = NewCNode(inputs, graph);
  MS_EXCEPTION_IF_NULL(add_layernorm);

  std::vector<TypeId> types;
  std::vector<BaseShapePtr> shapes;
  size_t output_num = AnfAlgo::GetOutputElementNum(node);
  for (size_t i = 0; i < output_num; i++) {
    types.push_back(common::AnfAlgo::GetOutputInferDataType(node, i));
    shapes.push_back(AnfAlgo::GetOutputDetailShape(node, i));
  }

  // ACLNN returns the mean and reciprocal standard deviation in FP32.
  types[kIndex1] = kNumberTypeFloat32;
  types[kIndex2] = kNumberTypeFloat32;
  types.push_back(add_result_types[0]);
  shapes.push_back(add_result_shapes[0]);

  common::AnfAlgo::SetOutputTypeAndDetailShape(types, shapes, add_layernorm.get());
  add_layernorm->set_scope(node->scope());

  auto build_info = GenerateKernelBuildInfo(add_layernorm);
  AnfAlgo::SetSelectKernelBuildInfo(build_info, add_layernorm.get());

  FuncGraphManagerPtr manager = graph->manager();

  auto prim_getitem = std::make_shared<Primitive>("TupleGetItem");
  std::vector<AnfNodePtr> add_result_inputs = {NewValueNode(prim_getitem), add_layernorm,
                                               NewValueNode(static_cast<int64_t>(3))};
  auto add_result = NewCNode(add_result_inputs, graph);

  common::AnfAlgo::SetOutputTypeAndDetailShape(add_result_types, add_result_shapes, add_result.get());
  add_result->set_scope(tensor_add->scope());

  build_info = GenerateKernelBuildInfo(add_result);
  AnfAlgo::SetSelectKernelBuildInfo(build_info, add_result.get());

  (void)manager->Replace(tensor_add, add_result);

  return add_layernorm;
}

const BaseRef AddLayernormFusion::DefinePattern() const {
  VectorRef add_layer_norm = VectorRef({prim::kPrimLayerNorm, VectorRef({prim::kPrimAdd, x1_, x2_}), gamma_, beta_,
                                        begin_norm_axis_, begin_params_axis_, eps_});
  return add_layer_norm;
}

std::vector<std::string> AddLayernormFusion::MustExistPrimitiveName() const {
  std::vector<std::string> ret{prim::kPrimLayerNorm->name()};
  return ret;
}

const BaseRef AddLayernormV3Fusion::DefinePattern() const {
  VectorRef add_layer_norm = VectorRef({prim::kPrimLayerNormV3, VectorRef({prim::kPrimAdd, x1_, x2_}), gamma_, beta_,
                                        begin_norm_axis_, begin_params_axis_, eps_});
  return add_layer_norm;
}

std::vector<std::string> AddLayernormV3Fusion::MustExistPrimitiveName() const {
  std::vector<std::string> ret{prim::kPrimLayerNormV3->name()};
  return ret;
}

const BaseRef AddLayernormExtFusion::DefinePattern() const {
  VectorRef add_layer_norm =
    VectorRef({prim::kPrimLayerNormExt, VectorRef({prim::kPrimAdd, x1_, x2_}), normalize_shape_, gamma_, beta_, eps_});
  return add_layer_norm;
}

std::vector<std::string> AddLayernormExtFusion::MustExistPrimitiveName() const {
  std::vector<std::string> ret{prim::kPrimLayerNormExt->name()};
  return ret;
}
}  // namespace opt
}  // namespace mindspore
