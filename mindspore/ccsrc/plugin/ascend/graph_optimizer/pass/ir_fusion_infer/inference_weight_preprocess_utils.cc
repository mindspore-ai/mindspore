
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

#include "plugin/ascend/graph_optimizer/pass/ir_fusion_infer/inference_weight_preprocess_utils.h"
#include <cstring>
#include <string>
#include <limits>
#include <memory>
#include <algorithm>
#include "include/runtime/hardware_abstract/kernel_base/kernel_info.h"
#include "ir/tensor_new.h"
#include "ir/dtype/tensor_type.h"
#include "include/runtime/hardware_abstract/collective/collective_manager.h"
#include "primitive/auto_generate/gen_ops_primitive_l.h"

namespace mindspore {
namespace opt {
namespace {
float int32_to_float(std::int32_t int_value) {
  union {
    std::int32_t i;
    float f;
  } converter;
  converter.i = int_value;
  return converter.f;
}

}  // namespace

std::shared_ptr<ValueNode> CreateValueNode(const tensor::TensorPtr &assist_tensor, const TensorTypePtr &tensor_type) {
  MS_EXCEPTION_IF_NULL(assist_tensor);
  tensor::DeviceInfo device_info{kOpFormat_DEFAULT, tensor_type};
  assist_tensor->set_device_info(device_info);

  auto assist_const = std::make_shared<ValueNode>(assist_tensor);
  auto assist_abstract = assist_tensor->ToAbstract();
  assist_const->set_abstract(assist_abstract);
  auto assist_kernel_info = std::make_shared<device::KernelInfo>();
  assist_const->set_kernel_info(assist_kernel_info);
  kernel::KernelBuildInfo::KernelBuildInfoBuilder builder;
  builder.SetOutputsFormat({kOpFormat_DEFAULT});
  builder.SetOutputsDeviceType({common::AnfAlgo::GetOutputInferDataType(assist_const, 0)});
  builder.SetOutputsKernelObjectType({kernel::KernelObjectType::TENSOR});
  AnfAlgo::SetSelectKernelBuildInfo(builder.Build(), assist_const.get());
  return assist_const;
}

tensor::TensorPtr GetParamFromLoad(const CNodePtr &load, const bool unused) {
  if (IsPrimitiveCNode(load, prim::kPrimLoad)) {
    auto anf_node = common::AnfAlgo::GetInputNode(load, kIndex0);
    MS_EXCEPTION_IF_NULL(anf_node);
    if (anf_node->isa<Parameter>()) {
      auto para = anf_node->cast<ParameterPtr>();
      MS_EXCEPTION_IF_NULL(para);
      if (para->has_default()) {
        auto value = para->default_param();
        MS_EXCEPTION_IF_NULL(value);
        auto tensor = value->cast<std::shared_ptr<tensor::Tensor>>();
        MS_EXCEPTION_IF_NULL(tensor);
        auto cpu_tensor = tensor->cpu();
        if (unused) {
          auto param_info = para->param_info();
          param_info->set_ignore_device_addr(true);
        }
        return cpu_tensor;
      }
    }
  }
  return nullptr;
}

std::shared_ptr<ValueNode> ConvertBiasToInt32(const AnfNodePtr &bias_node, const AnfNodePtr &scale_node,
                                              const bool &with_allreduce, const TypeId &dtype) {
  auto bias_param = GetParamFromLoad(bias_node->cast<CNodePtr>(), true);
  MS_EXCEPTION_IF_NULL(bias_param);
  auto scale_param = GetParamFromLoad(scale_node->cast<CNodePtr>(), false);
  MS_EXCEPTION_IF_NULL(scale_param);
  auto origin_shape = bias_param->shape();
  auto shape = common::AnfAlgo::GetOutputInferShape(bias_node, kIndex0);
  if (shape.size() != 1 || origin_shape.size() != 1) {
    MS_LOG(EXCEPTION) << "shape.size():" << shape.size() << " origin_shape.size():" << origin_shape.size()
                      << " not all == 1.";
  }
  bool need_rank_offset = false;
  if (origin_shape[0] != shape[0]) {
    need_rank_offset = true;
  }
  auto bias_param_cpu = bias_param->cpu();
  void *bias_data = bias_param_cpu->data_c();
  auto scale_param_cpu = scale_param->cpu();
  void *scale_data = scale_param_cpu->data_c();
  auto global_rank_id = distributed::collective::CollectiveManager::instance()->global_rank_id();
  tensor::TensorPtr assist_tensor = tensor::from_spec(kNumberTypeInt32, shape, device::DeviceType::kCPU);
  TensorTypePtr tensor_type = std::make_shared<TensorType>(kInt32);
  auto len = shape[0];

  auto rank_offset = need_rank_offset ? global_rank_id * len : 0;
  const double int32_max = static_cast<double>(std::numeric_limits<int32_t>::max());
  const double int32_min = static_cast<double>(std::numeric_limits<int32_t>::min());
  void *dst_data = assist_tensor->data_c();
  if (dtype == TypeId::kNumberTypeFloat16) {
    /**
     *  Logic when dtype is kNumberTypeFloat16:
     * (1) scale[int64] -> scale[int32] -> scale[float32];
     * (2) bias[float16] -> bias[float32];
     * (3) res = div(bias, scale) [fp64] -> round[fp64]
     * (4) res[fp64] -> res[int64] -> clamp[int32]
     */
    float16 *bias_data_t = reinterpret_cast<float16 *>(bias_data) + rank_offset;
    int64_t *scale_data_t = reinterpret_cast<int64_t *>(scale_data) + rank_offset;
    int32_t *dst_data_t = reinterpret_cast<int32_t *>(dst_data);
    for (int i = 0; i < len; i++) {
      if (global_rank_id == 0 || (!with_allreduce)) {
        int32_t scale_int32 = static_cast<int32_t>(scale_data_t[i]);
        float scale_fp32 = int32_to_float(scale_int32);
        double bias_fp64 = static_cast<double>(bias_data_t[i]);
        double res_fp64 = std::clamp(round(bias_fp64 / scale_fp32), int32_min, int32_max);
        dst_data_t[i] = static_cast<int32_t>(res_fp64);
      } else {
        dst_data_t[i] = 0;
      }
    }
  } else if (dtype == TypeId::kNumberTypeBFloat16) {
    /**  Logic when dtype is kNumberTypeBFloat16:
     * (1) scale[float32];
     * (2) bias[bfloat16] -> bias[float32];
     * (3) res = div(bias, scale) [fp64] -> round[fp64]
     * (4) res[fp64] -> res[int64] -> clamp[int32]
     */
    bfloat16 *bias_data_t = reinterpret_cast<bfloat16 *>(bias_data) + rank_offset;
    float *scale_fp32 = reinterpret_cast<float *>(scale_data) + rank_offset;
    int32_t *dst_data_t = reinterpret_cast<int32_t *>(dst_data);
    for (int i = 0; i < len; i++) {
      if (global_rank_id == 0 || (!with_allreduce)) {
        double bias_fp64 = static_cast<double>(bias_data_t[i]);
        double res_fp64 = std::clamp(round(bias_fp64 / scale_fp32[i]), int32_min, int32_max);
        dst_data_t[i] = static_cast<int32_t>(res_fp64);
      } else {
        dst_data_t[i] = 0;
      }
    }
  } else {
    return nullptr;  // unsupported dtypes
  }

  return CreateValueNode(assist_tensor, tensor_type);
}

std::shared_ptr<ValueNode> ConvertInt32BiasForMultiRank(const AnfNodePtr &bias_node) {
  MS_EXCEPTION_IF_NULL(bias_node);
  auto bias_param = GetParamFromLoad(bias_node->cast<CNodePtr>(), true);
  MS_EXCEPTION_IF_NULL(bias_param);
  auto bias_param_cpu = bias_param->cpu();
  void *bias_data = bias_param_cpu->data_c();
  auto global_rank_id = distributed::collective::CollectiveManager::instance()->global_rank_id();
  auto group_map = distributed::collective::CollectiveManager::instance()->get_group_map();
  const std::string tp_str = "tp-";
  auto tp_itr = std::find_if(group_map.begin(), group_map.end(), [tp_str](auto &ele) {
    return ele.first.length() >= tp_str.length() && ele.first.substr(0, tp_str.length()) == tp_str;
  });
  uint32_t global_rank_size = distributed::collective::CollectiveManager::instance()->global_rank_size();
  uint32_t tp_world_size = tp_itr == group_map.end() ? global_rank_size : tp_itr->second.size();
  global_rank_id = global_rank_id % tp_world_size;
  auto origin_shape = bias_param->shape();
  auto shape = common::AnfAlgo::GetOutputInferShape(bias_node, kIndex0);
  if (shape.size() != 1 || origin_shape.size() != 1) {
    MS_LOG(EXCEPTION) << "shape.size():" << shape.size() << " origin_shape.size():" << origin_shape.size()
                      << " not all == 1.";
  }
  bool need_rank_offset = false;
  if (origin_shape[0] != shape[0]) {
    need_rank_offset = true;
  }

  tensor::TensorPtr assist_tensor = tensor::from_spec(kNumberTypeInt32, shape, device::DeviceType::kCPU);
  TensorTypePtr tensor_type = std::make_shared<TensorType>(kInt32);
  auto len = shape[0];

  auto rank_offset = need_rank_offset ? global_rank_id * len : 0;
  if (rank_offset + len > origin_shape[0]) {
    MS_LOG(EXCEPTION) << bias_node->fullname_with_scope() << " rank_offset:" << rank_offset << " + len:" << len
                      << " > origin_shape[0]:" << origin_shape[0];
  }
  int32_t *bias_data_t = reinterpret_cast<int32_t *>(bias_data) + rank_offset;
  int32_t *dst_data_t = reinterpret_cast<int32_t *>(assist_tensor->data_c());
  if (global_rank_id == 0) {
    memcpy_s(dst_data_t, len * sizeof(int32_t), bias_data_t, len * sizeof(int32_t));
  } else {
    memset_s(dst_data_t, len * sizeof(int32_t), 0, len * sizeof(int32_t));
  }

  return CreateValueNode(assist_tensor, tensor_type);
}
}  // namespace opt
}  // namespace mindspore
