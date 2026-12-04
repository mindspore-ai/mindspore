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

#include "kernel/ascend/aclnn/pyboost_impl/customize/upsample_nearest2d.h"
#include "plugin/ascend/res_manager/stream_manager/ascend_stream_manager.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "kernel/ascend/aclnn/upsample_nearest_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "utils/log_adapter.h"
#include "primitive/auto_generate/gen_ops_primitive_u.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr UpsampleNearest2DAscendCustomize(const TensorPtr &input_tensor,
                                                   const std::optional<ValueTuplePtr> &output_size,
                                                   const std::optional<ValueTuplePtr> &scale_factors) {
  auto input_dtype_id = input_tensor->data_type();
  if (input_dtype_id == TypeId::kNumberTypeFloat64 || input_dtype_id == TypeId::kNumberTypeDouble) {
    MS_EXCEPTION(ValueError) << "For UpsampleNearest2D, input's type should not be float64, which is not supported.";
  }
  auto output = InferOutput<1>(prim::kPrimUpsampleNearest2D, input_tensor, output_size, scale_factors);

  const ShapeVector &osize = output->shape();
  if (CanSkipUpsampleNearestEmptyBatch(input_tensor->shape(), osize, input_dtype_id)) {
    TensorMalloc(output);
    return output;
  }
  std::vector<int64_t> output_size_vector = {osize.begin() + kDim2, osize.end()};

  TensorToDevice(input_tensor);
  TensorMalloc(output);
  DISPATCH_ACLNN(aclnnUpsampleNearest2d, input_tensor, output_size_vector, output);
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
