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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_gather_backward.h"

#include "plugin/ascend/res_manager/stream_manager/ascend_stream_manager.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr NpuGatherBackwardAscendCustomize(const TensorPtr &grad, const ValueTuplePtr &self_size,
                                                   const Int64ImmPtr &dim, const TensorPtr &index,
                                                   const BoolImmPtr &sparse_grad) {
  MS_EXCEPTION_IF_NULL(dim);
  MS_EXCEPTION_IF_NULL(grad);
  MS_EXCEPTION_IF_NULL(index);
  MS_EXCEPTION_IF_NULL(self_size);

  auto output = InferOutput<1>(prim::kPrimNpuGatherBackward, grad, self_size, dim, index, sparse_grad);
  if (sparse_grad->value()) {
    MS_EXCEPTION(ValueError) << "For npu_gather_backward, sparse_grad=True is not supported.";
  }
  int64_t dim_value = dim->value();
  int64_t rank = static_cast<int64_t>(self_size->size());
  if (dim_value < -rank || dim_value >= rank) {
    MS_EXCEPTION(ValueError) << "For 'NpuGatherBackward', the value of 'dim' should be in [-" << rank << ", " << rank
                             << "), but got " << dim_value;
  }
  if (dim_value < 0) {
    dim_value += rank;
  }
  TensorToDevice(index, grad);
  TensorMalloc(output);

  // Async: zero the dense output, then scatter-add the gathered gradient along `dim`.
  DISPATCH_ACLNN(aclnnInplaceZero, output);
  DISPATCH_ACLNN(aclnnScatterAdd, output, dim_value, index, grad, output);
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
