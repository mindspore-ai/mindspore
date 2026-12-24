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

#include "kernel/ascend/aclnn/pyboost_impl/customize/inplace_matmul.h"
#include <cstdint>
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_m.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
// Compare byte ranges, including views with a storage offset and foreign buffers with distinct base pointers.
bool MayOverlap(const TensorPtr &dst, const TensorPtr &src) {
  const auto dst_ptr = reinterpret_cast<uintptr_t>(dst->unsafe_data());
  const auto src_ptr = reinterpret_cast<uintptr_t>(src->unsafe_data());
  if (dst_ptr == 0 || src_ptr == 0 || !src->is_contiguous()) {
    return true;
  }
  const auto dst_begin = dst_ptr + dst->storage_offset() * dst->DataItemSize();
  const auto src_begin = src_ptr + src->storage_offset() * src->DataItemSize();
  return dst_begin < src_begin + src->DataSize() * src->DataItemSize() &&
         src_begin < dst_begin + dst->DataSize() * dst->DataItemSize();
}
}  // namespace

TensorPtr InplaceMatmulAscendCustomize(const TensorPtr &dst, const TensorPtr &mat1, const TensorPtr &mat2) {
  // Infer the result metadata only. The caller supplies the storage for aclnnMatmul.
  auto result = InferOutput<1>(prim::kPrimMatMulExt, mat1, mat2);
  if (dst->shape() != result->shape() || dst->data_type() != result->data_type() || !dst->is_contiguous()) {
    MS_EXCEPTION(ValueError)
      << "InplaceMatmul requires a contiguous destination with the matmul result shape and dtype.";
  }
  TensorToDevice(dst, mat1, mat2);
  auto cube_math_type = GetCubeMathType(IsAllowMatmulHF32());
  const bool needs_copy = MayOverlap(dst, mat1) || MayOverlap(dst, mat2);
  if (needs_copy) {
    TensorMalloc(result);
  } else {
    result = dst;
  }
  DISPATCH_ACLNN(aclnnMatmul, mat1, mat2, result, cube_math_type);
  if (needs_copy) {
    DISPATCH_ACLNN(aclnnInplaceCopy, dst, result);
  }
  return dst;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
