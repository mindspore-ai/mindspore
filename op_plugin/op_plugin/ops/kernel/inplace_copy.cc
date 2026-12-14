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
#include <torch/extension.h>
#include <algorithm>
#include <stdexcept>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {
namespace {
// ConvertToATenTensors wraps each view at its first element. Give copy_ one
// storage for aliased views so ATen can identify self-copies and partial overlap.
void RestoreSharedStorage(void *base, KernelInputInfo &info, at::Tensor &dst, at::Tensor &src) {
  const auto dst_layout = info.GetInputTensorLayout(0);
  const auto src_layout = info.GetInputTensorLayout(1);
  const auto dst_offset = dst_layout ? dst_layout->storage_offset : 0;
  const auto src_offset = src_layout ? src_layout->storage_offset : 0;
  const auto bytes = std::max(dst_offset * dst.element_size() + dst.storage().nbytes(),
                              src_offset * src.element_size() + src.storage().nbytes());
  auto storage = at::from_blob(base, {static_cast<int64_t>(bytes)}, at::kByte).storage();
  dst.set_(storage, dst_offset, dst.sizes(), dst.strides());
  src.set_(storage, src_offset, src.sizes(), src.strides());
}
}  // namespace

extern "C" int InplaceCopy(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                           void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
  auto self = tensors[0];
  auto src = tensors[1];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  if (params[0] != nullptr && params[0] == params[1]) {
    RestoreSharedStorage(params[0], input_info, self, src);
  }
  KernelInputUtils input_utils(input_info);
  bool non_blocking = input_utils.GetBoolInput(2);
  try {
    self.copy_(src, non_blocking);
  } catch (const c10::Error &error) {
    // MindSpore's tensor bindings propagate std::runtime_error across the Python boundary.
    throw std::runtime_error(error.what_without_backtrace());
  }
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
