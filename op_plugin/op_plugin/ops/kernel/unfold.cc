/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */
#include <torch/extension.h>

#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {
extern "C" int Unfold(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                      void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra);
  auto input = tensors[0];
  auto output = tensors[nparam - 1];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);
  const auto dimension = input_utils.GetIntInput(1);
  const auto size = input_utils.GetIntInput(2);
  const auto step = input_utils.GetIntInput(3);

  const auto result = input.unfold(dimension, size, step);
  output.copy_(result);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
