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
extern "C" int Isin(int nparam, void **params, int *ndims, int64_t **shapes, const char **dtypes, void *stream,
                    void *extra) {
  auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra);
  auto elements = tensors[0];
  auto test_elements = tensors[1];
  auto output = tensors[nparam - 1];

  KernelInputInfo &input_info = *static_cast<KernelInputInfo *>(extra);
  KernelInputUtils input_utils(input_info);
  const bool assume_unique = input_utils.GetBoolInput(2);
  const bool invert = input_utils.GetBoolInput(3);

  at::isin_out(output, elements, test_elements, assume_unique, invert);
  return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
