/**
 * Copyright 2025 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 */
#include <torch/extension.h>
#include <iostream>
#include "utils/op_utils.h"

namespace op_plugin {
namespace aten_op {

extern "C" int OnesLikeExt(int nparam, void **params, int *ndims, int64_t **shapes,
                           const char **dtypes, void *stream, void *extra) {
    auto tensors = ConvertToATenTensors(nparam, params, ndims, shapes, dtypes, extra, c10::kCPU);
    auto input = tensors[0];
    auto at_output = tensors[nparam - 1];
    KernelInputInfo& input_info = *static_cast<KernelInputInfo*>(extra);
    KernelInputUtils input_utils(input_info);
    at::ones_like_out(at_output, input);
    return 0;
}
}  // namespace aten_op
}  // namespace op_plugin
