/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#include "ms_extension/all.h"

namespace custom {

// Validation fixture scope: Ascend tensors with identical shapes and dtypes.
ms::Tensor add_custom(const ms::Tensor &x, const ms::Tensor &y) {
  if (x.shape() != y.shape()) {
    throw std::runtime_error("add_custom requires same shape inputs");
  }
  if (x.data_type() != y.data_type()) {
    throw std::runtime_error("add_custom requires same dtype inputs");
  }

  auto result = ms::Tensor(x.data_type(), x.shape());
  // aclnnAdd(input, other, alpha, output): output = input + alpha * other.
  mindspore::ScalarPtr alpha = std::make_shared<mindspore::FP32Imm>(1.0f);
  ms::TensorToDevice(x, y);
  ms::TensorAllocate(result);
  MS_DISPATCH_ACLNN(aclnnAdd, x, y, alpha, result);
  return result;
}

}  // namespace custom

PYBIND11_MODULE(MS_EXTENSION_NAME, m) { m.def("add_custom", PYBOOST_CALLER(1, custom::add_custom)); }
