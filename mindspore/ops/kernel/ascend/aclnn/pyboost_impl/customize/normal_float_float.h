/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_NORMAL_FLOAT_FLOAT_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_NORMAL_FLOAT_FLOAT_H_
#include <memory>
#include "ir/generator.h"
#include "ir/tensor.h"
#include "ir/value.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr NormalFloatFloatAscendCustomize(const ScalarPtr &mean_float, const ScalarPtr &std_float,
                                                  const ValueTuplePtr &size,
                                                  const std::optional<random::GeneratorPtr> &generator,
                                                  const std::optional<Int64ImmPtr> &dtype,
                                                  const std::optional<Int64ImmPtr> &device,
                                                  const std::optional<BoolImmPtr> &pin_memory);
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_NORMAL_FLOAT_FLOAT_H_
