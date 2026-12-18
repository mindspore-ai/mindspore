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

#include "mindspore/ops/kernel/cpu/pyboost/customize/greater_equal_scalar.h"
#include "mindspore/ops/kernel/cpu/pyboost/customize/less_equal_scalar.h"
#include "mindspore/ops/kernel/cpu/pyboost/customize/ne_scalar.h"
#include "mindspore/ops/kernel/cpu/pyboost/auto_generate/greater_equal.h"
#include "mindspore/ops/kernel/cpu/pyboost/auto_generate/less_equal.h"
#include "mindspore/ops/kernel/cpu/pyboost/auto_generate/not_equal.h"
#include "ops_utils/op_utils.h"

namespace mindspore::kernel::pyboost {
namespace {
// With strict dispatch the actual input can be on CPU even when the API selected an Ascend scalar overload.
template <typename Compare>
void CompareScalar(const std::shared_ptr<OpRunner> &op, const TensorPtr &input, const ScalarPtr &other) {
  OpRunner::InferOpOutput(op, input, other);
  constexpr auto cpu = device::DeviceType::kCPU;
  ops::CheckScalarCompareTypes(input->data_type(), other->type()->type_id());
  const auto dtype = ops::PromoteTensorScalarType(input->data_type(), other->type()->type_id());
  if (dtype == kTypeUnknown) {
    MS_LOG(EXCEPTION) << "For " << op->primitive()->name() << ", failed to promote " << input->Dtype()->ToString()
                      << " and " << other->type()->ToString();
  }
  const auto lhs = PyBoostUtils::CastTensor(input, dtype, cpu);
  const auto rhs = PyBoostUtils::ScalarToTensor(other, TypeIdToType(dtype));
  const auto compare = OpFactory<Compare>::Get().Create(cpu, CurrentStream::id());
  op->set_outputs({compare->Call(lhs, rhs)});
}
}  // namespace

void NeScalarCPUCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &input, const ScalarPtr &other) {
  CompareScalar<NotEqual>(op, input, other);
}

void GreaterEqualScalarCPUCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &input,
                                    const ScalarPtr &other) {
  CompareScalar<GreaterEqual>(op, input, other);
}

void LessEqualScalarCPUCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &input, const ScalarPtr &other) {
  CompareScalar<LessEqual>(op, input, other);
}
}  // namespace mindspore::kernel::pyboost
