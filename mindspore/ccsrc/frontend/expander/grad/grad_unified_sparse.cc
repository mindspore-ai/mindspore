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

#include "frontend/expander/bprop/bprop_irbuilder.h"
#include "frontend/expander/grad/grad_utils.h"

namespace mindspore::expander::bprop {
REG_BPROP_BUILDER("SparseTensorMakeCoo").SetBody(BODYFUNC(ib) {
  auto dv = ib->SparseTensorGatherValues(ib->GetInput(6), ib->GetInput(5));
  return {ib->OutZeros(ib->GetInput(0)), dv, ib->OutZeros(ib->GetInput(2)), ib->OutZeros(ib->GetInput(3)),
          ib->OutZeros(ib->GetInput(4))};
});
REG_BPROP_BUILDER("SparseTensorMakeCsr").SetBody(BODYFUNC(ib) {
  auto dv = ib->SparseTensorGatherValues(ib->GetInput(6), ib->GetInput(5));
  return {ib->OutZeros(ib->GetInput(0)), ib->OutZeros(ib->GetInput(1)), dv, ib->OutZeros(ib->GetInput(3)),
          ib->OutZeros(ib->GetInput(4))};
});
REG_BPROP_BUILDER("SparseTensorCoalesce").SetBody(BODYFUNC(ib) {
  // Identity in logical Tensor space. The constructor maps logical gradients
  // back to each original duplicate entry, exactly once.
  return {ib->GetInput(2)};
});
REG_BPROP_BUILDER("SparseTensorValues").SetBody(BODYFUNC(ib) {
  return {ib->SparseTensorValuesGrad(ib->GetInput(2), ib->GetInput(0))};
});
REG_BPROP_BUILDER("SparseTensorToDense").SetBody(BODYFUNC(ib) {
  return {ib->SparseTensorToDenseGrad(ib->GetInput(3), ib->GetInput(0), ib->GetInput(1)),
          ib->OutZeros(ib->GetInput(1))};
});
REG_BPROP_BUILDER("SparseTensorToCoo").SetBody(BODYFUNC(ib) {
  return {ib->SparseTensorConvertGrad(ib->GetInput(3), ib->GetInput(0)), ib->OutZeros(ib->GetInput(1))};
});
REG_BPROP_BUILDER("SparseTensorToCsr").SetBody(BODYFUNC(ib) {
  return {ib->SparseTensorConvertGrad(ib->GetInput(2), ib->GetInput(0))};
});
REG_BPROP_BUILDER("SparseTensorMask").SetBody(BODYFUNC(ib) {
  return {ib->SparseTensorMaskGrad(ib->GetInput(3), ib->GetInput(0), ib->GetInput(1)), ib->OutZeros(ib->GetInput(1))};
});
REG_BPROP_BUILDER("SparseTensorTranspose").SetBody(BODYFUNC(ib) {
  return {ib->SparseTensorTranspose(ib->GetInput(4), ib->GetInput(1), ib->GetInput(2)), ib->OutZeros(ib->GetInput(1)),
          ib->OutZeros(ib->GetInput(2))};
});
}  // namespace mindspore::expander::bprop
