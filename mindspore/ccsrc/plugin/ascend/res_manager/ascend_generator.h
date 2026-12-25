/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_PLUGIN_ASCEND_RES_MANAGER_ASCEND_GENERATOR_H_
#define MINDSPORE_PLUGIN_ASCEND_RES_MANAGER_ASCEND_GENERATOR_H_
#include "ir/generator.h"
#include "include/backend/visible.h"

namespace mindspore::device::ascend {
struct PhiloxState {
  uint64_t seed;
  uint64_t offset;
};
class BACKEND_EXPORT AscendGeneratorImpl final : public random::GeneratorImpl {
 public:
  explicit AscendGeneratorImpl(int32_t device_id) : GeneratorImpl("Ascend", device_id) {}
  PhiloxState PhiloxEngineInputs(uint64_t increment);
  void ManualSeed(uint64_t seed) override;
  uint64_t InitialSeed() const override;
  tensor::TensorPtr GetState() const override;
  void SetState(const tensor::TensorPtr &state) override;
  std::shared_ptr<random::GeneratorImpl> Clone() const override;

 private:
  PhiloxState state_{0, 0};
};
}  // namespace mindspore::device::ascend
#endif
