/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include <array>
#include <cstring>
#include "common/common_test.h"
#include "ir/generator.h"
#include "abstract/abstract_value.h"

namespace mindspore {
namespace {
// A backend with an opaque 24-byte state and no seed/offset reservation API.
class TestBackendGenerator final : public random::GeneratorImpl {
 public:
  explicit TestBackendGenerator(int32_t index) : GeneratorImpl("TestRng", index) {}
  void ManualSeed(uint64_t seed) override { data_ = {seed, 17, 23}; }
  uint64_t InitialSeed() const override { return data_[0]; }
  tensor::TensorPtr GetState() const override {
    auto tensor = std::make_shared<tensor::Tensor>(kNumberTypeUInt8, ShapeVector{24});
    std::memcpy(tensor->data_c(), data_.data(), sizeof(data_));
    return tensor;
  }
  void SetState(const tensor::TensorPtr &tensor) override {
    if (tensor->shape() != ShapeVector{24}) MS_EXCEPTION(ValueError) << "Invalid test backend state.";
    std::memcpy(data_.data(), tensor->data_c(), sizeof(data_));
  }
  std::shared_ptr<random::GeneratorImpl> Clone() const override {
    auto copy = std::make_shared<TestBackendGenerator>(device_id_);
    copy->SetState(GetState());
    return copy;
  }

 private:
  std::array<uint64_t, 3> data_{0, 17, 23};
};
void RegisterTestBackend() {
  static const bool registered = [] {
    random::RegisterGeneratorBackend("TestRng",
                                     [](int32_t index) { return std::make_shared<TestBackendGenerator>(index); });
    return true;
  }();
  (void)registered;
}
}  // namespace
class TestGenerator : public UT::Common {};

/// Feature: Backend Generator state and cloning.
/// Description: Save, clone and restore an independent Generator.
/// Expectation: State replay is exact and cloning preserves independent state.
TEST_F(TestGenerator, OpaqueStateAndClone) {
  RegisterTestBackend();
  auto generator = random::CreateGenerator("TestRng", 0);
  generator->impl()->ManualSeed(42);
  auto state = generator->impl()->GetState();
  EXPECT_EQ(state->DataSize(), 24);
  auto clone = std::make_shared<random::Generator>(generator->impl()->Clone());
  auto alias = std::make_shared<random::Generator>(generator->impl());
  EXPECT_EQ(generator->ToAbstract()->BuildType()->type_id(), kObjectTypeGenerator);
  EXPECT_TRUE(*generator == *alias);
  EXPECT_FALSE(*generator == *clone);
  generator->impl()->ManualSeed(7);
  EXPECT_EQ(clone->impl()->InitialSeed(), 42);
  generator->impl()->SetState(state);
  EXPECT_EQ(generator->impl()->InitialSeed(), 42);
  EXPECT_ANY_THROW(random::StepLegacyGenerator(generator, 4));
}

/// Feature: Default Generator identity and seeding.
/// Description: Query default generators before and after manual seeding.
/// Expectation: Default identity is stable and lazy generators inherit the seed.
TEST_F(TestGenerator, DefaultIdentityAndLazySeeding) {
  RegisterTestBackend();
  auto first = random::GetDefaultGenerator("TestRng", 0);
  auto independent = random::CreateGenerator("TestRng", 0);
  independent->impl()->ManualSeed(91);
  random::ManualSeedAllGenerators(42);
  EXPECT_EQ(first, random::GetDefaultGenerator("TestRng", 0));
  EXPECT_EQ(first->impl()->InitialSeed(), 42);
  auto later = random::GetDefaultGenerator("TestRng", 1);
  EXPECT_NE(first, later);
  EXPECT_EQ(later->impl()->InitialSeed(), 42);
  EXPECT_EQ(independent->impl()->InitialSeed(), 91);
  random::ManualSeedAllGenerators(7);
  EXPECT_EQ(first->impl()->InitialSeed(), 7);
  EXPECT_EQ(later->impl()->InitialSeed(), 7);
  EXPECT_ANY_THROW(random::CreateGenerator("UnregisteredRng", 0));
  EXPECT_ANY_THROW(random::CreateGenerator("CPU", 1));
}
}  // namespace mindspore
