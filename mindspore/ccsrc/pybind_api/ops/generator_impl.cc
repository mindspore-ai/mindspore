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

#include "pybind_api/ops/generator_impl.h"
#include <cstring>
#include <random>
#include "ir/generator.h"
#include "include/utils/tensor_py.h"
#include "include/runtime/pipeline/pipeline.h"
#include "pybind_api/gil_scoped_long_running.h"

namespace py = pybind11;
namespace mindspore {
namespace {
void WaitGeneratorTasks() {
  GilReleaseWithCheck gil_release;
  runtime::Pipeline::Get().frontend_stage()->Wait();
  runtime::Pipeline::Get().backend_stage()->Wait();
}
py::object StateWord(uint64_t word) {
  auto tensor = std::make_shared<tensor::Tensor>(kNumberTypeInt64, ShapeVector{})->cpu();
  std::memcpy(tensor->data_c(), &word, sizeof(word));
  return tensor::PackTensorToPyObject(tensor);
}
}  // namespace
void RegGeneratorImpl(const py::module *m) {
  using random::GeneratorPtr;
  (void)py::class_<random::Generator, GeneratorPtr>(*m, "GeneratorHandle")
    .def_property_readonly("device", [](const GeneratorPtr &g) { return g->impl()->device(); })
    .def_property_readonly("device_id", [](const GeneratorPtr &g) { return g->impl()->device_id(); })
    .def("clone",
         [](const GeneratorPtr &g) {
           WaitGeneratorTasks();
           return std::make_shared<random::Generator>(g->impl()->Clone());
         })
    .def("manual_seed",
         [](const GeneratorPtr &g, uint64_t seed) {
           WaitGeneratorTasks();
           g->impl()->ManualSeed(seed);
         })
    .def("initial_seed",
         [](const GeneratorPtr &g) {
           WaitGeneratorTasks();
           return g->impl()->InitialSeed();
         })
    .def("seed",
         [](const GeneratorPtr &g) {
           WaitGeneratorTasks();
           std::random_device source;
           uint64_t seed = (static_cast<uint64_t>(source()) << 32) | source();
           g->impl()->ManualSeed(seed);
           return seed;
         })
    .def("get_state",
         [](const GeneratorPtr &g) {
           WaitGeneratorTasks();
           return tensor::PackTensorToPyObject(g->impl()->GetState());
         })
    .def("set_state", [](const GeneratorPtr &g, const py::handle &state) {
      WaitGeneratorTasks();
      g->impl()->SetState(tensor::ConvertToTensor(state)->cpu());
    });
  auto module = *m;
  module.def("_create_generator", &random::CreateGenerator);
  module.def("_get_default_generator", &random::GetDefaultGenerator);
  module.def("_manual_seed_all_generators", [](uint64_t seed) {
    WaitGeneratorTasks();
    random::ManualSeedAllGenerators(seed);
  });
  module.def("_generator_set_state", [](const GeneratorPtr &g, const py::handle &state) {
    WaitGeneratorTasks();
    g->impl()->SetState(tensor::ConvertToTensor(state)->cpu());
    return StateWord(0);
  });
  module.def("_generator_step", [](const GeneratorPtr &g, const py::handle &step) {
    WaitGeneratorTasks();
    auto tensor = tensor::ConvertToTensor(step)->cpu();
    if (tensor->data_type() != kNumberTypeInt64 || tensor->DataSize() != 1) {
      MS_EXCEPTION(ValueError) << "Generator step must be a scalar int64 tensor.";
    }
    int64_t increment;
    std::memcpy(&increment, tensor->data_c(), sizeof(increment));
    if (increment < 0) MS_EXCEPTION(ValueError) << "Generator step must be non-negative.";
    auto [seed, offset] = random::StepLegacyGenerator(g, static_cast<uint64_t>(increment));
    return py::make_tuple(StateWord(seed), StateWord(offset));
  });
}
}  // namespace mindspore
