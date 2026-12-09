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
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common/common_test.h"
#include "include/utils/ir_dump/dump_proto_interface.h"
#include "include/utils/ir_dump/onnx/onnx_exporter.h"
#include "ir/manager.h"
#include "ir/tensor.h"
#include "load_mindir/load_model.h"

namespace mindspore {
namespace {
FuncGraphPtr MakeTensorGraph(const tensor::TensorPtr &data, bool parameter) {
  auto graph = std::make_shared<FuncGraph>();
  if (parameter) {
    auto param = graph->add_parameter();
    param->set_name("weight");
    param->set_default_param(data);
    param->set_abstract(data->ToAbstract());
    graph->set_output(param);
  } else {
    auto value = NewValueNode(data);
    value->set_abstract(data->ToAbstract());
    graph->set_output(value);
  }
  return graph;
}

class TestCompressedTensorExport : public UT::Common {
 protected:
  void SetUp() override {
    UT::Common::SetUp();
    std::string pattern = testing::TempDir() + "mindir_compressed_export_XXXXXX";
    std::vector<char> path(pattern.begin(), pattern.end());
    path.push_back('\0');
    const auto dir = mkdtemp(path.data());
    ASSERT_NE(dir, nullptr);
    directory_ = dir;
  }

  void TearDown() override {
    if (!directory_.empty()) {
      std::filesystem::remove_all(directory_);
    }
    UT::Common::TearDown();
  }

  std::string directory_;
};
}  // namespace

/// Feature: Compressed MindIR parameter serialization.
/// Description: Export one-byte compressed weights with small and split-file logical shapes.
/// Expectation: Both paths write exactly one byte and preserve the compression type and shape.
TEST_F(TestCompressedTensorExport, ParameterUsesCompressedBufferLength) {
  for (const bool split : {false, true}) {
    SCOPED_TRACE(split);
    const int64_t elements = split ? int64_t{2} * 1024 * 1024 * 1024 : 16;
    auto data = std::make_shared<tensor::Tensor>(kNumberTypeInt8, ShapeVector{elements}, 1, kFSE);
    *static_cast<char *>(data->data_c()) = 'x';
    const auto base = directory_ + (split ? "/split" : "/together");
    {
      MindIRExporter exporter;
      ASSERT_TRUE(exporter.ExportProto(MakeTensorGraph(data, true), base));
    }
    std::ifstream input(base + (split ? "_graph.mindir" : ".mindir"), std::ios::binary);
    mind_ir::ModelProto model;
    ASSERT_TRUE(model.ParseFromIstream(&input));
    ASSERT_EQ(model.graph().parameter_size(), 1);
    const auto &param = model.graph().parameter(0);
    EXPECT_EQ(param.compression_type(), mind_ir::TensorProto::FSE);
    ASSERT_EQ(param.dims_size(), 1);
    EXPECT_EQ(param.dims(0), elements);
    if (split) {
      EXPECT_EQ(param.external_data().length(), 1);
      std::ifstream weights(directory_ + "/" + param.external_data().location(), std::ios::binary);
      weights.seekg(param.external_data().offset());
      EXPECT_EQ(weights.get(), 'x');
      // Alignment padding is also serialized and must not contain uninitialized heap bytes.
      char padding;
      while (weights.get(padding)) {
        EXPECT_EQ(padding, 0);
      }
    } else {
      EXPECT_EQ(param.raw_data(), "x");
    }
  }
}

/// Feature: Compressed MindIR tensor constants.
/// Description: Export and reload a float32 constant backed by two compressed bytes.
/// Expectation: The payload, compression type and logical shape survive the round trip.
TEST_F(TestCompressedTensorExport, ConstantPreservesCompressedPayload) {
  auto data = std::make_shared<tensor::Tensor>(kNumberTypeFloat32, ShapeVector{16}, 2, kFSE);
  auto bytes = static_cast<char *>(data->data_c());
  bytes[0] = 'a';
  bytes[1] = 'b';
  const auto serialized = GetBinaryProtoString(MakeTensorGraph(data, false));
  MindIRLoader loader(true, nullptr, 0, "AES-GCM", false);
  const auto graph = loader.LoadMindIR(serialized.data(), serialized.size());
  ASSERT_NE(graph, nullptr);
  const auto restored = GetValueNode<tensor::TensorPtr>(graph->output());
  ASSERT_NE(restored, nullptr);
  EXPECT_EQ(restored->compression_type(), kFSE);
  EXPECT_EQ(restored->shape(), ShapeVector{16});
  ASSERT_EQ(restored->device_address()->GetSize(), size_t{2});
  EXPECT_EQ(std::string(static_cast<const char *>(restored->data_c()), 2), "ab");
}

/// Feature: ONNX compressed tensor handling.
/// Description: Export compressed parameters and constants with embedded and external weights.
/// Expectation: A clear compression error is raised before reading the compressed payload.
TEST_F(TestCompressedTensorExport, OnnxRejectsCompressedTensors) {
  for (const bool parameter : {false, true}) {
    for (const bool external : {false, true}) {
      SCOPED_TRACE(parameter);
      SCOPED_TRACE(external);
      auto data = std::make_shared<tensor::Tensor>(kNumberTypeFloat32, ShapeVector{16}, 1, kFSE);
      *static_cast<char *>(data->data_c()) = 'x';
      const auto graph = MakeTensorGraph(data, parameter);
      // ONNX primitive conversion requires a live graph manager.
      const auto manager = Manage(graph, true);
      ASSERT_NE(manager, nullptr);
      ASSERT_NE(graph->manager(), nullptr);
      try {
        (void)GetOnnxProtoString(graph, {}, {}, 11, true, false, {}, external, directory_);
        FAIL() << "Expected compressed tensor rejection.";
      } catch (const std::exception &error) {
        EXPECT_NE(std::string(error.what()).find("ONNX export does not support compressed tensors"), std::string::npos)
          << error.what();
      }
    }
  }
}

/// Feature: Uncompressed MindIR parameter serialization.
/// Description: Export an ordinary float32 parameter through the same exporter.
/// Expectation: The existing logical byte count and payload remain unchanged.
TEST_F(TestCompressedTensorExport, UncompressedParameterIsUnchanged) {
  auto data = std::make_shared<tensor::Tensor>(kNumberTypeFloat32, ShapeVector{2});
  auto values = static_cast<float *>(data->data_c());
  values[0] = 1.0F;
  values[1] = 2.0F;
  const auto base = directory_ + "/uncompressed";
  MindIRExporter exporter;
  ASSERT_TRUE(exporter.ExportProto(MakeTensorGraph(data, true), base));
  std::ifstream input(base + ".mindir", std::ios::binary);
  mind_ir::ModelProto model;
  ASSERT_TRUE(model.ParseFromIstream(&input));
  ASSERT_EQ(model.graph().parameter_size(), 1);
  EXPECT_EQ(model.graph().parameter(0).raw_data(),
            std::string(reinterpret_cast<const char *>(values), 2 * sizeof(float)));
}
}  // namespace mindspore
