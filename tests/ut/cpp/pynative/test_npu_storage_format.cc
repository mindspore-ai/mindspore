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

#include <memory>
#include "gtest/gtest.h"
#include "include/pynative/utils/pyboost/npu_storage_format.h"

namespace mindspore::tensor {
namespace {
TensorPtr MakeView(const TensorPtr &input) {
  const ShapeVector shape{16, 16};
  auto view = std::make_shared<Tensor>(kNumberTypeFloat16, shape, input->device_address());
  view->set_storage_info(std::make_shared<TensorStorageInfo>(shape, ShapeVector{16, 1}, ShapeVector{1, 1, 16, 16},
                                                             ShapeVector{256, 256, 16, 1}, true));
  return view;
}
}  // namespace

/// Feature: Aliases with default kernel formats.
/// Description: The original ND allocation and a four-dimensional alias have different inferred layouts.
/// Expectation: The alias inherits the storage layout without changing the kernel format.
TEST(NpuStorageFormatTest, DefaultFormatAcrossRanks) {
  auto source = std::make_shared<Tensor>(kNumberTypeFloat32, ShapeVector{2, 3, 4},
                                         std::make_shared<device::DeviceAddress>(device::DeviceType::kAscend));
  auto view = std::make_shared<Tensor>(kNumberTypeFloat32, ShapeVector{1, 2, 3, 4}, source->device_address());
  ASSERT_EQ(source->format(), Format::DEFAULT_FORMAT);
  ASSERT_EQ(view->format(), Format::DEFAULT_FORMAT);
  EXPECT_EQ(GetNpuStorageFormat(view), Format::ND);
  EXPECT_EQ(view->format(), Format::DEFAULT_FORMAT);
  // The VM copies the kernel format before it attaches storage_info.
  auto result = std::make_shared<Tensor>(kNumberTypeFloat32, view->shape(), nullptr);
  result->set_device_address(view->device_address());
  result->set_format(view->format());
  EXPECT_EQ(GetNpuStorageFormat(source), Format::ND);
  EXPECT_EQ(GetNpuStorageFormat(result), Format::ND);
}

/// Feature: NPU storage layout queries and HyperOffload address tracking.
/// Description: Release a source and one branch of its view tree, retaining a sibling with an explicit ND layout.
/// Expectation: Weak address keys from either branch remain valid until the last alias is gone.
TEST(NpuStorageFormatTest, SiblingViewsKeepOneAddressOwner) {
  auto address = std::make_shared<device::DeviceAddress>(device::DeviceType::kAscend);
  address->InitStorageFormat(Format::ND);
  auto source = std::make_shared<Tensor>(kNumberTypeFloat16, ShapeVector{1, 1, 16, 16}, address);
  address.reset();
  source->set_format(Format::ND);
  auto a = MakeView(source);
  auto b = MakeView(source);
  std::weak_ptr<device::DeviceAddress> root = source->device_address();
  source.reset();
  auto child = MakeView(a);
  std::weak_ptr<device::DeviceAddress> key = child->device_address();
  a.reset();
  child.reset();
  EXPECT_EQ(key.lock(), b->device_address());
  EXPECT_FALSE(key.owner_before(root));
  EXPECT_FALSE(root.owner_before(key));
  EXPECT_EQ(GetNpuStorageFormat(b), Format::ND);
  EXPECT_EQ(b->format(), Format::DEFAULT_FORMAT);
  auto alias = std::make_shared<Tensor>(kNumberTypeFloat16, ShapeVector{1});
  alias->shallow_copy_from(*b);
  EXPECT_EQ(GetNpuStorageFormat(alias), Format::ND);
  EXPECT_NE(alias->id(), b->id());
  b.reset();
  EXPECT_EQ(key.lock(), alias->device_address());
  alias.reset();
  EXPECT_TRUE(key.expired());
  EXPECT_TRUE(root.expired());
}

/// Feature: Different addresses sharing storage, as in set_().
/// Description: Change the shared format, replace the raw pointer, then rebind one address.
/// Expectation: The format follows the storage owner. A new owner is independent.
TEST(NpuStorageFormatTest, SharedStorageSurvivesRelocation) {
  auto first = std::make_shared<device::DeviceAddress>(device::DeviceType::kAscend);
  auto second = std::make_shared<device::DeviceAddress>(device::DeviceType::kAscend);
  second->set_device_pointer(first->device_pointer());
  auto source = std::make_shared<Tensor>(kNumberTypeFloat16, ShapeVector{1, 1, 16, 16}, first);
  auto alias = std::make_shared<Tensor>(kNumberTypeFloat16, ShapeVector{16, 16}, second);
  source->set_format(Format::NCHW);
  EXPECT_EQ(GetNpuStorageFormat(alias), Format::NCHW);
  int storage = 0;
  first->SetDevicePtr(&storage);
  EXPECT_EQ(second->GetDevicePtr(), &storage);
  first->SetDevicePtr(nullptr);
  EXPECT_EQ(GetNpuStorageFormat(alias), Format::NCHW);
  second->set_storage_format(Format::ND);
  EXPECT_EQ(GetNpuStorageFormat(source), Format::ND);
  EXPECT_EQ(source->format(), Format::NCHW);
  source->set_device_address(std::make_shared<device::DeviceAddress>(device::DeviceType::kAscend));
  EXPECT_EQ(GetNpuStorageFormat(source), Format::NCHW);
  EXPECT_EQ(GetNpuStorageFormat(alias), Format::ND);
}

/// Feature: Storage layout after VM copies of a rebound tensor.
/// Description: Publish a default NCHW output and share its address with an alias carrying stale ND metadata.
/// Expectation: Copying the kernel format into the VM result does not change any storage query.
TEST(NpuStorageFormatTest, AliasCannotRefinePublishedLayout) {
  auto address = std::make_shared<device::DeviceAddress>(device::DeviceType::kAscend);
  auto source = std::make_shared<Tensor>(kNumberTypeFloat16, ShapeVector{1, 1, 16, 16}, address);
  ASSERT_EQ(GetNpuStorageFormat(source), Format::NCHW);
  auto alias = std::make_shared<Tensor>(kNumberTypeFloat16, ShapeVector{16, 16}, address);
  alias->set_format(Format::ND);
  EXPECT_EQ(GetNpuStorageFormat(alias), Format::NCHW);
  EXPECT_EQ(GetNpuStorageFormat(source), Format::NCHW);
  EXPECT_EQ(alias->format(), Format::ND);
}

/// Feature: Independent address clones and storage lifetime.
/// Description: Clone an address, change the clone and release the original aliases.
/// Expectation: A clone does not reset its source or keep the original pointer alive.
TEST(NpuStorageFormatTest, IndependentClone) {
  auto address = std::make_shared<device::DeviceAddress>(device::DeviceType::kAscend);
  address->set_storage_format(Format::NCDHW);
  std::weak_ptr<DevicePointer> owner = address->device_pointer();
  auto clone = address->CloneDeviceAddress();
  EXPECT_NE(clone->device_pointer(), address->device_pointer());
  clone->SetDevicePtr(nullptr);
  clone->set_storage_format(Format::ND);
  EXPECT_EQ(address->storage_format(), Format::NCDHW);
  address.reset();
  EXPECT_TRUE(owner.expired());
}

/// Feature: Device pointers created by clients with no shared layout metadata.
/// Description: Bind a plain pointer with its own deleter and drop all shared references.
/// Expectation: No new fields are assumed and the original deleter runs exactly once.
TEST(NpuStorageFormatTest, ExternalPointerKeepsOwnership) {
  int token = 0;
  int calls = 0;
  auto pointer = std::make_shared<DevicePointer>(&token, [&calls](void *, bool) { ++calls; });
  auto address = std::make_shared<device::DeviceAddress>(device::DeviceType::kAscend);
  address->set_device_pointer(pointer);
  address->InitStorageFormat(Format::NCDHW);
  EXPECT_EQ(address->storage_format(), Format::DEFAULT_FORMAT);
  auto tensor = std::make_shared<Tensor>(kNumberTypeFloat32, ShapeVector{1, 1, 1, 1}, address);
  EXPECT_EQ(GetNpuStorageFormat(tensor), Format::NCHW);
  address.reset();
  pointer.reset();
  EXPECT_EQ(calls, 0);
  tensor.reset();
  EXPECT_EQ(calls, 1);
}
}  // namespace mindspore::tensor
