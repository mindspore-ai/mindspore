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

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>
#if defined(__linux__) && (UINTPTR_MAX > UINT32_MAX)
#include <sys/mman.h>
#endif
#include "common/common_test.h"
#include "ir/dtype/container.h"
#include "ir/dtype/tensor_type.h"
#include "ir/value.h"
#include "kernel/cpu/cpu_kernel.h"
#include "nnacl/errorcode.h"
#include "nnacl/fp32/strided_slice_fp32.h"
#define private public
#include "kernel/cpu/native/stridedslice_cpu_kernel.h"
#undef private

namespace mindspore {
namespace kernel {
namespace {
using stridedslice_cpu::StridedSliceCpuKernelMod;

StridedSliceStruct LastElementSlice(TypeIdC dtype, const std::vector<int> &shape) {
  StridedSliceStruct slice{};
  slice.data_type_ = dtype;
  slice.in_shape_size_ = DIMENSION_8D;
  for (size_t i = 0; i < DIMENSION_8D; ++i) {
    const int dim = i < shape.size() ? shape[i] : 1;
    slice.in_shape_[i] = dim;
    slice.begins_[i] = dim - 1;
    slice.ends_[i] = dim;
    slice.strides_[i] = 1;
  }
  return slice;
}

class StridedSliceCpuKernelTest : public UT::Common {
 protected:
  using Index = std::array<int64_t, 2>;

  void Prepare(const TypePtr &dtype, const ShapeVector &input_shape, void *input, const ShapeVector &output_shape,
               void *output, Index begin, Index end, Index stride = {1, 1}, std::array<int64_t, 5> masks = {}) {
    auto tensor_type = std::make_shared<TensorType>(dtype);
    input_.SetHostInfo(std::make_shared<abstract::Shape>(input_shape), tensor_type, kValueAny);
    output_.SetHostInfo(std::make_shared<abstract::Shape>(output_shape), tensor_type, kValueAny);
    input_.set_device_ptr(input);
    output_.set_device_ptr(output);

    inputs_ = {&input_};
    indices_ = {begin, end, stride};
    auto tuple_shape = std::make_shared<abstract::TupleShape>(abstract::BaseShapePtrList(2, abstract::kNoShape));
    auto tuple_type = std::make_shared<Tuple>(TypePtrList(2, kInt64));
    for (size_t i = 0; i < indices_.size(); ++i) {
      tuples_[i].SetHostInfo(tuple_shape, tuple_type, kValueAny);
      tuples_[i].set_device_ptr(indices_[i].data());
      ASSERT_EQ(tuples_[i].size(), indices_[i].size() * sizeof(int64_t));
      inputs_.push_back(&tuples_[i]);
    }
    for (size_t i = 0; i < masks.size(); ++i) {
      masks_[i] = std::make_unique<KernelTensor>();
      masks_[i]->SetHostInfo(abstract::kNoShape, kInt64, MakeValue(masks[i]));
      inputs_.push_back(masks_[i].get());
    }
    ASSERT_TRUE(kernel_.Init(inputs_, outputs_));
    ASSERT_EQ(kernel_.Resize(inputs_, outputs_), KRET_OK);
  }

  StridedSliceCpuKernelMod kernel_;
  KernelTensor input_;
  KernelTensor output_;
  std::array<Index, 3> indices_;
  std::array<KernelTensor, 3> tuples_;
  std::array<std::unique_ptr<KernelTensor>, 5> masks_;
  std::vector<KernelTensor *> inputs_;
  std::vector<KernelTensor *> outputs_{&output_};
};

/// Feature: NNACL StridedSlice loop indices.
/// Description: Slice [1:2:INT32_MAX] from a two-element input.
/// Expectation: The loop copies the last element once and terminates without wrapping.
TEST_F(StridedSliceCpuKernelTest, MaxInt32Stride) {
  auto slice = LastElementSlice(::kNumberTypeInt8, {2});
  slice.strides_[0] = INT32_MAX;
  const int8_t input[] = {3, 7};
  int8_t output[] = {0, 0};
  ASSERT_EQ(DoStridedSliceIn8D(input, output, &slice), NNACL_OK);
  EXPECT_EQ(output[0], 7);
  EXPECT_EQ(output[1], 0);
}

/// Feature: NNACL StridedSlice parameter validation.
/// Description: Supply a negative dimension, a zero stride or a last coordinate beyond the input.
/// Expectation: Each invalid slice returns an error before writing any output.
TEST_F(StridedSliceCpuKernelTest, InvalidSliceParameters) {
  const int8_t input[] = {1, 2, 3};
  int8_t output[] = {0, 0};
  auto slice = LastElementSlice(::kNumberTypeInt8, {2});
  slice.in_shape_[0] = -1;
  EXPECT_EQ(DoStridedSliceIn8D(input, output, &slice), NNACL_ERR);
  slice.in_shape_[0] = 2;
  slice.strides_[0] = 0;
  EXPECT_EQ(DoStridedSliceIn8D(input, output, &slice), NNACL_ERR);
  slice.strides_[0] = 1;
  slice.ends_[0] = 3;
  EXPECT_EQ(DoStridedSliceIn8D(input, output, &slice), NNACL_ERR);
  EXPECT_EQ(output[0], 0);
  EXPECT_EQ(output[1], 0);
}

/// Feature: NNACL FastStride with a negative stride.
/// Description: Copy every other byte starting at the last element.
/// Expectation: The output contains 6, 4, 2 in that order.
TEST_F(StridedSliceCpuKernelTest, FastStrideNegativeStride) {
  const uint8_t input[] = {1, 2, 3, 4, 5, 6};
  uint8_t output[3] = {};
  FastStride(input + 5, output, 3, -2, 1, 1, 0);
  EXPECT_EQ(output[0], 6);
  EXPECT_EQ(output[1], 4);
  EXPECT_EQ(output[2], 2);
}

/// Feature: StridedSlice CPU kernel explicit ellipsis.
/// Description: Slice x[..., :2] with the ellipsis spanning the first two axes.
/// Expectation: Every row retains its first two elements in input order.
TEST_F(StridedSliceCpuKernelTest, ExplicitMultiAxisEllipsis) {
  auto check = [this](int64_t rows, const std::vector<int8_t> &expected) {
    std::vector<int8_t> input(2 * rows * 4);
    std::iota(input.begin(), input.end(), 0);
    std::vector<int8_t> output(expected.size(), -1);
    ASSERT_NO_FATAL_FAILURE(Prepare(kInt8, {2, rows, 4}, input.data(),  // input
                                    {2, rows, 2}, output.data(),        // slice
                                    {0, 0}, {0, 2}, {1, 1}, {0, 0, 1, 0, 0}));
    ASSERT_TRUE(kernel_.Launch(inputs_, {}, outputs_));
    EXPECT_EQ(output, expected);
  };
  check(4, {0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29});
  check(3, {0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21});
}

/// Feature: StridedSlice CPU kernel shrink axis with large positive int64 stride.
/// Description: Shrink axis 0 of a [2, 2] tensor with stride INT32_MAX + 1.
/// Expectation: Shrink normalization replaces the stride before int32 range checks and copies the selected row.
TEST_F(StridedSliceCpuKernelTest, ShrinkAxisLargePositiveStride) {
  int8_t input[] = {1, 2, 3, 4};
  std::vector<int8_t> output(2, 0);
  const int64_t large_stride = static_cast<int64_t>(INT32_MAX) + 1;
  ASSERT_NO_FATAL_FAILURE(
    Prepare(kInt8, {2, 2}, input, {2}, output.data(), {-1, 0}, {2, 2}, {large_stride, 1}, {0, 0, 0, 0, 1}));
  ASSERT_TRUE(kernel_.Launch(inputs_, {}, outputs_));
  EXPECT_EQ(output, (std::vector<int8_t>{3, 4}));

  std::fill(output.begin(), output.end(), 0);
  ASSERT_NO_FATAL_FAILURE(
    Prepare(kInt8, {2, 2}, input, {2}, output.data(), {-1, 0}, {2, 2}, {large_stride, 1}, {1, 0, 0, 0, 1}));
  ASSERT_TRUE(kernel_.Launch(inputs_, {}, outputs_));
  EXPECT_EQ(output, (std::vector<int8_t>{1, 2}));
}

/// Feature: StridedSlice CPU kernel oversized int64 strides.
/// Description: Slice a [2, 1] tensor with positive and negative int64 strides outside the int32 range.
/// Expectation: Clamping the stride to [-INT32_MAX, INT32_MAX] preserves the sign and selects the expected element.
TEST_F(StridedSliceCpuKernelTest, OversizedInt64Strides) {
  int8_t input[] = {10, 20};
  int8_t output = 0;
  ASSERT_NO_FATAL_FAILURE(Prepare(kInt8, {2, 1}, input, {1, 1}, &output, {1, 0}, {0, 1}, {-4294967297LL, 1}));
  ASSERT_TRUE(kernel_.Launch(inputs_, {}, outputs_));
  EXPECT_EQ(output, 20);

  output = 0;
  ASSERT_NO_FATAL_FAILURE(Prepare(kInt8, {2, 1}, input, {1, 1}, &output, {1, 0}, {0, 1}, {INT64_MIN, 1}));
  ASSERT_TRUE(kernel_.Launch(inputs_, {}, outputs_));
  EXPECT_EQ(output, 20);

  output = 0;
  ASSERT_NO_FATAL_FAILURE(Prepare(kInt8, {2, 1}, input, {1, 1}, &output, {0, 0}, {2, 1}, {4294967297LL, 1}));
  ASSERT_TRUE(kernel_.Launch(inputs_, {}, outputs_));
  EXPECT_EQ(output, 10);
}

/// Feature: StridedSlice CPU kernel zero stride on ignored mask positions.
/// Description: Supply stride 0 on ellipsis, new-axis, and shrink-axis specs, and on an active slice axis.
/// Expectation: Ignored mask positions succeed while an active axis with stride 0 is rejected.
TEST_F(StridedSliceCpuKernelTest, ZeroStrideOnMaskedAxes) {
  int8_t input[] = {1, 2, 3, 4};
  std::vector<int8_t> output(2, 0);
  // Ellipsis on spec 0 with stride 0, slicing column 0 on axis 1 -> [1, 3].
  ASSERT_NO_FATAL_FAILURE(
    Prepare(kInt8, {2, 2}, input, {2, 1}, output.data(), {0, 0}, {0, 1}, {0, 1}, {0, 0, 1, 0, 0}));
  ASSERT_TRUE(kernel_.Launch(inputs_, {}, outputs_));
  EXPECT_EQ(output, (std::vector<int8_t>{1, 3}));

  // New axis on spec 0 with stride 0, slicing axis 0 [1:2] -> shape [1, 1, 2] = [3, 4].
  std::fill(output.begin(), output.end(), 0);
  ASSERT_NO_FATAL_FAILURE(
    Prepare(kInt8, {2, 2}, input, {1, 1, 2}, output.data(), {0, 1}, {0, 2}, {0, 1}, {0, 0, 0, 1, 0}));
  ASSERT_TRUE(kernel_.Launch(inputs_, {}, outputs_));
  EXPECT_EQ(output, (std::vector<int8_t>{3, 4}));

  // Shrink axis 0 with stride 0 -> row 1 = [3, 4].
  std::fill(output.begin(), output.end(), 0);
  ASSERT_NO_FATAL_FAILURE(Prepare(kInt8, {2, 2}, input, {2}, output.data(), {1, 0}, {2, 2}, {0, 1}, {0, 0, 0, 0, 1}));
  ASSERT_TRUE(kernel_.Launch(inputs_, {}, outputs_));
  EXPECT_EQ(output, (std::vector<int8_t>{3, 4}));

  // Active axis with stride 0 must still fail.
  ASSERT_NO_FATAL_FAILURE(Prepare(kInt8, {2, 2}, input, {2, 1}, output.data(), {0, 0}, {2, 1}, {0, 1}));
  EXPECT_FALSE(kernel_.Launch(inputs_, {}, outputs_));
}

/// Feature: StridedSlice CPU kernel negative strides.
/// Description: Reverse the rows of a [2, 4] input while selecting columns 1:3.
/// Expectation: The non-split axis is reversed, yielding [[5, 6], [1, 2]].
TEST_F(StridedSliceCpuKernelTest, ReverseRowsAndSliceColumns) {
  int8_t input[] = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<int8_t> output(4);
  ASSERT_NO_FATAL_FAILURE(Prepare(kInt8, {2, 4}, input, {2, 2}, output.data(), {0, 1}, {0, 3}, {-1, 1}, {1, 1}));
  ASSERT_TRUE(kernel_.Launch(inputs_, {}, outputs_));
  EXPECT_EQ(output, (std::vector<int8_t>{5, 6, 1, 2}));
}

/// Feature: StridedSlice CPU kernel empty input.
/// Description: Slice [0, 4] to [0, 2] with no data buffers.
/// Expectation: Resize and Launch succeed without accessing either buffer.
TEST_F(StridedSliceCpuKernelTest, EmptyOuterDimension) {
  ASSERT_NO_FATAL_FAILURE(Prepare(kInt8, {0, 4}, nullptr, {0, 2}, nullptr, {0, 1}, {0, 3}));
  EXPECT_TRUE(kernel_.Launch(inputs_, {}, outputs_));
}

/// Feature: StridedSlice CPU kernel buffer validation.
/// Description: Advertise only three bytes for a four-element int8 result.
/// Expectation: Launch fails without modifying the backing storage.
TEST_F(StridedSliceCpuKernelTest, UndersizedOutputBuffer) {
  int8_t input[] = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<int8_t> output(4);
  ASSERT_NO_FATAL_FAILURE(Prepare(kInt8, {2, 4}, input, {2, 2}, output.data(), {0, 1}, {2, 3}));
  output_.set_size(3);
  EXPECT_FALSE(kernel_.Launch(inputs_, {}, outputs_));
  EXPECT_EQ(output, std::vector<int8_t>(4, 0));
}

/// Feature: StridedSlice CPU kernel output count validation.
/// Description: The declared output fits its buffer, but the normalized slice selects six elements instead of four.
/// Expectation: Launch rejects the mismatch before either execution path writes to the buffer.
TEST_F(StridedSliceCpuKernelTest, MismatchedSliceCount) {
  int8_t input[] = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<int8_t> output(6);
  ASSERT_NO_FATAL_FAILURE(Prepare(kInt8, {2, 4}, input, {2, 2}, output.data(), {0, 1}, {2, 4}));
  EXPECT_FALSE(kernel_.Launch(inputs_, {}, outputs_));
  EXPECT_EQ(output, std::vector<int8_t>(6, 0));
}

#if defined(__linux__) && (UINTPTR_MAX > UINT32_MAX)
template <typename T>
auto MapInput(size_t count) {
  const size_t bytes = count * sizeof(T);
  void *addr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  auto unmap = [bytes](T *ptr) { (void)munmap(ptr, bytes); };
  return std::unique_ptr<T[], decltype(unmap)>(addr == MAP_FAILED ? nullptr : static_cast<T *>(addr), unmap);
}

/// Feature: NNACL StridedSlice element offsets.
/// Description: Select the last int8 element of [1, 46341, 46341].
/// Expectation: The element offset above INT32_MAX addresses the sentinel.
TEST_F(StridedSliceCpuKernelTest, LargeInt8ElementOffset) {
  constexpr size_t kSide = 46341;
  auto input = MapInput<int8_t>(kSide * kSide);
  ASSERT_NE(input.get(), nullptr);
  input[kSide * kSide - 1] = 37;
  auto slice = LastElementSlice(::kNumberTypeInt8, {1, kSide, kSide});
  int8_t output = 0;
  ASSERT_EQ(DoStridedSliceIn8D(input.get(), &output, &slice), NNACL_OK);
  EXPECT_EQ(output, 37);
}

/// Feature: NNACL StridedSlice byte offsets.
/// Description: Select the last float32 element of [1, 23171, 23171].
/// Expectation: The byte offset above INT32_MAX addresses the sentinel.
TEST_F(StridedSliceCpuKernelTest, LargeFloat32ByteOffset) {
  constexpr size_t kSide = 23171;
  auto input = MapInput<float>(kSide * kSide);
  ASSERT_NE(input.get(), nullptr);
  input[kSide * kSide - 1] = 13.5f;
  auto slice = LastElementSlice(::kNumberTypeFloat32, {1, kSide, kSide});
  float output = 0;
  ASSERT_EQ(DoStridedSliceIn8D(input.get(), &output, &slice), NNACL_OK);
  EXPECT_EQ(output, 13.5f);
}

/// Feature: StridedSlice CPU kernel parallel outer offsets.
/// Description: Select the last column of two int8 rows of width 1073741825.
/// Expectation: Separate outer tasks copy both sentinels in row order.
TEST_F(StridedSliceCpuKernelTest, LargeParallelOuterOffset) {
  constexpr size_t kCols = 1073741825;
  auto input = MapInput<int8_t>(2 * kCols);
  ASSERT_NE(input.get(), nullptr);
  input[kCols - 1] = 11;
  input[2 * kCols - 1] = 29;
  int8_t output[2] = {};
  ASSERT_NO_FATAL_FAILURE(Prepare(kInt8, {2, kCols}, input.get(), {2, 1}, output, {0, kCols - 1}, {2, kCols}));
  ASSERT_TRUE(kernel_.parallel_);
  ASSERT_EQ(kernel_.parallel_strategy_, StridedSliceCpuKernelMod::kOnOuter);
  ASSERT_TRUE(kernel_.Launch(inputs_, {}, outputs_));
  EXPECT_EQ(kernel_.CanRunParallel(inputs_), kernel_.slice_struct_.base_.thread_nr_ >= 2);
  EXPECT_EQ(output[0], 11);
  EXPECT_EQ(output[1], 29);
}

/// Feature: StridedSlice CPU kernel parallel split-axis offsets.
/// Description: Select rows [536870911:536870913, :] from a single float32 column.
/// Expectation: Separate split-axis tasks copy the sentinels on either side of INT32_MAX bytes.
TEST_F(StridedSliceCpuKernelTest, LargeParallelSplitAxisOffset) {
  constexpr size_t kRows = 536870913;
  auto input = MapInput<float>(kRows);
  ASSERT_NE(input.get(), nullptr);
  input[kRows - 2] = 3.5f;
  input[kRows - 1] = 7.5f;
  float output[2] = {};
  ASSERT_NO_FATAL_FAILURE(Prepare(kFloat32, {kRows, 1}, input.get(), {2, 1}, output, {kRows - 2, 0}, {kRows, 1}));
  ASSERT_TRUE(kernel_.parallel_);
  ASSERT_EQ(kernel_.parallel_strategy_, StridedSliceCpuKernelMod::kOnSplitAxis);
  ASSERT_TRUE(kernel_.Launch(inputs_, {}, outputs_));
  EXPECT_EQ(kernel_.CanRunParallel(inputs_), kernel_.slice_struct_.base_.thread_nr_ >= 2);
  EXPECT_EQ(output[0], 3.5f);
  EXPECT_EQ(output[1], 7.5f);
}
#endif
}  // namespace
}  // namespace kernel
}  // namespace mindspore
