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

#include "infer/ops_func_impl/unflatten.h"
#include <limits>
#include <memory>
#include <utility>
#include "ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore::ops {
namespace {
std::pair<int64_t, int64_t> UnflattenSizeProduct(const ShapeVector &sizes) {
  int64_t product = 1;
  int64_t infer_dim = -1;
  for (size_t i = 0; i < sizes.size(); ++i) {
    const auto size = sizes[i];
    if (size == -1) {
      if (infer_dim != -1) {
        MS_EXCEPTION(ValueError) << "For 'unflatten', only one dimension can be inferred.";
      }
      infer_dim = SizeToLong(i);
    } else if (size < 0) {
      MS_EXCEPTION(ValueError) << "For 'unflatten', sizes must be non-negative or -1, but got " << size;
    } else {
      if (size != 0 && product > std::numeric_limits<int64_t>::max() / size) {
        MS_EXCEPTION(ValueError) << "For 'unflatten', the product of sizes overflows int64.";
      }
      product *= size;
    }
  }
  return {product, infer_dim};
}
}  // namespace

ShapeVector UnflattenShape(const ShapeVector &input_shape, int64_t dim, const ShapeVector &sizes) {
  const auto rank = SizeToLong(input_shape.size());
  if (rank == 0) {
    MS_EXCEPTION(ValueError) << "For 'unflatten', the input tensor must have at least one dimension.";
  }
  if (dim < -rank || dim >= rank) {
    MS_EXCEPTION(IndexError) << "For 'unflatten', dim must be in [" << -rank << ", " << rank << "), but got " << dim;
  }
  dim = dim < 0 ? dim + rank : dim;
  if (sizes.empty()) {
    MS_EXCEPTION(ValueError) << "For 'unflatten', sizes must be non-empty.";
  }
  ShapeVector inferred = sizes;
  const auto [product, infer_dim] = UnflattenSizeProduct(sizes);
  const auto dim_size = input_shape[LongToSize(dim)];
  if (infer_dim != -1 && product == 0 && dim_size == 0) {
    MS_EXCEPTION(ValueError) << "For 'unflatten', the unspecified dimension size -1 can be any value and is ambiguous.";
  }
  if (dim_size >= 0) {
    if (infer_dim != -1 && product > 0 && dim_size % product == 0) {
      inferred[LongToSize(infer_dim)] = dim_size / product;
    } else if (product != dim_size || infer_dim != -1) {
      MS_EXCEPTION(ValueError) << "For 'unflatten', provided sizes " << sizes
                               << " don't multiply up to the size of dim " << dim << " (" << dim_size
                               << ") in the input tensor.";
    }
  }
  ShapeVector output(input_shape.begin(), input_shape.begin() + dim);
  output.insert(output.end(), inferred.begin(), inferred.end());
  output.insert(output.end(), input_shape.begin() + dim + 1, input_shape.end());
  return output;
}

BaseShapePtr UnflattenFuncImpl::InferShape(const PrimitivePtr &, const std::vector<AbstractBasePtr> &input_args) const {
  const auto &input_shape = input_args[kIndex0]->GetShape()->GetShapeVector();
  auto dim = GetScalarValue<int64_t>(input_args[kIndex1]->GetValue());
  auto sizes = GetArrayValue<int64_t>(input_args[kIndex2]);
  if (IsDynamicRank(input_shape) || !sizes.has_value() || sizes->HasUnknownValue()) {
    return std::make_shared<abstract::Shape>(ShapeVector{abstract::Shape::kShapeRankAny});
  }
  if (input_shape.empty() || sizes->size() == 0) {
    MS_EXCEPTION(ValueError) << "For 'unflatten', input must not be scalar and sizes must be non-empty.";
  }
  if (!dim.has_value()) {
    return std::make_shared<abstract::Shape>(
      ShapeVector(input_shape.size() + sizes->size() - 1, abstract::Shape::kShapeDimAny));
  }
  return std::make_shared<abstract::Shape>(UnflattenShape(input_shape, dim.value(), sizes->ToVector()));
}

TypePtr UnflattenFuncImpl::InferType(const PrimitivePtr &, const std::vector<AbstractBasePtr> &input_args) const {
  return input_args[kIndex0]->GetType()->Clone();
}
}  // namespace mindspore::ops
