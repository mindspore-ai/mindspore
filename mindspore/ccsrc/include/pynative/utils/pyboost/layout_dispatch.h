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

#ifndef MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_LAYOUT_DISPATCH_H_
#define MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_LAYOUT_DISPATCH_H_
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>
#include "ir/tensor.h"
#include "ir/value.h"
#include "include/utils/visible.h"

namespace mindspore::kernel::pyboost {
PYNATIVE_EXPORT tensor::TensorPtr MakeSparseZero(TypeId dtype, const ShapeVector &shape,
                                                 const tensor::SparseTensorMeta &meta, device::DeviceType device);
PYNATIVE_EXPORT bool HasSparseValue(const ValuePtr &value);
template <class... Nodes>
bool HasSparseNodeArgs(const Nodes &...nodes) {
  return ((HasSparseValue(nodes->Value()) || nodes->grad_meta() != nullptr) || ...);
}
PYNATIVE_EXPORT bool IsSparseTensorOp(const std::string &name);
PYNATIVE_EXPORT bool HasLayoutKernel(const std::string &name);
PYNATIVE_EXPORT tensor::TensorPtr RunLayoutOp(const std::string &name, device::DeviceType device,
                                              const ValuePtrList &args);

template <class T>
bool HasSparseArg(const T &);
template <class T>
ValuePtr LayoutArg(const T &);

inline bool HasSparseArg(const ValuePtr &value) { return HasSparseValue(value); }
template <class T>
bool HasSparseArg(const std::shared_ptr<T> &value) {
  if constexpr (std::is_base_of_v<Value, T>) return HasSparseValue(value);
  return false;
}
template <class T>
bool HasSparseArg(const std::optional<T> &value) {
  return value.has_value() && HasSparseArg(*value);
}
template <class T>
bool HasSparseArg(const std::vector<T> &value) {
  for (const auto &item : value)
    if (HasSparseArg(item)) return true;
  return false;
}
template <class T>
bool HasSparseArg(const T &) {
  return false;
}

template <class T>
ValuePtr LayoutArg(const std::shared_ptr<T> &value) {
  static_assert(std::is_base_of_v<Value, T>);
  return value == nullptr ? kNone : std::static_pointer_cast<Value>(value);
}
template <class T>
ValuePtr LayoutArg(const std::optional<T> &value) {
  return value.has_value() ? LayoutArg(*value) : kNone;
}
template <class T>
ValuePtr LayoutArg(const std::vector<T> &value) {
  ValuePtrList elements;
  for (const auto &item : value) elements.push_back(LayoutArg(item));
  return std::make_shared<ValueTuple>(elements);
}
template <class T>
ValuePtr LayoutArg(const T &value) {
  return MakeValue(value);
}

template <class... Args>
bool HasSparseArgs(const Args &...args) {
  return (HasSparseArg(args) || ...);
}

template <class Result, class... Args>
std::optional<Result> TryLayoutDispatch(const std::string &name, device::DeviceType device, const Args &...args) {
  // No boxing or plugin lookup on the dense fast path.
  if (!(HasSparseArg(args) || ...) && !IsSparseTensorOp(name)) return std::nullopt;
  if constexpr (std::is_same_v<Result, tensor::TensorPtr>) {
    return RunLayoutOp(name, device, {LayoutArg(args)...});
  } else {
    MS_EXCEPTION(TypeError) << name << " does not support sparse Tensor outputs with this schema.";
  }
}
template <class... Args>
void RejectSparseLayout(const char *name, const Args &...args) {
  if ((HasSparseArg(args) || ...)) {
    MS_EXCEPTION(TypeError) << name << " has no registered sparse Tensor layout implementation.";
  }
}
}  // namespace mindspore::kernel::pyboost
#endif  // MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_LAYOUT_DISPATCH_H_
