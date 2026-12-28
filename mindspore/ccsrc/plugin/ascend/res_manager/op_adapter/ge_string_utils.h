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
#ifndef MINDSPORE_CCSRC_PLUGIN_ASCEND_RES_MANAGER_OP_ADAPTER_GE_STRING_UTILS_H_
#define MINDSPORE_CCSRC_PLUGIN_ASCEND_RES_MANAGER_OP_ADAPTER_GE_STRING_UTILS_H_

#include <algorithm>
#include <limits>
#include <map>
#include <string>
#include <vector>
#include "graph/operator.h"

// GE's std::string entry points use the legacy libstdc++ ABI. Keep framework
// strings local and use the AscendString/const char * overloads on both ABIs.
namespace mindspore::ge_compat {
inline ge::AscendString ToGeString(const std::string &s) { return ge::AscendString(s.data(), s.size()); }

inline std::string ToString(const ge::AscendString &s) {
  return s.GetString() == nullptr ? std::string() : std::string(s.GetString(), s.GetLength());
}

inline std::map<ge::AscendString, ge::AscendString> Options(const std::map<std::string, std::string> &options) {
  std::map<ge::AscendString, ge::AscendString> result;
  for (const auto &[key, value] : options) {
    result.emplace(ToGeString(key), ToGeString(value));
  }
  return result;
}

template <typename T>
std::string GetName(const T &object) {
  ge::AscendString name;
  return object.GetName(name) == ge::GRAPH_SUCCESS ? ToString(name) : std::string();
}

inline std::string GetOpType(const ge::Operator &op) {
  ge::AscendString type;
  return op.GetOpType(type) == ge::GRAPH_SUCCESS ? ToString(type) : std::string();
}

// The attribute descriptors are shared by numeric, string and list-valued attributes.
template <typename T>
const T &Attr(const T &value) {
  return value;
}

inline ge::AscendString Attr(const std::string &value) { return ToGeString(value); }

inline std::vector<ge::AscendString> Attr(const std::vector<std::string> &values) {
  std::vector<ge::AscendString> result;
  result.reserve(values.size());
  for (const auto &s : values) {
    result.emplace_back(s.data(), s.size());
  }
  return result;
}

template <typename T>
ge::graphStatus GetAttr(const ge::Operator &op, const char *key, T &value) {
  return op.GetAttr(key, value);
}

inline ge::graphStatus GetAttr(const ge::Operator &op, const char *key, std::string &value) {
  ge::AscendString s;
  auto status = op.GetAttr(key, s);
  if (status == ge::GRAPH_SUCCESS) {
    value = ToString(s);
  }
  return status;
}

inline ge::graphStatus GetAttr(const ge::Operator &op, const char *key, std::vector<std::string> &values) {
  std::vector<ge::AscendString> strings;
  auto status = op.GetAttr(key, strings);
  if (status == ge::GRAPH_SUCCESS) {
    values.resize(strings.size());
    std::transform(strings.begin(), strings.end(), values.begin(), ToString);
  }
  return status;
}

inline ge::graphStatus SetStringData(ge::Tensor *tensor, const std::string &value) {
  if (value.find('\0') == std::string::npos) {
    return tensor->SetData(value.c_str());
  }
  // GE converts even the vector<AscendString> overload to NUL-terminated text.
  // Preserve embedded NULs with GE's DT_STRING header and byte buffer API.
  if (value.size() > static_cast<size_t>(std::numeric_limits<int64_t>::max()) - sizeof(ge::StringHead) - 1) {
    return ge::GRAPH_FAILED;
  }
  const ge::StringHead head{sizeof(ge::StringHead), static_cast<int64_t>(value.size())};
  std::vector<uint8_t> data(sizeof(head) + value.size() + 1);
  const auto *header = reinterpret_cast<const uint8_t *>(&head);
  std::copy_n(header, sizeof(head), data.begin());
  std::copy(value.begin(), value.end(), data.begin() + sizeof(head));
  return tensor->SetData(data.data(), data.size());
}
}  // namespace mindspore::ge_compat
#endif  // MINDSPORE_CCSRC_PLUGIN_ASCEND_RES_MANAGER_OP_ADAPTER_GE_STRING_UTILS_H_
