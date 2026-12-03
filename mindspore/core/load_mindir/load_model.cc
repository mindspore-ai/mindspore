/**
 * Copyright 2020-2025 Huawei Technologies Co., Ltd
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
#include "load_mindir/load_model.h"

#include <sys/stat.h>
#include <sys/types.h>
#include <cstring>
#include <string>
#include <memory>
#include <algorithm>
#include <cctype>
#include <fstream>
#include <iostream>
#include <stack>
#include <list>
#include <limits>
#include <set>
#include <utility>
#include <nlohmann/json.hpp>

#ifdef _WIN32
#include <windows.h>
#endif

#include "ir/core_ops_primitive.h"
#include "utils/crypto.h"
#include "utils/os.h"
#include "utils/file_utils.h"
#include "ir/functor.h"
#include "ir/map_tensor.h"
#include "ir/param_info.h"
#include "ir/quantization_param.h"
#include "ir/tensor.h"
#include "ir/tensor_new.h"
#include "ir/value.h"
#include "ir/dtype/ref.h"
#include "ops/op_def.h"
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "abstract/ops/primitive_infer_map.h"
#include "utils/hash_map.h"
#include "utils/log_adapter.h"
#include "utils/check_convert_utils.h"
#include "utils/ms_utils.h"
#include "utils/ms_utils_secure.h"
#include "abstract/abstract_function.h"
#include "load_mindir/infer_mindir.h"
#include "proto/mind_ir.pb.h"
#include "google/protobuf/io/zero_copy_stream_impl.h"
#include "utils/ms_context.h"
#include "utils/shape_utils.h"
#include "ops/scalar_graph_holder.h"
#include "ir/func_graph_flag.h"

using std::string;
using std::vector;

namespace mindspore {
namespace {
constexpr auto kReturnPrimNode = "_return_prim_node";
constexpr auto kReturnNode = "_return_node";
constexpr auto kKernelGraphTypeName = "KernelGraph";

constexpr char kCurrentMindIRVersion[] = "1.1";
constexpr char kLegacyMindIRVersion[] = "0.1.1";

static const int MAX_DIRECTORY_LENGTH = 1024;
static const int MAX_FILENAME_LENGTH = 128;
static const int MAX_OS_FILENAME_LENGTH = 255;
// Keep a malformed MindIR from amplifying a small protobuf into an excessive host allocation.
constexpr int kMaxMindIRTensorRank = 32;
constexpr size_t kMaxMindIRTensorBytes = 64ULL * 1024 * 1024 * 1024;
constexpr size_t kMaxMindIRModelBytes = 128ULL * 1024 * 1024 * 1024;
constexpr size_t kMaxMindIRAttributeDepth = 32;

// Count active container parsers together, including dictionary/sequence mutual recursion.
class AttributeDepthGuard {
 public:
  explicit AttributeDepthGuard(size_t &depth) : depth_(depth) {
    if (depth_ >= kMaxMindIRAttributeDepth) {
      MS_LOG(EXCEPTION) << "MindIR attribute nesting depth exceeds the limit " << kMaxMindIRAttributeDepth << ".";
    }
    ++depth_;
  }
  ~AttributeDepthGuard() { --depth_; }
  AttributeDepthGuard(const AttributeDepthGuard &) = delete;
  AttributeDepthGuard &operator=(const AttributeDepthGuard &) = delete;

 private:
  size_t &depth_;
};

inline std::string ErrnoToString(const int error_number) {
  std::ostringstream ret_info;
  ret_info << " Errno: " << error_number;
#if defined(__APPLE__)
  char err_info[MAX_FILENAME_LENGTH];
  (void)strerror_r(error_number, err_info, sizeof(err_info));
  ret_info << ", ErrInfo: " << err_info;
#elif defined(SYSTEM_ENV_POSIX)
  char err_info[MAX_FILENAME_LENGTH];
  char *ret = strerror_r(error_number, err_info, sizeof(err_info));
  if (ret != nullptr) {
    ret_info << ", ErrInfo: " << ret;
  }
#elif defined(SYSTEM_ENV_WINDOWS)
  char err_info[MAX_FILENAME_LENGTH];
  (void)strerror_s(err_info, sizeof(err_info), error_number);
  ret_info << ", ErrInfo: " << err_info;
#endif
  return ret_info.str();
}

static constexpr char kConstantValueNode[] = "Constant";
static constexpr char kQuantParam[] = "quant_param";
static constexpr char kGraphInputQuantParam[] = "graph_input_quant_param";

enum ParseForm : int {
  FORM_PARSE_TYPE = 0,
  FORM_PARSE_SCALAR = 1,
  FORM_PARSE_TENSOR = 2,
  FORM_PARSE_NONE = 3,
  FORM_PARSE_MONAD = 4,
  FORM_PARSE_SEQUENCE = 5,
  FORM_PARSE_UNDEFINE = 6,
};

static std::map<std::string, ParseForm> kParseTypeSwitchMap{
  {"type", FORM_PARSE_TYPE}, {"scalar", FORM_PARSE_SCALAR}, {"tensor", FORM_PARSE_TENSOR},
  {"none", FORM_PARSE_NONE}, {"Monad", FORM_PARSE_MONAD},   {"Sequence", FORM_PARSE_SEQUENCE}};

static mindspore::HashMap<int, TypeId> kDefaultValueSwitchMap{
  {mind_ir::TensorProto_DataType_BOOL, kNumberTypeBool},
  {mind_ir::TensorProto_DataType_INT8, kNumberTypeInt8},
  {mind_ir::TensorProto_DataType_INT16, kNumberTypeInt16},
  {mind_ir::TensorProto_DataType_INT32, kNumberTypeInt32},
  {mind_ir::TensorProto_DataType_INT64, kNumberTypeInt64},
  {mind_ir::TensorProto_DataType_UINT8, kNumberTypeUInt8},
  {mind_ir::TensorProto_DataType_UINT16, kNumberTypeUInt16},
  {mind_ir::TensorProto_DataType_UINT32, kNumberTypeUInt32},
  {mind_ir::TensorProto_DataType_UINT64, kNumberTypeUInt64},
  {mind_ir::TensorProto_DataType_FLOAT16, kNumberTypeFloat16},
  {mind_ir::TensorProto_DataType_BFLOAT16, kNumberTypeBFloat16},
  {mind_ir::TensorProto_DataType_QINT4X2, kNumberTypeInt4},
  {mind_ir::TensorProto_DataType_FLOAT, kNumberTypeFloat32},
  {mind_ir::TensorProto_DataType_FLOAT64, kNumberTypeFloat64},
  {mind_ir::TensorProto_DataType_DOUBLE, kNumberTypeFloat64},
  {mind_ir::TensorProto_DataType_STRING, kObjectTypeString},
  {mind_ir::TensorProto_DataType_COMPLEX64, kNumberTypeComplex64},
  {mind_ir::TensorProto_DataType_COMPLEX128, kNumberTypeComplex128}};

bool HasAmbiguousTensorData(const mind_ir::TensorProto &tensor_proto) {
  return tensor_proto.has_raw_data() && tensor_proto.has_external_data();
}

bool CalculateTensorBytes(TypeId type_id, const ShapeVector &shape, size_t *tensor_bytes) {
  MS_EXCEPTION_IF_NULL(tensor_bytes);
  const size_t item_size = abstract::TypeIdSize(type_id);
  if (item_size == 0) {
    MS_LOG(ERROR) << "Invalid item size 0 for MindIR TensorProto data type " << type_id << ".";
    return false;
  }

  const size_t max_elements = std::numeric_limits<size_t>::max() / item_size;
  size_t element_count = 1;
  for (const auto dim : shape) {
    if (dim == 0) {
      *tensor_bytes = 0;
      return true;
    }
    const size_t dim_size = static_cast<size_t>(dim);
    if (element_count > max_elements / dim_size) {
      MS_LOG(ERROR) << "MindIR TensorProto shape (" << ShapeVectorToString(shape)
                    << ") exceeds the maximum representable tensor size.";
      return false;
    }
    element_count *= dim_size;
  }
  *tensor_bytes = element_count * item_size;
  return true;
}

bool ValidateUncompressedTensorDataSize(TypeId type_id, size_t serialized_data_size, size_t tensor_bytes) {
  if (serialized_data_size == tensor_bytes) {
    return true;
  }
  if (type_id == kObjectTypeString) {
    MS_LOG(ERROR) << "MindIR STRING Tensor data layout cannot be inferred from shape: expected " << tensor_bytes
                  << " bytes but got " << serialized_data_size << ".";
    return false;
  }
  MS_LOG(ERROR) << "MindIR TensorProto data length " << serialized_data_size
                << " does not match the byte size inferred from shape and data_type: " << tensor_bytes << ".";
  return false;
}

bool ParseAndValidateTensorProto(const mind_ir::TensorProto &tensor_proto, ShapeVector *shape, TypeId *type_id,
                                 size_t *serialized_data_size, size_t *tensor_bytes) {
  MS_EXCEPTION_IF_NULL(shape);
  MS_EXCEPTION_IF_NULL(type_id);
  MS_EXCEPTION_IF_NULL(serialized_data_size);
  MS_EXCEPTION_IF_NULL(tensor_bytes);
  if (!tensor_proto.has_data_type()) {
    MS_LOG(ERROR) << "MindIR TensorProto has no data_type.";
    return false;
  }
  const auto type_iter = kDefaultValueSwitchMap.find(tensor_proto.data_type());
  if (type_iter == kDefaultValueSwitchMap.end()) {
    MS_LOG(ERROR) << "Unsupported MindIR TensorProto data_type: " << tensor_proto.data_type() << ".";
    return false;
  }
  if (tensor_proto.dims_size() > kMaxMindIRTensorRank) {
    MS_LOG(ERROR) << "MindIR TensorProto rank " << tensor_proto.dims_size() << " exceeds the limit "
                  << kMaxMindIRTensorRank << ".";
    return false;
  }

  shape->clear();
  shape->reserve(LongToSize(tensor_proto.dims_size()));
  for (int i = 0; i < tensor_proto.dims_size(); ++i) {
    const int64_t dim = tensor_proto.dims(i);
    // Do not clamp dims to INT32_MAX: some converted MindIR models contain larger legal dims.
    // Oversized allocations are still rejected by CalculateTensorBytes, length consistency checks,
    // and ReserveTensorMemory (kMaxMindIRTensorBytes / kMaxMindIRModelBytes).
    if (dim < 0) {
      MS_LOG(ERROR) << "Invalid negative MindIR TensorProto dimension " << dim << " at index " << i << ".";
      return false;
    }
    shape->push_back(dim);
  }

  *type_id = type_iter->second;
  if (!CalculateTensorBytes(*type_id, *shape, tensor_bytes)) {
    return false;
  }

  const bool compressed = tensor_proto.has_compression_type() &&
                          tensor_proto.compression_type() != mind_ir::TensorProto_CompressionType_NO_COMPRESSION;
  if (HasAmbiguousTensorData(tensor_proto)) {
    MS_LOG(ERROR) << "MindIR TensorProto cannot contain both raw_data and external_data.";
    return false;
  }
  if (tensor_proto.has_raw_data()) {
    *serialized_data_size = tensor_proto.raw_data().size();
  } else if (tensor_proto.has_external_data()) {
    const int64_t length = tensor_proto.external_data().length();
    if (length < 0 || static_cast<uint64_t>(length) > std::numeric_limits<size_t>::max()) {
      MS_LOG(ERROR) << "Invalid MindIR external data length " << length << ".";
      return false;
    }
    *serialized_data_size = static_cast<size_t>(length);
  } else {
    *serialized_data_size = 0;
  }

  if (!compressed && (tensor_proto.has_raw_data() || tensor_proto.has_external_data()) &&
      !ValidateUncompressedTensorDataSize(*type_id, *serialized_data_size, *tensor_bytes)) {
    return false;
  }
  return true;
}

// Destination capacity for memcpy/read. DataNBytes() is logical shape × dtype (or
// numel when a compressed tensor's CPU buffer reports Int8 itemsize) and is not the
// allocated compression_data_size. DeviceAddress::GetSize() is the real buffer.
size_t GetTensorBufferNBytes(const tensor::TensorPtr &tensor_info) {
  MS_EXCEPTION_IF_NULL(tensor_info);
  const auto &device_address = tensor_info->device_address();
  if (device_address != nullptr) {
    return device_address->GetSize();
  }
  return tensor_info->DataNBytes();
}

bool CheckLengthFitsTensorBuffer(size_t length, size_t dest_nbytes) {
  if (length > dest_nbytes) {
    MS_LOG(ERROR) << "Tensor data length " << length << " exceeds tensor buffer size " << dest_nbytes << ".";
    return false;
  }
  return true;
}

template <typename T, typename P>
std::shared_ptr<T> ParserAttr(const std::string &str, const mindspore::HashMap<string, P> &kv) {
  std::stack<std::string> rules;
  std::stack<P> value;
  size_t count = 0;
  for (size_t i = 0; i < str.length(); i++) {
    if (str[i] == '[') {
      rules.push(std::string("["));
    } else if (str[i] == ']') {
      // rules
      std::vector<P> vec;
      while (!rules.empty() && rules.top() != "[") {
        rules.pop();
        vec.push_back(value.top());
        value.pop();
      }
      if (!rules.empty()) {
        // pop "["
        rules.pop();
      }
      // make tuple for names
      std::string res = "dummy";
      // make tuple for values
      reverse(vec.begin(), vec.end());
      auto vt = std::make_shared<T>(vec);
      if (rules.empty() && value.empty()) {
        return vt;
      }
      rules.push(res);
      value.push(vt);
    } else if (str[i] == ',') {
      continue;
    } else {
      count++;
      if (str[i + 1] == '[' || str[i + 1] == ']' || str[i + 1] == ',') {
        auto value_name = str.substr((i - count) + 1, count);
        if (kv.find(value_name) == kv.end()) {
          MS_LOG(ERROR) << "Node's attributes and shape do not match.";
          return nullptr;
        }
        value.push(kv.at(value_name));
        rules.push(value_name);
        count = 0;
      }
    }
  }
  return {};
}

template <typename T>
std::shared_ptr<T> ParserScalarAttrValue(const std::string &attr_name, const mindspore::HashMap<string, ValuePtr> &kv) {
  std::string str = attr_name;
  auto replace = [&str](const string &orgStr, const string &newStr) {
    std::string::size_type pos;
    while ((pos = str.find(orgStr)) != std::string::npos) {
      (void)str.replace(pos, orgStr.length(), newStr);
    }
    return str;
  };
  // remove "scalar:"
  str = replace("scalar:", "");
  // remove "Tuple"
  str = replace("Tuple", "");
  // remove "List"
  str = replace("List", "");
  auto result = ParserAttr<T, ValuePtr>(str, kv);
  return result;
}

std::shared_ptr<abstract::AbstractTuple> ParserAttrShape(
  const std::string &attr_name, const mindspore::HashMap<string, abstract::AbstractBasePtr> &kv) {
  std::string str = attr_name;
  auto replace = [&str](const string &orgStr, const string &newStr) {
    std::string::size_type pos;
    while ((pos = str.find(orgStr)) != std::string::npos) {
      (void)str.replace(pos, orgStr.length(), newStr);
    }
    return str;
  };
  // remove "scalar:"
  str = replace("shape:", "");
  // remove "Tuple"
  str = replace("Tuple", "");
  // remove "List"
  str = replace("List", "");

  auto result = ParserAttr<abstract::AbstractTuple, abstract::AbstractBasePtr>(str, kv);
  return result;
}

std::string ParseParameterName(const string &name) {
  string delimiter = ":";
  size_t pos;
  if ((pos = name.find(delimiter)) != string::npos) {
    return name.substr(pos + 1, string::npos - (pos + 1));
  }
  return name;
}

std::string ParseCNodeName(const string &name) {
  string delimiter = ":";
  size_t pos = name.find(delimiter);
  size_t end_pos = name.find_last_of(delimiter);
  if (pos != string::npos && end_pos != string::npos && pos != end_pos) {
    return name.substr(pos + 1, end_pos - (pos + 1));
  }
  return name;
}

#define PARSE_MINDIR_ATTR_IN_INT_FORM(type, valuetype)                                                    \
  ValuePtr ParseAttrInScalar_##type##_##valuetype(const mind_ir::AttributeProto &attr_proto, int index) { \
    if (attr_proto.ints_size() > index) {                                                                 \
      auto value = static_cast<valuetype>(attr_proto.ints(index));                                        \
      return MakeValue<valuetype>(value);                                                                 \
    }                                                                                                     \
    MS_LOG(INTERNAL_EXCEPTION) << "Parse MindIR attr failed.";                                            \
  }                                                                                                       \
  ValuePtr ParseAttrInSingleScalar_##type##_##valuetype(const mind_ir::AttributeProto &attr_proto) {      \
    if (attr_proto.has_i()) {                                                                             \
      auto value = static_cast<valuetype>(attr_proto.i());                                                \
      return MakeValue<valuetype>(value);                                                                 \
    }                                                                                                     \
    MS_LOG(INTERNAL_EXCEPTION) << "Parse MindIR attr failed.";                                            \
  }

#define PARSE_MINDIR_ATTR_IN_SCALAR_FORM(type, valuetype)                                                 \
  ValuePtr ParseAttrInScalar_##type##_##valuetype(const mind_ir::AttributeProto &attr_proto, int index) { \
    if (attr_proto.type##s_size() > index) {                                                              \
      auto value = static_cast<valuetype>(attr_proto.type##s(index));                                     \
      return MakeValue<valuetype>(value);                                                                 \
    }                                                                                                     \
    MS_LOG(INTERNAL_EXCEPTION) << "Parse MindIR attr failed.";                                            \
  }

PARSE_MINDIR_ATTR_IN_INT_FORM(int8_t, int8_t)

PARSE_MINDIR_ATTR_IN_INT_FORM(int16_t, int16_t)

PARSE_MINDIR_ATTR_IN_INT_FORM(int32_t, int32_t)

PARSE_MINDIR_ATTR_IN_INT_FORM(int64_t, int64_t)

PARSE_MINDIR_ATTR_IN_INT_FORM(uint8_t, uint8_t)

PARSE_MINDIR_ATTR_IN_INT_FORM(uint16_t, uint16_t)

PARSE_MINDIR_ATTR_IN_INT_FORM(uint32_t, uint32_t)

PARSE_MINDIR_ATTR_IN_INT_FORM(uint64_t, uint64_t)

PARSE_MINDIR_ATTR_IN_INT_FORM(int32_t, bool)

PARSE_MINDIR_ATTR_IN_SCALAR_FORM(double, double)

PARSE_MINDIR_ATTR_IN_SCALAR_FORM(float, float)

PARSE_MINDIR_ATTR_IN_SCALAR_FORM(string, string)

ValuePtr ParseAttrInSingleScalar_string_string(const mind_ir::AttributeProto &attr_proto) {
  auto value = static_cast<string>(attr_proto.s());
  return MakeValue<string>(value);
}

ValuePtr ParseAttrInSingleScalar_float_float(const mind_ir::AttributeProto &attr_proto) {
  auto value = static_cast<float>(attr_proto.f());
  return MakeValue<float>(value);
}

ValuePtr ParseAttrInSingleScalar_double_double(const mind_ir::AttributeProto &attr_proto) {
  auto value = static_cast<double>(attr_proto.d());
  return MakeValue<double>(value);
}

ValuePtr ParseAttrInSingleScalar_float_float16(const mind_ir::AttributeProto &attr_proto) {
  auto value = static_cast<float>(attr_proto.f());
  return std::make_shared<FP16Imm>(float16(value));
}

ValuePtr ParseAttrInSingleScalar_float_bfloat16(const mind_ir::AttributeProto &attr_proto) {
  auto value = static_cast<float>(attr_proto.f());
  return std::make_shared<BF16Imm>(bfloat16(value));
}

ParseForm GetParseFormType(const std::string &ref_attr_name) {
  for (const auto &iter : kParseTypeSwitchMap) {
    if (ref_attr_name.find(iter.first) == 0) {
      return iter.second;
    }
  }
  return FORM_PARSE_UNDEFINE;
}

template <typename T>
AnfNodePtr NewValueNodeWithAbstract(const T &value) {
  auto node = NewValueNode(value);
  node->set_abstract(value->ToAbstract());
  return node;
}

FuncGraphPtr FindGraphByName(const std::vector<FuncGraphPtr> &graphs, const std::string &name) {
  auto iter = std::find_if(graphs.begin(), graphs.end(), [&name](const auto &g) { return g->ToString() == name; });
  if (iter != graphs.end()) {
    return *iter;
  }
  return nullptr;
}

bool CheckModelConfigureInfo(const mind_ir::ModelProto &model_proto) {
  if (!model_proto.has_producer_name()) {
    MS_LOG(ERROR) << "Parse model producer name from pb file failed!";
    return false;
  }
  const auto &producer_name = model_proto.producer_name();
  MS_LOG(INFO) << "Producer name: " << producer_name;

  if (!model_proto.has_model_version()) {
    MS_LOG(ERROR) << "Parse model producer version from pb file failed!";
    return false;
  }
  const auto &model_version = model_proto.model_version();
  MS_LOG(INFO) << "Producer version: " << model_version;

  int64_t mind_ir_version = 0;
  if (model_proto.has_mind_ir_version()) {
    mind_ir_version = model_proto.mind_ir_version();
  }
  if (!mind_ir::Version_IsValid(mind_ir_version)) {
    MS_LOG(EXCEPTION) << "This software can only support the maximum mind ir version: " << mind_ir::Version_MAX
                      << ", please install the latest version to support the mind ir version: " << mind_ir_version;
  }
  if (model_proto.has_little_endian()) {
    if (model_proto.little_endian() != common::IsLittleByteOrder()) {
      MS_LOG(ERROR) << "The byte order of export MindIr device and load MindIr device is not same!";
      return false;
    }
  }
  return true;
}
}  // namespace

namespace {
constexpr size_t kVarDirMaxDepth = 10;

bool IsPathSeparator(char c) { return c == '/' || c == '\\'; }

bool IsSymlink(const std::string &path) {
#ifdef _WIN32
  DWORD attrs = GetFileAttributesA(path.c_str());
  if (attrs == INVALID_FILE_ATTRIBUTES) {
    return false;
  }
  return (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
#else
  struct stat st;
  if (lstat(path.c_str(), &st) != 0) {
    return false;
  }
  return S_ISLNK(st.st_mode) != 0;
#endif
}

// Check whether canonical path `child` is located inside canonical directory `parent`.
// On Windows the comparison is case-insensitive and both '/' and '\\' are treated as separators.
bool IsPathContained(const std::string &parent, const std::string &child) {
  if (parent.empty() || child.empty() || child.size() < parent.size()) {
    return false;
  }
#ifdef _WIN32
  for (size_t i = 0; i < parent.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(parent[i])) != std::tolower(static_cast<unsigned char>(child[i]))) {
      return false;
    }
  }
#else
  if (child.compare(0, parent.size(), parent) != 0) {
    return false;
  }
#endif
  if (child.size() == parent.size()) {
    return true;
  }
  return IsPathSeparator(parent.back()) || IsPathSeparator(child[parent.size()]);
}

// Directory entry classification, determined with a single no-follow stat so that the
// symlink check and the type check cannot be bypassed by a TOCTOU race.
enum class DirEntryType { kError, kSymlink, kDir, kFile, kOther };

DirEntryType GetDirEntryType(const std::string &path) {
#ifdef _WIN32
  DWORD attrs = GetFileAttributesA(path.c_str());
  if (attrs == INVALID_FILE_ATTRIBUTES) {
    return DirEntryType::kError;
  }
  if ((attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
    return DirEntryType::kSymlink;
  }
  if ((attrs & FILE_ATTRIBUTE_DIRECTORY) != 0) {
    return DirEntryType::kDir;
  }
  return DirEntryType::kFile;
#else
  struct stat st;
  if (lstat(path.c_str(), &st) != 0) {
    return DirEntryType::kError;
  }
  if (S_ISLNK(st.st_mode)) {
    return DirEntryType::kSymlink;
  }
  if (S_ISDIR(st.st_mode)) {
    return DirEntryType::kDir;
  }
  if (S_ISREG(st.st_mode)) {
    return DirEntryType::kFile;
  }
  return DirEntryType::kOther;
#endif
}

// A TENSORS-type AttributeProto must carry at least one tensor.
bool CheckAttrHasTensor(const mind_ir::AttributeProto &attr_proto) {
  if (attr_proto.tensors_size() > 0) {
    return true;
  }
  MS_LOG(ERROR) << "Attr '" << attr_proto.name() << "' is of TENSORS type but contains no tensor.";
  return false;
}

class MSANFModelParser {
 public:
  MSANFModelParser() = default;
  ~MSANFModelParser() = default;

  static void LoadTensorMapClear();
  FuncGraphPtr Parse(const mind_ir::ModelProto &model_proto, const std::map<std::string, ValuePtr> &weights = {},
                     mindspore::HashMap<std::string, AnfNodePtr> *name_to_node = nullptr);
  bool Parse(const mind_ir::ModelProto &model_proto, const std::vector<FuncGraphPtr> &graphs,
             mindspore::HashMap<std::string, AnfNodePtr> *name_to_node = nullptr);
  const LayoutMap ParseLayout(const mind_ir::ModelProto &model_proto);

  void SetLite() { is_lite_ = true; }
  bool IsLite() const { return is_lite_; }
  void SetMindIRPath(const std::string &file_path) { mindir_path_ = file_path; }
  void SetExternalWeightBuffer(const void *weight_buffer, const size_t weight_size) {
    weight_buffer_ = std::make_pair(weight_buffer, weight_size);
  }
  void SetMindIRDecKey(const unsigned char *dec_key) { mindir_dec_key_ = dec_key; }
  void SetMindIRKeySize(size_t size) { mindir_key_size_ = size; }
  void SetMindIRDecMode(const std::string &dec_mode) { mindir_dec_mode_ = dec_mode; }
  void SetMindIRDecParallelNum(size_t num_parallel) { mindir_dec_num_parallel_ = num_parallel; }

 private:
  void TrytoBuildCNodeAbstract();
  void BuildCNodeAbstract(const AnfNodePtr &node, const mind_ir::AttributeProto *proto);
  bool BuildPrimitiveNode(const mind_ir::PrimitiveProto &primitive_proto);
  bool BuildPrimitiveNodeFromProto(const mind_ir::ModelProto &model_proto);
  bool BuildValueNodes(const mind_ir::ModelProto &model_proto);
  abstract::AbstractBasePtr BuildAbstractFunction(const mind_ir::AttributeProto &attr_proto);
  void CorrectFuncGraph(const FuncGraphPtr &root);
  bool BuildFuncGraph(const FuncGraphPtr &outputFuncGraph, const mind_ir::GraphProto &importProto);
  bool BuildAttrForFuncGraph(const FuncGraphPtr &outputFuncGraph, const mind_ir::GraphProto &importProto);
  bool BuildAttrForCNode(const CNodePtr &cnode, const mind_ir::NodeProto &node_proto);
  ValuePtr GetValueFromAttributeProto(const mind_ir::AttributeProto &attr_proto);
  bool ImportParametersForGraph(const FuncGraphPtr &outputFuncGraph, const mind_ir::GraphProto &importProto);
  bool ImportMapParametersForGraph(const FuncGraphPtr &outputFuncGraph, const mind_ir::GraphProto &importProto);
  bool ImportNodesForGraph(const FuncGraphPtr &outputFuncGraph, const mind_ir::GraphProto &importProto);
  bool BuildParameterForFuncGraph(const ParameterPtr &node, const mind_ir::TensorProto &parameter_proto);
  bool BuildMapParameterFromMapTensorProto(const ParameterPtr &node,
                                           const mind_ir::MapTensorProto &map_parameter_proto);
  abstract::AbstractMapTensorPtr BuildAbstractMapTensorFromAttrProto(const mind_ir::AttributeProto &attr_proto);
  abstract::AbstractCOOTensorPtr BuildAbstractCOOTensorFromAttrProto(const mind_ir::AttributeProto &attr_proto);
  abstract::AbstractCSRTensorPtr BuildAbstractCSRTensorFromAttrProto(const mind_ir::AttributeProto &attr_proto);
  abstract::AbstractSequencePtr BuildAbstractSequence(const mind_ir::AttributeProto &attr_proto);
  abstract::AbstractScalarPtr BuildAbstractScalar(const mind_ir::AttributeProto &attr_proto) const;
  bool SetValueForTopGraphParameter(const FuncGraphPtr &topGraph, const std::map<std::string, ValuePtr> &weights);
  bool ValidateExternalDataSource(const mind_ir::TensorProto &tensor_proto);
  bool GetTensorDataFromExternal(const mind_ir::TensorProto &tensor_proto, const tensor::TensorPtr &tensor_info);
  bool GetTensorDataFromEncryptedFile(const mind_ir::TensorProto &tensor_proto, const std::string &file,
                                      const tensor::TensorPtr &tensor_info);
  bool GetTensorDataFromUnencryptedFile(const mind_ir::TensorProto &tensor_proto, const std::string &file,
                                        const tensor::TensorPtr &tensor_info);
  bool CopyExternalDataToTensor(int64_t offset, int64_t length, const unsigned char *data, size_t buffer_size,
                                const tensor::TensorPtr &tensor_info);
  bool ReserveTensorMemory(size_t tensor_bytes);
  bool BuildInputForFuncGraph(const ParameterPtr &node, const mind_ir::ValueInfoProto &value_proto);
  abstract::AbstractTensorPtr GetAbsTensorFromTensorProto(const mind_ir::TensorProto &tensor_proto);
  CNodePtr BuildCNodeForFuncGraph(const FuncGraphPtr &outputFuncGraph, const mind_ir::NodeProto &node_proto);
  bool BuildReturnForFuncGraph(const FuncGraphPtr &outputFuncGraph, const mind_ir::GraphProto &importProto);
  bool GetAttrValueForCNode(const PrimitivePtr &prim, const mind_ir::AttributeProto &attr_proto);
  bool SetPrimitiveAttrWithType(const PrimitivePtr &prim, const mind_ir::AttributeProto &attr_proto);
  bool ObtainCNodeAttrInTypeForm(const PrimitivePtr &prim, const mind_ir::AttributeProto &attr_proto);
  void ObtainCNodeAttrInScalarForm(const mind_ir::AttributeProto &attr_proto,
                                   mindspore::HashMap<std::string, ValuePtr> *multi_value_map);
  ValuePtr ParseAttrInScalarForm(const mind_ir::AttributeProto &attr_proto, int index);
  ValuePtr ObtainCNodeAttrInSingleScalarForm(const mind_ir::AttributeProto &attr_proto);
  bool ObtainCNodeAttrInTensorForm(const PrimitivePtr &prim, const mind_ir::AttributeProto &attr_proto);
  bool BuildValueNodeForFuncGraph(const mind_ir::NodeProto &node_proto);
  ValuePtr BuildValueFromAttributeProto(const mind_ir::AttributeProto &attr_proto);
  AnfNodePtr BuildOperatorNode(const mind_ir::NodeProto &node_proto);
  bool SetEmptyTensorProtoCNodeAbstract(const AnfNodePtr &node_ptr);
  void SetCNodeAbstract(const mind_ir::AttributeProto &attr_proto, const CNodePtr &cnode_ptr);
  bool SetNodeAbstractFromAttrProto(const mind_ir::AttributeProto &attr_proto, const AnfNodePtr &node_ptr);
  abstract::AbstractBasePtr GetNodeAbstractFromAttrProtoWithType(const mind_ir::AttributeProto &attr_proto);
  bool SetCNodePrimAttrAndAbstract(const mind_ir::NodeProto &node_proto, const CNodePtr &cnode_ptr);
  bool ObtainValueNodeInTensorForm(const string &value_node_name, const mind_ir::TensorProto &attr_tensor);
  bool ObtainValueNodeInTupleTensorForm(const string &value_node_name, const mind_ir::AttributeProto &attr_proto);
  bool GetAttrValueForValueNode(const std::string &value_node_name, const mind_ir::AttributeProto &attr_proto);
  bool GetAttrValueForValueNodeWithType(const std::string &value_node_name, const mind_ir::AttributeProto &attr_proto);
  bool ObtainValueNodeInTypeForm(const string &value_node_name, const mind_ir::TensorProto &attr_tensor);
  bool ObtainValueNodeInNoneForm(const std::string &value_node_name);
  bool ObtainValueNodeInMonadForm(const std::string &value_node_name, const mind_ir::AttributeProto &attr_proto);
  ValuePtr ObtainValueInSequenceForm(const mind_ir::AttributeProto &attr_proto);
  ValuePtr ObtainValueInDictionaryForm(const mind_ir::AttributeProto &attr_proto);
  std::vector<std::shared_ptr<mindspore::QuantizationParam>> GenerateQuantizationParam(
    const mind_ir::TensorProto &attr_tensor);
  ValuePtr GenerateFunctorValue(const mind_ir::FunctorProto &functor_proto);
  FuncGraphPtr GenerateFuncGraphValue(const mind_ir::GraphProto &graph_proto);
  ValuePtr GenerateScalarGraphHolderValue(const mind_ir::ScalarGraphHolderProto &graph_holder_proto);
  bool little_endian() const { return little_endian_; }
  mindspore::HashMap<std::string, abstract::AbstractBasePtr> GetAbstractForNode(
    const mind_ir::AttributeProto &attr_proto);
  AnfNodePtr GetAnfNode(const std::string &node_name);
  tensor::TensorPtr GenerateTensorPtrFromTensorProto(const mind_ir::TensorProto &attr_tensor);
  ValuePtr GenerateTensorValue(const mind_ir::TensorProto &tensor_proto);

  static tensor::TensorPtr GetIncTensor(const std::string &tensor_name);
  static void SetIncTensor(const std::string &tensor_name, const tensor::TensorPtr &tensor);
  bool BuildParamsAndAttrs(const FuncGraphPtr &graph, const mind_ir::GraphProto &proto);

  FuncGraphPtr top_graph_ = nullptr;
  bool is_lite_ = false;
  bool cyclic_graph_attribute_ = false;
  bool abstract_valid_ = false;
  mindspore::HashMap<std::string, AnfNodePtr> anfnode_build_map_;
  // Cache only within this parser; a null entry denotes a graph still being built.
  std::unordered_map<std::string, FuncGraphPtr> attribute_graphs_;
  std::string mindir_path_;
  std::pair<const void *, size_t> weight_buffer_{nullptr, 0};
  const unsigned char *mindir_dec_key_{nullptr};
  size_t mindir_key_size_{0};
  std::string mindir_dec_mode_;
  size_t mindir_dec_num_parallel_{0};
  bool little_endian_ = common::IsLittleByteOrder();
  std::map<std::string, std::pair<std::unique_ptr<Byte[]>, size_t>> tenor_data_;
  size_t planned_tensor_bytes_{0};
  size_t attribute_depth_{0};
  bool is_kernel_graph_{false};
  std::list<std::pair<const AnfNodePtr, const mind_ir::AttributeProto *>> node_abstract_protos_;
};

ValuePtr MSANFModelParser::GenerateTensorValue(const mind_ir::TensorProto &tensor_proto) {
  if (tensor_proto.has_raw_data()) {
    // For real tensor.
    tensor::TensorPtr tensor_info = GenerateTensorPtrFromTensorProto(tensor_proto);
    if (tensor_info == nullptr) {
      MS_LOG(ERROR) << "Failed to get the tensor for ValueNode.";
      return nullptr;
    }
    return tensor_info;
  } else if (tensor_proto.name() == kGraphInputQuantParam) {
    auto quantization_param_vector = GenerateQuantizationParam(tensor_proto);
    if (!quantization_param_vector.empty()) {
      return quantization_param_vector[0];
    }
  } else {
    // For data type.
    const int attr_tensor_type = tensor_proto.data_type();
    auto iter = kDefaultValueSwitchMap.find(attr_tensor_type);
    if (iter == kDefaultValueSwitchMap.end()) {
      MS_LOG(ERROR) << "Obtain ValueNode attr in type-form has not support input type: " << attr_tensor_type;
      return nullptr;
    }
    return TypeIdToType(iter->second);
  }
  MS_LOG(ERROR) << "Failed to get the tensor for value.";
  return nullptr;
}

ValuePtr MSANFModelParser::GetValueFromAttributeProto(const mind_ir::AttributeProto &attr_proto) {
  auto attr_name = attr_proto.name();
  switch (attr_proto.type()) {
    case mind_ir::AttributeProto_AttributeType_TENSORS: {
      if (!CheckAttrHasTensor(attr_proto)) {
        return nullptr;
      }
      mind_ir::TensorProto tensor_proto = attr_proto.tensors(0);
      return GenerateTensorValue(tensor_proto);
    }
    case mind_ir::AttributeProto_AttributeType_NONE: {
      return kNone;
    }
    case mind_ir::AttributeProto_AttributeType_TUPLE:
    case mind_ir::AttributeProto_AttributeType_LIST: {
      auto sequence_value = ObtainValueInSequenceForm(attr_proto);
      if (sequence_value == nullptr) {
        MS_LOG(ERROR) << "Failed to get sequence value for " << attr_name;
        return nullptr;
      }
      return sequence_value;
    }
    case mind_ir::AttributeProto_AttributeType_DICT: {
      auto dict_value = ObtainValueInDictionaryForm(attr_proto);
      if (dict_value == nullptr) {
        MS_LOG(ERROR) << "Failed to get dictionary value for " << attr_name;
        return nullptr;
      }
      return dict_value;
    }
    case mind_ir::AttributeProto_AttributeType_FUNCTOR: {
      auto functor_value = GenerateFunctorValue(attr_proto.functor());
      if (functor_value == nullptr) {
        MS_LOG(ERROR) << "Failed to get functor value for " << attr_name;
        return nullptr;
      }
      return functor_value;
    }
    case mind_ir::AttributeProto_AttributeType_GRAPH: {
      auto graph_value = GenerateFuncGraphValue(attr_proto.g());
      if (graph_value == nullptr) {
        MS_LOG(ERROR) << "Failed to get graph value for " << attr_name;
        return nullptr;
      }
      return graph_value;
    }
    case mind_ir::AttributeProto_AttributeType_SCALAR_GRAPH_HOLDER: {
      return GenerateScalarGraphHolderValue(attr_proto.graph_holder());
    }
    default: {
      ValuePtr value = ObtainCNodeAttrInSingleScalarForm(attr_proto);
      if (value == nullptr) {
        MS_LOG(ERROR) << "Can not get the value for attr: " << attr_name;
        return nullptr;
      }
      return value;
    }
  }
}

FuncGraphPtr MSANFModelParser::GenerateFuncGraphValue(const mind_ir::GraphProto &graph_proto) {
  auto it = attribute_graphs_.find(graph_proto.name());
  if (it != attribute_graphs_.end()) {
    if (it->second == nullptr) {
      cyclic_graph_attribute_ = true;
      MS_LOG(ERROR) << "Cyclic graph attribute reference: " << graph_proto.name();
    }
    return it->second;
  }
  auto graph = std::make_shared<FuncGraph>();
  attribute_graphs_[graph_proto.name()] = nullptr;
  if (!BuildFuncGraph(graph, graph_proto)) {
    MS_LOG(ERROR) << "Failed to build funcgraph for " << graph_proto.name();
    // Preserve legacy attribute-graph loading semantics. Scope the cache to
    // this parser without making incomplete hook graphs a cache miss.
    // A cycle must still fail: returning an active graph can retain owning cycles.
    if (cyclic_graph_attribute_) {
      attribute_graphs_.erase(graph_proto.name());
      return nullptr;
    }
  }
  attribute_graphs_[graph_proto.name()] = graph;
  return graph;
}

ValuePtr MSANFModelParser::GenerateFunctorValue(const mind_ir::FunctorProto &functor_proto) {
  auto name = functor_proto.name();
  auto type = functor_proto.type();
  if (type == mind_ir::FunctorProto_FunctorType_SHAPE_CALC_FUNCTOR) {
    auto creator = FunctorRegistry::Instance().GetCreator(name);
    if (creator == nullptr) {
      MS_LOG(ERROR) << "Cannot find the functor creator: " << name;
      return nullptr;
    }
    auto functor = creator();
    if (functor_proto.values_size() == 0) {
      MS_LOG(ERROR) << "Functor '" << name << "' has no value.";
      return nullptr;
    }
    auto values = GetValueFromAttributeProto(functor_proto.values(0));
    functor->FromValue(values);
    return functor;
  }
  MS_LOG(INFO) << "Unknown functor type: " << type;
  return kValueAny;
}

ValuePtr MSANFModelParser::GenerateScalarGraphHolderValue(const mind_ir::ScalarGraphHolderProto &graph_holder_proto) {
  auto scalar_graph_holder = std::make_shared<ops::ScalarGraphHolder>();
  std::vector<size_t> input_shape_index;
  for (int i = 0; i < graph_holder_proto.input_shape_index_size(); ++i) {
    (void)input_shape_index.emplace_back(graph_holder_proto.input_shape_index(i));
  }
  scalar_graph_holder->SetShapeIndex(input_shape_index);

  std::vector<std::shared_ptr<ops::ScalarNode>> scalar_nodes;
  for (int i = 0; i < graph_holder_proto.scalar_node_size(); ++i) {
    const mind_ir::ScalarNodeProto &scalar_node_proto = graph_holder_proto.scalar_node(i);
    auto scalar_op_type = static_cast<ops::ScalarOpType>(scalar_node_proto.scalar_op_type());
    std::vector<int64_t> input_index;
    for (int idx = 0; idx < scalar_node_proto.in_index_size(); ++idx) {
      (void)input_index.emplace_back(scalar_node_proto.in_index(idx));
    }
    std::vector<int64_t> value;
    for (int idx = 0; idx < scalar_node_proto.value_size(); ++idx) {
      (void)value.emplace_back(scalar_node_proto.value(idx));
    }
    auto scalar_node = std::make_shared<ops::ScalarNode>(scalar_op_type, input_index, value);
    scalar_nodes.emplace_back(scalar_node);
  }
  scalar_graph_holder->SetScalarNodes(scalar_nodes);
  return scalar_graph_holder;
}

tensor::TensorPtr MSANFModelParser::GenerateTensorPtrFromTensorProto(const mind_ir::TensorProto &attr_tensor) {
  ShapeVector shape;
  TypeId type_id = kTypeUnknown;
  size_t serialized_data_size = 0;
  size_t tensor_bytes = 0;
  if (!ParseAndValidateTensorProto(attr_tensor, &shape, &type_id, &serialized_data_size, &tensor_bytes)) {
    return nullptr;
  }
  if (attr_tensor.has_external_data() && !ValidateExternalDataSource(attr_tensor)) {
    return nullptr;
  }
  const bool compressed = attr_tensor.has_compression_type() &&
                          attr_tensor.compression_type() != mind_ir::TensorProto_CompressionType_NO_COMPRESSION;
  const size_t allocation_bytes = compressed ? serialized_data_size : tensor_bytes;
  if (!ReserveTensorMemory(allocation_bytes)) {
    return nullptr;
  }

  tensor::TensorPtr tensor = nullptr;
  if (!compressed) {
    tensor = tensor::from_spec_fast(type_id, shape, device::DeviceType::kCPU);
  } else {
    auto compression_type = static_cast<TensorCompressionType>(static_cast<int>(attr_tensor.compression_type()));
    tensor = std::make_shared<tensor::Tensor>(type_id, shape, serialized_data_size, compression_type);
  }

  auto quantization_param_vector = GenerateQuantizationParam(attr_tensor);
  if (!quantization_param_vector.empty()) {
    tensor->set_quant_param(quantization_param_vector);
  }

  MS_EXCEPTION_IF_NULL(tensor);
  const size_t dest_nbytes = GetTensorBufferNBytes(tensor);
  const std::string &tensor_buf = attr_tensor.raw_data();
  if (attr_tensor.has_raw_data()) {
    if (!CheckLengthFitsTensorBuffer(tensor_buf.size(), dest_nbytes)) {
      return nullptr;
    }
    if (tensor_buf.size() != 0) {
      auto *tensor_data_buf = static_cast<uint8_t *>(tensor->data_c());
      MS_EXCEPTION_IF_NULL(tensor_data_buf);
      errno_t ret = memcpy_s(tensor_data_buf, dest_nbytes, tensor_buf.data(), tensor_buf.size());
      if (ret != EOK) {
        MS_LOG(ERROR) << "Failed to copy data from tensor proto.";
        return nullptr;
      }
    }
  } else if (attr_tensor.has_external_data()) {
    auto ret = GetTensorDataFromExternal(attr_tensor, tensor);
    if (!ret) {
      MS_LOG(ERROR) << "Failed to get external data from tensor proto.";
      return nullptr;
    }
  } else {
    MS_LOG(DEBUG) << "Parameter will load initialized data.";
  }
  return tensor;
}

std::vector<std::shared_ptr<mindspore::QuantizationParam>> MSANFModelParser::GenerateQuantizationParam(
  const mind_ir::TensorProto &attr_tensor) {
  auto quant_param_proto = attr_tensor.quant_params();
  std::vector<std::shared_ptr<mindspore::QuantizationParam>> quantization_param_vector;
  for (int i = 0; i < quant_param_proto.size(); i++) {
    auto quant_data = quant_param_proto.Get(i);
    QuantizationParam quantization_param(quant_data.quant_algo_name());
    for (int index = 0; index < quant_data.attribute_size(); index++) {
      auto quant_attr_proto = quant_data.attribute().Get(index);
      if (quant_attr_proto.type() != mind_ir::AttributeProto_AttributeType_LIST) {
        MS_LOG(ERROR) << "quant_attr_proto.type is " << quant_attr_proto.type()
                      << ", is should be mind_ir::AttributeProto_AttributeType_LIST ("
                      << mind_ir::AttributeProto_AttributeType_LIST << ")";
        return {};
      }
      auto sequence_value = ObtainValueInSequenceForm(quant_attr_proto);
      quantization_param.SetAttr(quant_attr_proto.name(), sequence_value);
    }
    quantization_param_vector.push_back(std::make_shared<mindspore::QuantizationParam>(quantization_param));
  }
  return quantization_param_vector;
}

abstract::AbstractBasePtr MSANFModelParser::GetNodeAbstractFromAttrProtoWithType(
  const mind_ir::AttributeProto &attr_proto) {
  switch (attr_proto.type()) {
    case mind_ir::AttributeProto_AttributeType_TENSORS: {
      if (!CheckAttrHasTensor(attr_proto)) {
        return nullptr;
      }
      const mind_ir::TensorProto &attr_tensor = attr_proto.tensors(0);
      return GetAbsTensorFromTensorProto(attr_tensor);
    }
    case mind_ir::AttributeProto_AttributeType_CSR_TENSOR: {
      return BuildAbstractCSRTensorFromAttrProto(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_COO_TENSOR: {
      return BuildAbstractCOOTensorFromAttrProto(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_MAP_TENSOR: {
      return BuildAbstractMapTensorFromAttrProto(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_LIST:
    case mind_ir::AttributeProto_AttributeType_TUPLE: {
      return BuildAbstractSequence(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_UMONAD: {
      return kUMonad->ToAbstract();
    }
    case mind_ir::AttributeProto_AttributeType_IOMONAD: {
      return kIOMonad->ToAbstract();
    }
    // in old version the bool is load and export in an error type.
    // but MindIR should be Compatible with older versions.
    case mind_ir::AttributeProto_AttributeType_BOOL: {
      return kBool->ToAbstract();
    }
    case mind_ir::AttributeProto_AttributeType_SCALAR: {
      return BuildAbstractScalar(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_NONE: {
      return kNone->ToAbstract();
    }
    case mind_ir::AttributeProto_AttributeType_FUNCGRAPHCLOSURE:
    case mind_ir::AttributeProto_AttributeType_PRIMITIVECLOSURE:
    case mind_ir::AttributeProto_AttributeType_PARTIALCLOSURE:
    case mind_ir::AttributeProto_AttributeType_UNIONFUNCCLOSURE: {
      return BuildAbstractFunction(attr_proto);
    }
    default: {
      MS_LOG(INFO) << "Not support to get the abstract from AttrProto type: " << attr_proto.type();
      return nullptr;
    }
  }
}

bool MSANFModelParser::SetNodeAbstractFromAttrProto(const mind_ir::AttributeProto &attr_proto,
                                                    const AnfNodePtr &node_ptr) {
  mindspore::HashMap<std::string, abstract::AbstractBasePtr> kv;
  string shape_ref_attr_name;
  if (attr_proto.ref_attr_name().find("shape:") == string::npos) {
    MS_LOG(ERROR) << "Cannot use a attr_proto " << attr_proto.ref_attr_name() << " to init shape.";
    return false;
  }

  shape_ref_attr_name = attr_proto.ref_attr_name();
  bool is_tuple_or_list =
    shape_ref_attr_name.find("Tuple[") != string::npos || shape_ref_attr_name.find("List[") != string::npos;
  kv = GetAbstractForNode(attr_proto);
  if (kv.empty()) {
    return SetEmptyTensorProtoCNodeAbstract(node_ptr);
  } else if (!is_tuple_or_list) {
    auto iter = kv.begin();
    if (iter->second != nullptr) {
      node_ptr->set_abstract(iter->second);
    }
  } else {
    auto abstract = ParserAttrShape(shape_ref_attr_name, kv);
    node_ptr->set_abstract(abstract);
    if (abstract == nullptr) {
      MS_LOG(ERROR) << "Node's attribute is nullptr.";
      return false;
    }
  }
  return true;
}

bool MSANFModelParser::SetCNodePrimAttrAndAbstract(const mind_ir::NodeProto &node_proto, const CNodePtr &cnode_ptr) {
  auto prim_to_add_attr = GetCNodePrimitiveWithoutDoSignature(cnode_ptr);
  if (prim_to_add_attr != nullptr) {
    prim_to_add_attr->set_attr("is_load", MakeValue(true));
  }
  for (int i = 0; i < node_proto.attribute_size(); ++i) {
    const mind_ir::AttributeProto &attr_proto = node_proto.attribute(i);
    // Compatible with older versions.
    if (attr_proto.has_ref_attr_name()) {
      if (attr_proto.ref_attr_name().find("shape:") != string::npos) {
        SetCNodeAbstract(attr_proto, cnode_ptr);
        continue;
      }
      if (prim_to_add_attr != nullptr && !GetAttrValueForCNode(prim_to_add_attr, attr_proto)) {
        MS_LOG(ERROR) << "Parse prim: " << prim_to_add_attr->ToString()
                      << ", attributes error: " << attr_proto.DebugString();
        return false;
      }
    } else {
      // ref_attr_name is removed in newer versions.
      if (attr_proto.name() == "shape") {
        SetCNodeAbstract(attr_proto, cnode_ptr);
        continue;
      }
      if (prim_to_add_attr != nullptr && !SetPrimitiveAttrWithType(prim_to_add_attr, attr_proto)) {
        MS_LOG(ERROR) << "Parse prim: " << prim_to_add_attr->ToString()
                      << ", attributes error: " << attr_proto.DebugString();
        return false;
      }
    }
  }
  return true;
}

abstract::AbstractTensorPtr MSANFModelParser::GetAbsTensorFromTensorProto(const mind_ir::TensorProto &tensor_proto) {
  ShapeVector shape;
  for (int i = 0; i < tensor_proto.dims_size(); ++i) {
    (void)shape.emplace_back(tensor_proto.dims(i));
  }

  if (!tensor_proto.has_data_type()) {
    MS_LOG(ERROR) << "mind_ir build tensor: " << tensor_proto.name() << " failed";
    MS_LOG(ERROR) << "mind_ir TensorProto has no data_type.";
    return nullptr;
  }
  auto iter = kDefaultValueSwitchMap.find(tensor_proto.data_type());
  if (iter == kDefaultValueSwitchMap.end()) {
    MS_LOG(ERROR) << "mind_ir build tensor: " << tensor_proto.name() << " failed";
    MS_LOG(ERROR) << "mind_ir TensorProto data_type: " << tensor_proto.data_type() << " is not support yet!";
    return nullptr;
  }
  auto tensor_shape = std::make_shared<abstract::Shape>(shape);
  auto tensor_info = std::make_shared<abstract::AbstractTensor>(TypeIdToType(iter->second), tensor_shape);
  if (tensor_proto.has_ref_key()) {
    auto ref_key = std::make_shared<RefKey>(tensor_proto.ref_key());
    auto abs_ref = std::make_shared<abstract::AbstractRefTensor>(tensor_info, ref_key);
    return abs_ref;
  }
  if (tensor_proto.has_name()) {
    tensor_info->set_name(tensor_proto.name());
  }
  return tensor_info;
}

bool MSANFModelParser::BuildParameterForFuncGraph(const ParameterPtr &node,
                                                  const mind_ir::TensorProto &parameter_proto) {
  MS_EXCEPTION_IF_NULL(node);

  if (!parameter_proto.has_name()) {
    MS_LOG(ERROR) << "mind_ir TensorProto has no name!";
    return false;
  }
  const auto &unique_name = parameter_proto.name();
  string debug_info_name = ParseParameterName(unique_name);
  auto debug_info_ptr = std::make_shared<NodeDebugInfo>(debug_info_name);
  node->set_debug_info(debug_info_ptr);
  node->set_name(debug_info_name);

  ParamInfoPtr param_info = std::make_shared<ParamInfo>();
  param_info->set_name(debug_info_name);

  MS_LOG(DEBUG) << "Load parameter name: " << unique_name;
  auto tensor = GenerateTensorPtrFromTensorProto(parameter_proto);
  if (tensor == nullptr) {
    MS_LOG(ERROR) << "Build tensor failed from the parameter proto.";
    return false;
  }
  tensor->set_param_info(param_info);
  node->set_default_param(tensor);
  node->set_abstract(tensor->ToAbstract());

  anfnode_build_map_[parameter_proto.name()] = node;
  return true;
}

abstract::AbstractCOOTensorPtr MSANFModelParser::BuildAbstractCOOTensorFromAttrProto(
  const mind_ir::AttributeProto &attr_proto) {
  std::vector<abstract::AbstractBasePtr> vec;
  for (int i = 0; i < attr_proto.values_size(); ++i) {
    auto abs = GetNodeAbstractFromAttrProtoWithType(attr_proto.values(i));
    if (abs == nullptr) {
      MS_LOG(WARNING) << "Failed to get the COOTensor's abstract from AttrProto. " << attr_proto.DebugString();
      return nullptr;
    }
    (void)vec.emplace_back(abs);
  }
  return std::make_shared<abstract::AbstractCOOTensor>(vec);
}

abstract::AbstractCSRTensorPtr MSANFModelParser::BuildAbstractCSRTensorFromAttrProto(
  const mind_ir::AttributeProto &attr_proto) {
  std::vector<abstract::AbstractBasePtr> vec;
  for (int i = 0; i < attr_proto.values_size(); ++i) {
    auto abs = GetNodeAbstractFromAttrProtoWithType(attr_proto.values(i));
    if (abs == nullptr) {
      MS_LOG(WARNING) << "Failed to get the CSRTensor's abstract from AttrProto. " << attr_proto.DebugString();
      return nullptr;
    }
    (void)vec.emplace_back(abs);
  }
  return std::make_shared<abstract::AbstractCSRTensor>(vec);
}

abstract::AbstractMapTensorPtr MSANFModelParser::BuildAbstractMapTensorFromAttrProto(
  const mind_ir::AttributeProto &attr_proto) {
  // default value
  if (attr_proto.values_size() != 1) {
    MS_LOG(INTERNAL_EXCEPTION) << "AttrProto for AbstractMapTensor should has 1 value, but got "
                               << attr_proto.values_size();
  }
  const auto &default_value_proto = attr_proto.values(0);
  auto default_value = ObtainCNodeAttrInSingleScalarForm(default_value_proto);
  MS_EXCEPTION_IF_NULL(default_value);

  constexpr int kAbstractMapTensorAttrProtoTensorsSize = 2;
  if (attr_proto.tensors_size() != kAbstractMapTensorAttrProtoTensorsSize) {
    MS_LOG(INTERNAL_EXCEPTION) << "AttrProto for AbstractMapTensor should has 2 tensors, but got "
                               << attr_proto.tensors_size();
  }
  // key tensor
  const auto &key_tensor_proto = attr_proto.tensors(0);
  auto key_tensor_abs = GetAbsTensorFromTensorProto(key_tensor_proto);
  MS_EXCEPTION_IF_NULL(key_tensor_abs);
  // value tensor
  const auto &value_tensor_proto = attr_proto.tensors(1);
  auto value_tensor_abs = GetAbsTensorFromTensorProto(value_tensor_proto);
  MS_EXCEPTION_IF_NULL(value_tensor_abs);
  auto value_build_shape_ptr = value_tensor_abs->BuildShape();
  if (!value_build_shape_ptr->isa<abstract::Shape>()) {
    MS_LOG(INTERNAL_EXCEPTION) << "value_shape of AbstractMapTensor should be a Shape, but got "
                               << value_build_shape_ptr->ToString();
  }
  auto value_shape_ptr = value_build_shape_ptr->cast<abstract::ShapePtr>();
  MS_EXCEPTION_IF_NULL(value_shape_ptr);
  auto map_tensor = std::make_shared<tensor::MapTensor>(key_tensor_abs->BuildType()->type_id(),
                                                        value_tensor_abs->BuildType()->type_id(),
                                                        value_shape_ptr->shape(), default_value);
  return std::make_shared<abstract::AbstractMapTensor>(map_tensor);
}

abstract::AbstractScalarPtr MSANFModelParser::BuildAbstractScalar(const mind_ir::AttributeProto &attr_proto) const {
  if (!CheckAttrHasTensor(attr_proto)) {
    return nullptr;
  }
  const mind_ir::TensorProto &attr_tensor = attr_proto.tensors(0);
  auto iter = kDefaultValueSwitchMap.find(attr_tensor.data_type());
  if (iter == kDefaultValueSwitchMap.end()) {
    MS_LOG(ERROR) << "mind_ir build tensor: " << attr_tensor.name() << " failed";
    MS_LOG(ERROR) << "mind_ir TensorProto data_type: " << attr_tensor.data_type() << " is not support yet!";
    return nullptr;
  }
  return std::make_shared<abstract::AbstractScalar>(TypeIdToType(iter->second));
}

abstract::AbstractSequencePtr MSANFModelParser::BuildAbstractSequence(const mind_ir::AttributeProto &attr_proto) {
  std::vector<abstract::AbstractBasePtr> vec;

  for (int i = 0; i < attr_proto.values_size(); ++i) {
    auto abs = GetNodeAbstractFromAttrProtoWithType(attr_proto.values(i));
    if (abs == nullptr) {
      MS_LOG(INFO) << "Failed to get the tuple's abstract from AttrProto. " << attr_proto.DebugString();
      return nullptr;
    }
    (void)vec.emplace_back(abs);
  }
  abstract::AbstractSequencePtr seq_abs;
  if (attr_proto.type() == mind_ir::AttributeProto_AttributeType_TUPLE) {
    seq_abs = std::make_shared<abstract::AbstractTuple>(vec);
  } else {
    seq_abs = std::make_shared<abstract::AbstractList>(vec);
  }
  if (attr_proto.has_seq_info()) {
    auto seq_info = attr_proto.seq_info();
    seq_abs->set_dynamic_len(seq_info.is_dyn_len());
    if (seq_info.has_tuple_elem_item()) {
      auto elem_proto = seq_info.tuple_elem_item();
      auto elem_abs = GetNodeAbstractFromAttrProtoWithType(elem_proto);
      seq_abs->set_dynamic_len_element_abs(elem_abs);
    }
  }
  return seq_abs;
}

bool MSANFModelParser::BuildMapParameterFromMapTensorProto(const ParameterPtr &node,
                                                           const mind_ir::MapTensorProto &map_parameter_proto) {
  MS_EXCEPTION_IF_NULL(node);

  if (!map_parameter_proto.has_name()) {
    MS_LOG(ERROR) << "mind_ir MapTensorProto has no name!";
    return false;
  }

  string debug_info_name = ParseParameterName(map_parameter_proto.name());
  auto debug_info_ptr = std::make_shared<NodeDebugInfo>(debug_info_name);
  node->set_debug_info(debug_info_ptr);
  node->set_name(debug_info_name);

  ParamInfoPtr param_info = std::make_shared<ParamInfo>();
  param_info->set_name(debug_info_name);

  MS_LOG(DEBUG) << "Load map parameter name: " << map_parameter_proto.name();
  // default value
  if (!map_parameter_proto.has_default_value()) {
    MS_LOG(ERROR) << "MapTensorProto should have default value: " << map_parameter_proto.name();
    return false;
  }
  const auto &default_value_proto = map_parameter_proto.default_value();
  auto default_value = BuildValueFromAttributeProto(default_value_proto);
  if (default_value == nullptr) {
    MS_LOG(ERROR) << "Build default value from AttributeProto failed.";
    return false;
  }
  // key tensor
  if (!map_parameter_proto.has_key_tensor()) {
    MS_LOG(ERROR) << "MapTensorProto should have key tensor: " << map_parameter_proto.name();
    return false;
  }
  const auto &key_tensor_proto = map_parameter_proto.key_tensor();
  auto key_tensor = GenerateTensorPtrFromTensorProto(key_tensor_proto);
  if (key_tensor == nullptr) {
    MS_LOG(ERROR) << "Generate key tensor from TensorProto failed.";
    return false;
  }
  // value tensor
  if (!map_parameter_proto.has_value_tensor()) {
    MS_LOG(ERROR) << "MapTensorProto should have value tensor: " << map_parameter_proto.name();
    return false;
  }
  const auto &value_tensor_proto = map_parameter_proto.value_tensor();
  auto value_tensor = GenerateTensorPtrFromTensorProto(value_tensor_proto);
  if (value_tensor == nullptr) {
    MS_LOG(ERROR) << "Generate value tensor from TensorProto failed.";
    return false;
  }
  // status tensor
  if (!map_parameter_proto.has_status_tensor()) {
    MS_LOG(ERROR) << "MapTensorProto should have status tensor: " << map_parameter_proto.name();
    return false;
  }
  const auto &status_tensor_proto = map_parameter_proto.status_tensor();
  auto status_tensor = GenerateTensorPtrFromTensorProto(status_tensor_proto);
  if (status_tensor == nullptr) {
    MS_LOG(ERROR) << "Generate status tensor from TensorProto failed.";
    return false;
  }

  auto map_tensor = std::make_shared<tensor::MapTensor>(key_tensor, value_tensor, status_tensor, default_value);
  map_tensor->set_param_info(param_info);
  node->set_default_param(map_tensor);
  node->set_abstract(map_tensor->ToAbstract());

  anfnode_build_map_[map_parameter_proto.name()] = node;
  return true;
}

// Split the leading ".." components of a location from the path below them, e.g.
// "../../variables/data_0" -> {"../..", "variables/data_0"}.
std::pair<std::string, std::string> SplitRelativeRoot(const std::string &location) {
  constexpr char kParentDirToken[] = "..";
  constexpr size_t kParentDirTokenLen = sizeof(kParentDirToken) - 1;
  constexpr size_t kPathSeparatorLen = 1;
  std::string root;
  size_t pos = 0;
  while (pos + kParentDirTokenLen <= location.size() &&
         location.compare(pos, kParentDirTokenLen, kParentDirToken) == 0 &&
         (pos + kParentDirTokenLen == location.size() || IsPathSeparator(location[pos + kParentDirTokenLen]))) {
    if (!root.empty()) {
      root += "/";
    }
    root += kParentDirToken;
    pos += kParentDirTokenLen;
    if (pos < location.size()) {
      pos += kPathSeparatorLen;
    }
  }
  return {root, location.substr(pos)};
}

std::string FindExternalDataLocation(const mind_ir::GraphProto &graph) {
  const auto &parameters = graph.parameter();
  auto iter = std::find_if(parameters.begin(), parameters.end(), [](const auto &param_proto) {
    return param_proto.has_external_data() && !param_proto.external_data().location().empty();
  });
  if (iter != parameters.end()) {
    return iter->external_data().location();
  }
  return "";
}

// The external data location is relative to the mindir itself. A shared-weight directory
// conversion points it from the mindir to the weight file, e.g. "../../variables/data_0", because
// the weights live next to the rank directories instead of next to each mindir. The leading ".."
// components of that path are the weight root the rest of the location is relative to.
std::string ResolveWeightRoot(const mind_ir::ModelProto &model_proto, const std::string &mindir_dir) {
  std::string location;
  if (model_proto.has_graph()) {
    location = FindExternalDataLocation(model_proto.graph());
  }
  for (int i = 0; location.empty() && i < model_proto.functions_size(); ++i) {
    location = FindExternalDataLocation(model_proto.functions(i));
  }
  if (location.empty() || mindir_dir.empty()) {
    return mindir_dir;
  }
  auto root = SplitRelativeRoot(location).first;
  if (root.empty()) {
    return mindir_dir;
  }
  return mindir_dir + "/" + root;
}

// Resolve and validate the external data file path declared in a TensorProto.
// Returns the canonical file path on success, or empty string on failure.
// This prevents directory traversal via a malicious external_data.location.
std::string ResolveExternalDataPath(const std::string &mindir_path, const std::string &location) {
  if (location.empty()) {
    MS_LOG(ERROR) << "External data location is empty.";
    return "";
  }
  auto resolved_dir_opt = FileUtils::GetRealPath(mindir_path.c_str());
  if (!resolved_dir_opt.has_value()) {
    MS_LOG(ERROR) << "Failed to resolve mindir path: " << mindir_path;
    return "";
  }
  const std::string &resolved_dir = resolved_dir_opt.value();
  std::string raw_file = resolved_dir + "/" + SplitRelativeRoot(location).second;
  auto resolved_file_opt = FileUtils::GetRealPath(raw_file.c_str());
  if (!resolved_file_opt.has_value()) {
    MS_LOG(ERROR) << "Failed to resolve external data path, file may not exist: " << raw_file;
    return "";
  }
  std::string file = resolved_file_opt.value();
  if (!IsPathContained(resolved_dir, file)) {
    MS_LOG(ERROR) << "External data path escapes model directory: " << location << " resolves to " << file;
    return "";
  }
  return file;
}

bool ValidateExternalDataBounds(int64_t offset, int64_t length, size_t buffer_size) {
  if (offset < 0) {
    MS_LOG(ERROR) << "Invalid external data offset: " << offset << ", offset must be non-negative.";
    return false;
  }
  if (length < 0) {
    MS_LOG(ERROR) << "Invalid external data length: " << length << ", length must be non-negative.";
    return false;
  }
  const size_t offset_size = LongToSize(offset);
  const size_t length_size = LongToSize(length);
  if (offset_size > buffer_size) {
    MS_LOG(ERROR) << "External data offset " << offset << " exceeds buffer size " << buffer_size << ".";
    return false;
  }
  if (length_size > buffer_size - offset_size) {
    MS_LOG(ERROR) << "External data offset " << offset << " and length " << length << " exceed buffer size "
                  << buffer_size << ".";
    return false;
  }
  return true;
}

bool MSANFModelParser::ReserveTensorMemory(size_t tensor_bytes) {
  if (tensor_bytes > kMaxMindIRTensorBytes) {
    MS_LOG(ERROR) << "MindIR tensor allocation exceeds the maximum allowed size: " << tensor_bytes
                  << " bytes, limit is " << kMaxMindIRTensorBytes << " bytes.";
    return false;
  }

  if (planned_tensor_bytes_ > kMaxMindIRModelBytes || tensor_bytes > kMaxMindIRModelBytes - planned_tensor_bytes_) {
    MS_LOG(ERROR) << "MindIR model tensor allocation exceeds the maximum allowed size.";
    return false;
  }

  planned_tensor_bytes_ += tensor_bytes;
  return true;
}

bool MSANFModelParser::ValidateExternalDataSource(const mind_ir::TensorProto &tensor_proto) {
  if (!tensor_proto.has_external_data()) {
    return false;
  }
  const auto &external_data = tensor_proto.external_data();
  auto cached_data = tenor_data_.find(external_data.location());
  if (cached_data != tenor_data_.end()) {
    return ValidateExternalDataBounds(external_data.offset(), external_data.length(), cached_data->second.second);
  }
  if (weight_buffer_.first != nullptr) {
    return ValidateExternalDataBounds(external_data.offset(), external_data.length(), weight_buffer_.second);
  }

  const std::string file = ResolveExternalDataPath(mindir_path_, external_data.location());
  if (file.empty()) {
    return false;
  }
  std::basic_ifstream<char> fid(file, std::ios::in | std::ios::binary | std::ios::ate);
  if (!fid) {
    MS_LOG(ERROR) << "Open external data file '" << file << "' failed.";
    return false;
  }
  const auto file_end = fid.tellg();
  if (file_end <= 0) {
    MS_LOG(ERROR) << "Invalid external data file size: " << file_end << ".";
    return false;
  }
  const size_t file_size = static_cast<size_t>(file_end);
  if (mindir_dec_key_ == nullptr) {
    return ValidateExternalDataBounds(external_data.offset(), external_data.length(), file_size);
  }
  // Encrypted offsets refer to plaintext. Encryption does not shrink the source, so this rejects a small encrypted
  // file claiming a much larger tensor before allocating the tensor or decrypt buffer.
  if (LongToSize(external_data.length()) > file_size) {
    MS_LOG(ERROR) << "Encrypted external data length " << external_data.length() << " exceeds file size " << file_size
                  << ".";
    return false;
  }
  return ReserveTensorMemory(file_size);
}

bool MSANFModelParser::CopyExternalDataToTensor(int64_t offset, int64_t length, const unsigned char *data,
                                                size_t buffer_size, const tensor::TensorPtr &tensor_info) {
  if (!ValidateExternalDataBounds(offset, length, buffer_size)) {
    return false;
  }
  if (length == 0) {
    return true;
  }
  const size_t dest_nbytes = GetTensorBufferNBytes(tensor_info);
  const size_t length_size = LongToSize(length);
  if (!CheckLengthFitsTensorBuffer(length_size, dest_nbytes)) {
    return false;
  }
  auto *tensor_data_buf = static_cast<uint8_t *>(tensor_info->data_c());
  MS_EXCEPTION_IF_NULL(tensor_data_buf);
  MS_EXCEPTION_IF_NULL(data);
  const size_t offset_size = LongToSize(offset);
  auto ret = common::huge_memcpy(tensor_data_buf, dest_nbytes, data + offset_size, length_size);
  if (ret != EOK) {
    MS_LOG(ERROR) << "Build parameter occur memcpy_s error.";
    return false;
  }
  return true;
}

bool MSANFModelParser::GetTensorDataFromEncryptedFile(const mind_ir::TensorProto &tensor_proto, const std::string &file,
                                                      const tensor::TensorPtr &tensor_info) {
  size_t plain_len;
  auto plain_data =
    Decrypt(&plain_len, file, mindir_dec_key_, mindir_key_size_, mindir_dec_mode_, mindir_dec_num_parallel_);
  if (plain_data == nullptr) {
    MS_LOG(ERROR) << "Decrypt MindIR file failed, please check the correctness of the dec_key or dec_mode.";
    return false;
  }
  constexpr Byte is_little_endian = 1;
  if ((plain_data[0] == is_little_endian) ^ little_endian()) {
    MS_LOG(ERROR) << "The byte order of export MindIr device and load MindIr device is not same!";
    return false;
  }
  (void)tenor_data_.emplace(tensor_proto.external_data().location(), std::make_pair(std::move(plain_data), plain_len));
  const auto &cached_data = tenor_data_.at(tensor_proto.external_data().location());
  return CopyExternalDataToTensor(tensor_proto.external_data().offset(), tensor_proto.external_data().length(),
                                  cached_data.first.get(), cached_data.second, tensor_info);
}

bool MSANFModelParser::GetTensorDataFromUnencryptedFile(const mind_ir::TensorProto &tensor_proto,
                                                        const std::string &file, const tensor::TensorPtr &tensor_info) {
  std::basic_ifstream<char> fid(file, std::ios::in | std::ios::binary);
  if (!fid) {
    MS_LOG(ERROR) << "Open external data file '" << file << "' failed.";
    return false;
  }
  constexpr Byte is_little_endian = 1;
  Byte file_byte_order = 0;
  std::string byte_order_buffer(sizeof(file_byte_order), '\0');
  (void)fid.read(byte_order_buffer.data(), static_cast<std::streamsize>(byte_order_buffer.size()));
  if (!fid) {
    MS_LOG(ERROR) << "Failed to read file byte order.";
    return false;
  }
  errno_t memcpy_ret =
    memcpy_s(&file_byte_order, sizeof(file_byte_order), byte_order_buffer.data(), byte_order_buffer.size());
  if (memcpy_ret != EOK) {
    MS_LOG(ERROR) << "Failed to copy file byte order.";
    return false;
  }
  if ((file_byte_order == is_little_endian) ^ little_endian()) {
    MS_LOG(ERROR) << "The byte order of export MindIr device and load MindIr device is not same!";
    return false;
  }

  fid.clear();
  (void)fid.seekg(0, std::ios::end);
  const auto file_end = fid.tellg();
  if (file_end < 0) {
    MS_LOG(ERROR) << "Invalid external data file size: " << file_end << ".";
    return false;
  }
  const size_t file_size = static_cast<size_t>(file_end);
  const auto offset = tensor_proto.external_data().offset();
  const auto length = tensor_proto.external_data().length();
  if (!ValidateExternalDataBounds(offset, length, file_size)) {
    return false;
  }
  if (length == 0) {
    return true;
  }
  const size_t dest_nbytes = GetTensorBufferNBytes(tensor_info);
  const size_t length_size = LongToSize(length);
  if (!CheckLengthFitsTensorBuffer(length_size, dest_nbytes)) {
    return false;
  }
  void *tensor_data_buf = tensor_info->data_c();
  MS_EXCEPTION_IF_NULL(tensor_data_buf);
  fid.clear();
  (void)fid.seekg(SizeToLong(LongToSize(offset)), std::ios::beg);
  (void)fid.read(static_cast<char *>(tensor_data_buf), SizeToLong(length_size));
  if (!fid || LongToSize(fid.gcount()) != length_size) {
    MS_LOG(ERROR) << "Read external tensor data from '" << file << "' failed.";
    return false;
  }
  return true;
}

bool MSANFModelParser::GetTensorDataFromExternal(const mind_ir::TensorProto &tensor_proto,
                                                 const tensor::TensorPtr &tensor_info) {
  if (!tensor_proto.has_external_data()) {
    return false;
  }
  const auto &external_data = tensor_proto.external_data();
  const auto cached_data = tenor_data_.find(external_data.location());
  if (cached_data != tenor_data_.end()) {
    return CopyExternalDataToTensor(external_data.offset(), external_data.length(), cached_data->second.first.get(),
                                    cached_data->second.second, tensor_info);
  }
  if (weight_buffer_.first != nullptr) {
    if (mindir_dec_key_ != nullptr) {
      MS_LOG(ERROR)
        << "Currently, the external weight data doesn't support encryption if weight is passed by buffer not file.";
      return false;
    }
    return CopyExternalDataToTensor(external_data.offset(), external_data.length(),
                                    static_cast<const unsigned char *>(weight_buffer_.first), weight_buffer_.second,
                                    tensor_info);
  }
  const std::string file = ResolveExternalDataPath(mindir_path_, external_data.location());
  if (file.empty()) {
    return false;
  }
  if (mindir_dec_key_ != nullptr) {
    return GetTensorDataFromEncryptedFile(tensor_proto, file, tensor_info);
  }
  return GetTensorDataFromUnencryptedFile(tensor_proto, file, tensor_info);
}

bool MSANFModelParser::BuildInputForFuncGraph(const ParameterPtr &node, const mind_ir::ValueInfoProto &value_proto) {
  MS_EXCEPTION_IF_NULL(node);

  if (!value_proto.has_name()) {
    MS_LOG(ERROR) << "mind_ir ValueInfoProto has no name!";
    return false;
  }
  string debug_info_name = ParseParameterName(value_proto.name());
  auto debug_info_ptr = std::make_shared<NodeDebugInfo>(debug_info_name);
  node->set_debug_info(debug_info_ptr);
  node->set_name(debug_info_name);

  // Set abstract of the parameter
  if (value_proto.tensor_size() > 0) {
    const mind_ir::TensorProto &tensor_proto = value_proto.tensor(0);
    auto tensor_info = GetAbsTensorFromTensorProto(tensor_proto);
    if (tensor_info == nullptr) {
      MS_LOG(ERROR) << "Get tensor_info fail.";
      return false;
    }
    node->set_abstract(tensor_info);
    if (tensor_proto.has_ref_key() && top_graph_ != nullptr) {
      auto parameters = top_graph_->parameters();
      for (const auto &parameter : parameters) {
        auto parameter_abs = parameter->abstract();
        if (parameter_abs->isa<abstract::AbstractRefTensor>()) {
          auto parameter_abs_value = parameter_abs->cast<abstract::AbstractRefPtr>()->ref_key_value();
          auto ref_key_value = parameter_abs_value->cast<StringImmPtr>();
          if (ref_key_value != nullptr && ref_key_value->value() == tensor_proto.ref_key() &&
              parameter->cast<ParameterPtr>()->default_param() != nullptr) {
            node->set_default_param(parameter->cast<ParameterPtr>()->default_param_raw());
            break;
          }
        }
      }
    }
  } else if (value_proto.has_denotation()) {
    if (value_proto.denotation() == "UMonadType") {
      node->set_abstract(kUMonad->ToAbstract());
    } else if (value_proto.denotation() == "IOMonadType") {
      node->set_abstract(kIOMonad->ToAbstract());
    }
    MS_LOG(DEBUG) << "Not tensor. parameter type: " << value_proto.denotation();
  }
  if (value_proto.has_attr_info()) {
    auto attr_proto = value_proto.attr_info();
    // Compatible with the previous proto.
    if (attr_proto.has_ref_attr_name()) {
      if (!SetNodeAbstractFromAttrProto(attr_proto, node)) {
        MS_LOG(ERROR) << "Failed to get abstract for input node " << node->name()
                      << " from proto:" << attr_proto.DebugString();
      }
    } else {
      auto abs = GetNodeAbstractFromAttrProtoWithType(attr_proto);
      if (abs == nullptr) {
        node_abstract_protos_.push_back(std::pair(node, &value_proto.attr_info()));
        MS_LOG(DEBUG) << "Failed to get abstract for input node " << node->name()
                      << " from attr_proto:" << attr_proto.DebugString();
      }
      node->set_abstract(abs);
    }
  }
  if (node->abstract() == nullptr) {
    MS_LOG(INFO) << "Failed to build abstract of node:" << node->name()
                 << " from ValueInfoProto:" << value_proto.DebugString();
  }
  anfnode_build_map_[value_proto.name()] = node;
  return true;
}

bool MSANFModelParser::ImportParametersForGraph(const FuncGraphPtr &outputFuncGraph,
                                                const mind_ir::GraphProto &importProto) {
  MS_EXCEPTION_IF_NULL(outputFuncGraph);
  MS_LOG(INFO) << "All inputs size is: " << importProto.input_size();
  for (int i = 0; i < importProto.input_size(); ++i) {
    const mind_ir::ValueInfoProto &input_proto = importProto.input(i);
    if (is_kernel_graph_ && anfnode_build_map_.count(input_proto.name()) > 0) {
      continue;
    }
    if (!BuildInputForFuncGraph(outputFuncGraph->add_parameter(), input_proto)) {
      MS_LOG(ERROR) << "Build input for funcgraph fail at index: " << i;
      return false;
    }
  }

  MS_LOG(INFO) << "All Parameters size is: " << importProto.parameter_size();
  for (int i = 0; i < importProto.parameter_size(); ++i) {
    const mind_ir::TensorProto &parameter_proto = importProto.parameter(i);
    if (is_kernel_graph_ && anfnode_build_map_.count(parameter_proto.name()) > 0) {
      continue;
    }
    if (!BuildParameterForFuncGraph(outputFuncGraph->add_parameter(), parameter_proto)) {
      MS_LOG(ERROR) << "Build parameter for funcgraph fail at index: " << i;
      return false;
    }
  }
  outputFuncGraph->set_fv_param_count(IntToSize(importProto.parameter_size()));
  return true;
}

bool MSANFModelParser::ImportMapParametersForGraph(const FuncGraphPtr &outputFuncGraph,
                                                   const mind_ir::GraphProto &importProto) {
  MS_EXCEPTION_IF_NULL(outputFuncGraph);
  MS_LOG(INFO) << "All MapParameters size is: " << importProto.map_parameter_size();
  for (int i = 0; i < importProto.map_parameter_size(); ++i) {
    const mind_ir::MapTensorProto &map_parameter_proto = importProto.map_parameter(i);
    if (!BuildMapParameterFromMapTensorProto(outputFuncGraph->add_parameter(), map_parameter_proto)) {
      MS_LOG(ERROR) << "Build map parameter for funcgraph fail at index: " << i;
      return false;
    }
  }
  outputFuncGraph->set_fv_param_count(IntToSize(importProto.parameter_size()));
  return true;
}

bool MSANFModelParser::ObtainCNodeAttrInTypeForm(const PrimitivePtr &prim, const mind_ir::AttributeProto &attr_proto) {
  MS_EXCEPTION_IF_NULL(prim);
  if (!CheckAttrHasTensor(attr_proto)) {
    return false;
  }
  const int attr_tensor_type = attr_proto.tensors(0).data_type();
  if (kDefaultValueSwitchMap.find(attr_tensor_type) == kDefaultValueSwitchMap.end()) {
    MS_LOG(ERROR) << "Obtain attr in type-form has not support input type:" << attr_tensor_type;
    return false;
  }
  (void)prim->AddAttr(attr_proto.name(), TypeIdToType(kDefaultValueSwitchMap[attr_tensor_type]));
  return true;
}

ValuePtr MSANFModelParser::ParseAttrInScalarForm(const mind_ir::AttributeProto &attr_proto, int index) {
  const int attr_type = static_cast<int>(attr_proto.type());
  switch (attr_type) {
    case mind_ir::AttributeProto_AttributeType_STRING: {
      return ParseAttrInScalar_string_string(attr_proto, index);
    }
    case mind_ir::AttributeProto_AttributeType_INT8: {
      return ParseAttrInScalar_int8_t_int8_t(attr_proto, index);
    }
    case mind_ir::AttributeProto_AttributeType_INT16: {
      return ParseAttrInScalar_int16_t_int16_t(attr_proto, index);
    }
    case mind_ir::AttributeProto_AttributeType_INT32: {
      return ParseAttrInScalar_int32_t_int32_t(attr_proto, index);
    }
    case mind_ir::AttributeProto_AttributeType_INT64: {
      return ParseAttrInScalar_int64_t_int64_t(attr_proto, index);
    }
    case mind_ir::AttributeProto_AttributeType_UINT8: {
      return ParseAttrInScalar_uint8_t_uint8_t(attr_proto, index);
    }
    case mind_ir::AttributeProto_AttributeType_UINT16: {
      return ParseAttrInScalar_uint16_t_uint16_t(attr_proto, index);
    }
    case mind_ir::AttributeProto_AttributeType_UINT32: {
      return ParseAttrInScalar_uint32_t_uint32_t(attr_proto, index);
    }
    case mind_ir::AttributeProto_AttributeType_UINT64: {
      return ParseAttrInScalar_uint64_t_uint64_t(attr_proto, index);
    }
    case mind_ir::AttributeProto_AttributeType_FLOAT: {
      return ParseAttrInScalar_float_float(attr_proto, index);
    }
    case mind_ir::AttributeProto_AttributeType_DOUBLE: {
      return ParseAttrInScalar_double_double(attr_proto, index);
    }
    case mind_ir::AttributeProto_AttributeType_BOOL: {
      return ParseAttrInScalar_int32_t_bool(attr_proto, index);
    }
    case mind_ir::AttributeProto_AttributeType_TENSORS: {
      if (index < 0 || index >= attr_proto.tensors_size()) {
        MS_LOG(ERROR) << "Attr '" << attr_proto.name() << "' is of TENSORS type, but the tensor index " << index
                      << " is out of range, tensors size: " << attr_proto.tensors_size() << ".";
        return nullptr;
      }
      const int attr_tensor_type = attr_proto.tensors(index).data_type();
      if (kDefaultValueSwitchMap.find(attr_tensor_type) == kDefaultValueSwitchMap.end()) {
        MS_LOG(ERROR) << "Obtain attr in type-form has not support input type:" << attr_tensor_type;
        return nullptr;
      }
      return TypeIdToType(kDefaultValueSwitchMap[attr_tensor_type]);
    }
    default:
      MS_LOG(ERROR) << "Obtain attr in scalar-form has not support input type: " << attr_type;
      return nullptr;
  }
}

void MSANFModelParser::ObtainCNodeAttrInScalarForm(const mind_ir::AttributeProto &attr_proto,
                                                   mindspore::HashMap<std::string, ValuePtr> *multi_value_map) {
  string name;
  auto func = [&name, &multi_value_map, this](const mind_ir::AttributeProto &attr_proto, int length) -> void {
    for (int i = 0; i < length; ++i) {
      auto res = this->ParseAttrInScalarForm(attr_proto, i);
      if (res == nullptr) {
        // An element that failed to parse (e.g. an out-of-range tensor index for a TENSORS-type
        // attribute) must not be stored as a null ValuePtr, otherwise it poisons the value
        // sequence built for the ref_attr_name. Stop at the first failure: with mismatched fields
        // every remaining index fails the same way and would log one error per index.
        return;
      }
      name = "value" + std::to_string(i + 1);
      (void)multi_value_map->emplace(name, res);
    }
  };
  func(attr_proto, attr_proto.ints_size());
  func(attr_proto, attr_proto.doubles_size());
  func(attr_proto, attr_proto.floats_size());
  func(attr_proto, attr_proto.strings_size());
  func(attr_proto, attr_proto.tensors_size());
}

ValuePtr MSANFModelParser::ObtainCNodeAttrInSingleScalarForm(const mind_ir::AttributeProto &attr_proto) {
  const int attr_type = static_cast<int>(attr_proto.type());
  switch (attr_type) {
    case mind_ir::AttributeProto_AttributeType_STRING: {
      return ParseAttrInSingleScalar_string_string(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_INT8: {
      return ParseAttrInSingleScalar_int8_t_int8_t(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_INT16: {
      return ParseAttrInSingleScalar_int16_t_int16_t(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_INT32: {
      return ParseAttrInSingleScalar_int32_t_int32_t(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_INT64: {
      return ParseAttrInSingleScalar_int64_t_int64_t(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_UINT8: {
      return ParseAttrInSingleScalar_uint8_t_uint8_t(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_UINT16: {
      return ParseAttrInSingleScalar_uint16_t_uint16_t(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_UINT32: {
      return ParseAttrInSingleScalar_uint32_t_uint32_t(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_UINT64: {
      return ParseAttrInSingleScalar_uint64_t_uint64_t(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_FLOAT: {
      return ParseAttrInSingleScalar_float_float(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_FLOAT16: {
      return ParseAttrInSingleScalar_float_float16(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_BFLOAT16: {
      return ParseAttrInSingleScalar_float_bfloat16(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_DOUBLE: {
      return ParseAttrInSingleScalar_double_double(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_BOOL: {
      return ParseAttrInSingleScalar_int32_t_bool(attr_proto);
    }
    default:
      MS_LOG(ERROR) << "Obtain attr in scalar-form has not support input type: " << attr_type;
      return nullptr;
  }
}

bool MSANFModelParser::ObtainCNodeAttrInTensorForm(const PrimitivePtr &prim,
                                                   const mind_ir::AttributeProto &attr_proto) {
  MS_EXCEPTION_IF_NULL(prim);
  if (!CheckAttrHasTensor(attr_proto)) {
    return false;
  }
  const mind_ir::TensorProto attr_tensor = attr_proto.tensors(0);
  auto tensor_info = GenerateTensorPtrFromTensorProto(attr_tensor);
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << "Failed to get attr[" << attr_proto.name() << "] for node " << prim->ToString()
                  << " from the proto.";
    return false;
  }
  (void)prim->AddAttr(attr_proto.name(), MakeValue(tensor_info));
  return true;
}

bool MSANFModelParser::SetPrimitiveAttrWithType(const PrimitivePtr &prim, const mind_ir::AttributeProto &attr_proto) {
  MS_EXCEPTION_IF_NULL(prim);
  const std::string &attr_name = attr_proto.name();
  auto value = GetValueFromAttributeProto(attr_proto);
  if (value == nullptr) {
    MS_LOG(ERROR) << "Failed to get value from proto.\n proto info:" << attr_proto.name();
    return false;
  }
  const std::string &op_type = prim->name();
  if (is_kernel_graph_) {
    (void)prim->AddAttr(attr_name, value);
    return true;
  }
  CheckAndConvertUtils::ConvertAttrValueInLoad(op_type, attr_name, &value);
  // Compatible with older versions.
  if (op_type == "HistogramFixedWidth" && attr_name == "dtype" && value->isa<StringImm>()) {
    auto str_dtype = GetValue<std::string>(value);
    if (str_dtype == "int32") {
      int64_t index = 3;
      (void)prim->AddAttr(attr_name, MakeValue<int64_t>(index));
    }
    MS_EXCEPTION(NotSupportError)
      << "The primitive[HistogramFixedWidth] not supported only support attribute[dtype] is 'int32',but got"
      << value->ToString();
  }
  (void)prim->AddAttr(attr_name, value);
  return true;
}

bool MSANFModelParser::GetAttrValueForCNode(const PrimitivePtr &prim, const mind_ir::AttributeProto &attr_proto) {
  MS_EXCEPTION_IF_NULL(prim);
  const std::string &attr_name = attr_proto.name();
  if (!attr_proto.has_ref_attr_name()) {
    MS_LOG(ERROR) << "CNode parse attr type has no ref_attr_name";
    return false;
  }
  const std::string &ref_attr_name = attr_proto.ref_attr_name();
  ParseForm type = GetParseFormType(ref_attr_name);
  mindspore::HashMap<std::string, ValuePtr> multi_value_map;
  switch (type) {
    case FORM_PARSE_TYPE: {
      (void)ObtainCNodeAttrInTypeForm(prim, attr_proto);
      break;
    }
    case FORM_PARSE_SCALAR: {
      if (ref_attr_name.find("value0") != std::string::npos) {
        ValuePtr res = ObtainCNodeAttrInSingleScalarForm(attr_proto);
        MS_EXCEPTION_IF_NULL(res);
        const std::string &op_type = prim->name();
        if (is_kernel_graph_) {
          (void)prim->AddAttr(attr_name, res);
          break;
        }
        CheckAndConvertUtils::ConvertAttrValueInLoad(op_type, attr_name, &res);
        if (op_type == "HistogramFixedWidth" && attr_name == "dtype" && res->isa<StringImm>()) {
          auto str_dtype = GetValue<std::string>(res);
          if (str_dtype == "int32") {
            int64_t index = 3;
            (void)prim->AddAttr(attr_name, MakeValue<int64_t>(index));
            break;
          }
          MS_EXCEPTION(NotSupportError)
            << "The primitive[HistogramFixedWidth] not supported only support attribute[dtype] is 'int32',but got"
            << res->ToString();
        }
        (void)prim->AddAttr(attr_name, res);
        break;
      } else if (ref_attr_name.find("Tuple[]") != std::string::npos) {
        (void)prim->AddAttr(attr_name, std::make_shared<ValueTuple>(std::vector<ValuePtr>()));
        break;
      } else if (ref_attr_name.find("List[]") != std::string::npos) {
        (void)prim->AddAttr(attr_name, std::make_shared<ValueList>(std::vector<ValuePtr>()));
        break;
      }
      ObtainCNodeAttrInScalarForm(attr_proto, &multi_value_map);
      break;
    }
    case FORM_PARSE_TENSOR: {
      (void)ObtainCNodeAttrInTensorForm(prim, attr_proto);
      break;
    }
    case FORM_PARSE_NONE: {
      (void)prim->AddAttr(attr_name, kNone);
      break;
    }
    default:
      MS_LOG(ERROR) << "parse attr type don't support the ref_attr_name: " << ref_attr_name;
      return false;
  }

  if (type == FORM_PARSE_SCALAR && multi_value_map.size() != 0) {
    if (ref_attr_name.find("Tuple") != std::string::npos) {
      auto value_tuple_ptr = ParserScalarAttrValue<ValueTuple>(ref_attr_name, multi_value_map);
      if (value_tuple_ptr == nullptr) {
        // An element referenced by ref_attr_name was dropped, never store a null attribute.
        MS_LOG(ERROR) << "Failed to build the tuple value of the scalar-form attr, attr_proto:"
                      << attr_proto.DebugString();
        return false;
      }
      (void)prim->AddAttr(attr_name, value_tuple_ptr);
    } else {
      auto value_list_ptr = ParserScalarAttrValue<ValueList>(ref_attr_name, multi_value_map);
      if (value_list_ptr == nullptr) {
        MS_LOG(ERROR) << "Failed to build the list value of the scalar-form attr, attr_proto:"
                      << attr_proto.DebugString();
        return false;
      }
      (void)prim->AddAttr(attr_name, value_list_ptr);
    }
  }
  return true;
}

bool MSANFModelParser::ObtainValueNodeInTensorForm(const std::string &value_node_name,
                                                   const mind_ir::TensorProto &attr_tensor) {
  tensor::TensorPtr tensor_info = GenerateTensorPtrFromTensorProto(attr_tensor);
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << "Failed to get the tensor for ValueNode.";
    return false;
  }
  auto new_value_node = NewValueNode(MakeValue(tensor_info));
  MS_EXCEPTION_IF_NULL(new_value_node);
  auto tensor_abstract = tensor_info->ToAbstract();
  MS_EXCEPTION_IF_NULL(tensor_abstract);
  new_value_node->set_abstract(tensor_abstract);
  anfnode_build_map_[value_node_name] = new_value_node;
  return true;
}

bool MSANFModelParser::ObtainValueNodeInTupleTensorForm(const std::string &value_node_name,
                                                        const mind_ir::AttributeProto &attr_proto) {
  std::vector<tensor::TensorPtr> tensor_vec;
  for (int i = 0; i < attr_proto.tensors_size(); ++i) {
    auto tensor_info = GenerateTensorPtrFromTensorProto(attr_proto.tensors(i));
    if (tensor_info == nullptr) {
      MS_LOG(ERROR) << "Failed to obtain Tensor at index " << i << " for TupleTensor ValueNode.";
      return false;
    }
    tensor_vec.push_back(tensor_info);
  }
  auto value = MakeValue(tensor_vec);
  auto new_value_node = NewValueNode(value);
  new_value_node->set_abstract(value->ToAbstract());
  anfnode_build_map_[value_node_name] = new_value_node;
  return true;
}

bool MSANFModelParser::ObtainValueNodeInTypeForm(const std::string &value_node_name,
                                                 const mind_ir::TensorProto &attr_tensor) {
  const int attr_tensor_type = attr_tensor.data_type();
  auto iter = kDefaultValueSwitchMap.find(attr_tensor_type);
  if (iter == kDefaultValueSwitchMap.end()) {
    MS_LOG(ERROR) << "Obtain ValueNode attr in type-form has not support input type: " << attr_tensor_type;
    return false;
  }
  auto value = TypeIdToType(iter->second);
  auto new_value_node = NewValueNode(value);
  new_value_node->set_abstract(value->ToAbstract());
  anfnode_build_map_[value_node_name] = new_value_node;
  return true;
}

bool MSANFModelParser::ObtainValueNodeInNoneForm(const std::string &value_node_name) {
  auto new_value_node = NewValueNode(kNone);
  MS_EXCEPTION_IF_NULL(new_value_node);
  new_value_node->set_abstract(kNone->ToAbstract());
  anfnode_build_map_[value_node_name] = new_value_node;
  return true;
}

bool MSANFModelParser::ObtainValueNodeInMonadForm(const std::string &value_node_name,
                                                  const mind_ir::AttributeProto &attr_proto) {
  const std::string &ref_attr_name = attr_proto.ref_attr_name();
  if (ref_attr_name.find("UMonad") != std::string::npos) {
    auto monad_abs = kUMonad->ToAbstract();
    auto new_value_node = NewValueNode(kUMonad);
    MS_EXCEPTION_IF_NULL(new_value_node);
    new_value_node->set_abstract(monad_abs);
    anfnode_build_map_[value_node_name] = new_value_node;
  } else if (ref_attr_name.find("IOMonad") != std::string::npos) {
    auto monad_abs = kIOMonad->ToAbstract();
    auto new_value_node = NewValueNode(kIOMonad);
    MS_EXCEPTION_IF_NULL(new_value_node);
    new_value_node->set_abstract(monad_abs);
    anfnode_build_map_[value_node_name] = new_value_node;
  } else {
    return false;
  }
  return true;
}

ValuePtr MSANFModelParser::ObtainValueInDictionaryForm(const mind_ir::AttributeProto &attr_proto) {
  AttributeDepthGuard depth_guard(attribute_depth_);
  std::vector<std::pair<ValuePtr, ValuePtr>> key_values;
  for (int i = 0; i < attr_proto.values_size(); ++i) {
    const mind_ir::AttributeProto &key_value_proto = attr_proto.values(i);
    if (!key_value_proto.has_name()) {
      MS_LOG(INTERNAL_EXCEPTION) << "Dict type AttributeProto should has name as key of dictionary";
    }
    auto key = std::make_shared<abstract::AbstractScalar>(key_value_proto.name())->BuildValue();
    MS_EXCEPTION_IF_NULL(key);
    auto &values = key_value_proto.values();
    if (values.size() != 1) {
      MS_LOG(INTERNAL_EXCEPTION) << "Dict type AttributeProto should has exactly one value, but got " << values.size()
                                 << " value(s).";
    }
    auto &value = values[0];
    switch (value.type()) {
      case mind_ir::AttributeProto_AttributeType_TENSORS: {
        if (!CheckAttrHasTensor(value)) {
          return nullptr;
        }
        const mind_ir::TensorProto &tensor_proto = value.tensors(0);
        if (tensor_proto.has_raw_data()) {
          // For real tensor.
          tensor::TensorPtr tensor_info = GenerateTensorPtrFromTensorProto(tensor_proto);
          if (tensor_info == nullptr) {
            MS_LOG(ERROR) << "Failed to get the tensor for ValueNode.";
            return nullptr;
          }
          (void)key_values.emplace_back(std::make_pair(key, tensor_info));
        } else {
          // For data type.
          const int attr_tensor_type = tensor_proto.data_type();
          auto iter = kDefaultValueSwitchMap.find(attr_tensor_type);
          if (iter == kDefaultValueSwitchMap.end()) {
            MS_LOG(ERROR) << "Obtain ValueNode attr in type-form has not support input type: " << attr_tensor_type;
            return nullptr;
          }
          (void)key_values.emplace_back(std::make_pair(key, TypeIdToType(iter->second)));
        }
        break;
      }
      case mind_ir::AttributeProto_AttributeType_TUPLE:
      case mind_ir::AttributeProto_AttributeType_LIST: {
        auto sequence_value = ObtainValueInSequenceForm(value);
        if (sequence_value == nullptr) {
          MS_LOG(ERROR) << "Failed to get the sequence value";
          return nullptr;
        }
        (void)key_values.emplace_back(std::make_pair(key, sequence_value));
        break;
      }
      case mind_ir::AttributeProto_AttributeType_DICT: {
        auto dict_value = ObtainValueInDictionaryForm(value);
        if (dict_value == nullptr) {
          MS_LOG(ERROR) << "Failed to get the dictionary value";
          return nullptr;
        }
        (void)key_values.emplace_back(std::make_pair(key, dict_value));
        break;
      }
      default: {
        // For string and scalar.
        auto scalar_value = ParseAttrInScalarForm(value, 0);
        if (scalar_value == nullptr) {
          MS_LOG(ERROR) << "Failed to get the scalar for ValueNode.";
          return nullptr;
        }
        (void)key_values.emplace_back(std::make_pair(key, scalar_value));
      }
    }
  }
  return std::make_shared<ValueDictionary>(key_values);
}

ValuePtr MSANFModelParser::ObtainValueInSequenceForm(const mind_ir::AttributeProto &attr_proto) {
  AttributeDepthGuard depth_guard(attribute_depth_);
  std::vector<ValuePtr> vec;
  for (int i = 0; i < attr_proto.values_size(); ++i) {
    mind_ir::AttributeProto elem_attr_proto = attr_proto.values(i);
    switch (elem_attr_proto.type()) {
      case mind_ir::AttributeProto_AttributeType_TENSORS: {
        if (!CheckAttrHasTensor(elem_attr_proto)) {
          return nullptr;
        }
        mind_ir::TensorProto tensor_proto = elem_attr_proto.tensors(0);
        if (tensor_proto.has_raw_data()) {
          // For real tensor.
          tensor::TensorPtr tensor_info = GenerateTensorPtrFromTensorProto(tensor_proto);
          if (tensor_info == nullptr) {
            MS_LOG(ERROR) << "Failed to get the tensor for ValueNode.";
            return nullptr;
          }
          (void)vec.emplace_back(tensor_info);
        } else if (tensor_proto.name() == kQuantParam) {
          auto quantization_param_vector = GenerateQuantizationParam(tensor_proto);
          if (!quantization_param_vector.empty()) {
            (void)vec.emplace_back(quantization_param_vector[0]);
          }
        } else {
          // For data type.
          const int attr_tensor_type = tensor_proto.data_type();
          auto iter = kDefaultValueSwitchMap.find(attr_tensor_type);
          if (iter == kDefaultValueSwitchMap.end()) {
            MS_LOG(ERROR) << "Obtain ValueNode attr in type-form has not support input type: " << attr_tensor_type;
            return nullptr;
          }
          (void)vec.emplace_back(TypeIdToType(iter->second));
        }
        break;
      }
      case mind_ir::AttributeProto_AttributeType_TUPLE:
      case mind_ir::AttributeProto_AttributeType_LIST: {
        auto sequence_value = ObtainValueInSequenceForm(elem_attr_proto);
        if (sequence_value == nullptr) {
          MS_LOG(ERROR) << "Failed to get the sequence value";
          return nullptr;
        }
        (void)vec.emplace_back(sequence_value);
        break;
      }
      case mind_ir::AttributeProto_AttributeType_DICT: {
        auto dict_value = ObtainValueInDictionaryForm(elem_attr_proto);
        if (dict_value == nullptr) {
          MS_LOG(ERROR) << "Failed to get the dict value";
          return nullptr;
        }
        (void)vec.emplace_back(dict_value);
        break;
      }
      default: {
        // For string and scalar.
        auto scalar_value = ParseAttrInScalarForm(elem_attr_proto, 0);
        if (scalar_value == nullptr) {
          MS_LOG(ERROR) << "Failed to get the scalar for ValueNode.";
          return nullptr;
        }
        (void)vec.emplace_back(scalar_value);
      }
    }
  }
  auto type = attr_proto.type();
  ValuePtr value_sequence;
  if (type == mind_ir::AttributeProto_AttributeType_TUPLE) {
    value_sequence = std::make_shared<ValueTuple>(vec);
  } else if (type == mind_ir::AttributeProto_AttributeType_LIST) {
    value_sequence = std::make_shared<ValueList>(vec);
  } else {
    MS_LOG(INTERNAL_EXCEPTION) << "The attribute type should be tuple or list, but it is " << type;
  }

  return value_sequence;
}

ValuePtr MSANFModelParser::BuildValueFromAttributeProto(const mind_ir::AttributeProto &attr_proto) {
  switch (attr_proto.type()) {
    case mind_ir::AttributeProto_AttributeType_TENSORS: {
      if (!CheckAttrHasTensor(attr_proto)) {
        return nullptr;
      }
      const auto &tensor_proto = attr_proto.tensors(0);
      if (tensor_proto.has_raw_data()) {
        // For real tensor.
        tensor::TensorPtr tensor_info = GenerateTensorPtrFromTensorProto(tensor_proto);
        if (tensor_info == nullptr) {
          MS_LOG(ERROR) << "Failed to GenerateTensorPtrFromTensorProto.";
          return nullptr;
        }
        return MakeValue(tensor_info);
      } else {
        // For data type.
        const int attr_tensor_type = tensor_proto.data_type();
        auto iter = kDefaultValueSwitchMap.find(attr_tensor_type);
        if (iter == kDefaultValueSwitchMap.end()) {
          MS_LOG(ERROR) << "Obtain ValueNode attr in type-form has not support input type: " << attr_tensor_type;
          return nullptr;
        }
        return TypeIdToType(iter->second);
      }
    }
    case mind_ir::AttributeProto_AttributeType_NONE: {
      return kNone;
    }
    case mind_ir::AttributeProto_AttributeType_UMONAD: {
      return kUMonad;
    }
    case mind_ir::AttributeProto_AttributeType_IOMONAD: {
      return kIOMonad;
    }
    case mind_ir::AttributeProto_AttributeType_TUPLE:
    case mind_ir::AttributeProto_AttributeType_LIST: {
      return ObtainValueInSequenceForm(attr_proto);
    }
    case mind_ir::AttributeProto_AttributeType_CLASS_TYPE: {
      auto class_type = static_cast<std::string>(attr_proto.s());
      return std::make_shared<MindIRClassType>(class_type);
    }
    case mind_ir::AttributeProto_AttributeType_TYPE_NULL: {
      return kTypeNull;
    }
    case mind_ir::AttributeProto_AttributeType_NAME_SPACE: {
      auto name_space = static_cast<std::string>(attr_proto.s());
      return std::make_shared<MindIRNameSpace>(name_space);
    }
    case mind_ir::AttributeProto_AttributeType_SYMBOL: {
      auto symbol = static_cast<std::string>(attr_proto.s());
      return std::make_shared<MindIRSymbol>(symbol);
    }
    default: {
      return ObtainCNodeAttrInSingleScalarForm(attr_proto);
    }
  }
}

bool MSANFModelParser::GetAttrValueForValueNodeWithType(const std::string &value_node_name,
                                                        const mind_ir::AttributeProto &attr_proto) {
  auto value = BuildValueFromAttributeProto(attr_proto);
  if (value == nullptr) {
    MS_LOG(ERROR) << "Failed to build value from AttributeProto while building valuenode: " << value_node_name;
    return false;
  }
  auto abstract = value->ToAbstract();
  MS_EXCEPTION_IF_NULL(abstract);
  ValueNodePtr new_value_node = NewValueNode(value);
  MS_EXCEPTION_IF_NULL(new_value_node);
  new_value_node->set_abstract(abstract);
  anfnode_build_map_[value_node_name] = new_value_node;
  return true;
}

bool MSANFModelParser::GetAttrValueForValueNode(const std::string &value_node_name,
                                                const mind_ir::AttributeProto &attr_proto) {
  if (!attr_proto.has_ref_attr_name()) {
    MS_LOG(ERROR) << "CNode parse attr type has no ref_attr_name";
    return false;
  }
  const std::string &ref_attr_name = attr_proto.ref_attr_name();
  ParseForm type = GetParseFormType(ref_attr_name);
  ValueNodePtr new_value_node;
  mindspore::HashMap<std::string, ValuePtr> multi_value_map;
  switch (type) {
    case FORM_PARSE_TYPE: {
      if (!CheckAttrHasTensor(attr_proto)) {
        return false;
      }
      (void)ObtainValueNodeInTypeForm(value_node_name, attr_proto.tensors(0));
      break;
    }
    case FORM_PARSE_SCALAR: {
      if (ref_attr_name.find("value0") != std::string::npos) {
        auto res = ObtainCNodeAttrInSingleScalarForm(attr_proto);
        MS_EXCEPTION_IF_NULL(res);
        new_value_node = NewValueNode(res);
        MS_EXCEPTION_IF_NULL(new_value_node);
        new_value_node->set_abstract(res->ToAbstract());
        anfnode_build_map_[value_node_name] = new_value_node;
        break;
      }
      if (ref_attr_name.find("Tuple[]") != std::string::npos) {
        MS_LOG(INFO) << "Build Tuple() ValueNode for primitive.";
        ValuePtr res = MakeValue(std::vector<ValuePtr>{});
        new_value_node = NewValueNode(res);
        MS_EXCEPTION_IF_NULL(new_value_node);
        new_value_node->set_abstract(res->ToAbstract());
        anfnode_build_map_[value_node_name] = new_value_node;
        break;
      }
      if (ref_attr_name.find("Tuple[value") != std::string::npos && attr_proto.tensors_size() > 1) {
        MS_LOG(INFO) << "Build TupleTensor ValueNode for primitive.";
        (void)ObtainValueNodeInTupleTensorForm(value_node_name, attr_proto);
        break;
      }
      ObtainCNodeAttrInScalarForm(attr_proto, &multi_value_map);
      break;
    }
    case FORM_PARSE_TENSOR: {
      if (!CheckAttrHasTensor(attr_proto)) {
        return false;
      }
      (void)ObtainValueNodeInTensorForm(value_node_name, attr_proto.tensors(0));
      break;
    }
    case FORM_PARSE_NONE: {
      (void)ObtainValueNodeInNoneForm(value_node_name);
      break;
    }
    case FORM_PARSE_MONAD: {
      (void)ObtainValueNodeInMonadForm(value_node_name, attr_proto);
      break;
    }
    default:
      MS_LOG(ERROR) << "parse attr type don't support the ref_attr_name: " << ref_attr_name;
      return false;
  }
  if (type == FORM_PARSE_SCALAR && !multi_value_map.empty()) {
    if (ref_attr_name.find("Tuple") != std::string::npos) {
      auto value_tuple_ptr = ParserScalarAttrValue<ValueTuple>(ref_attr_name, multi_value_map);
      if (value_tuple_ptr == nullptr) {
        MS_LOG(ERROR) << "Failed to build the value of the ValueNode, attr_proto:" << attr_proto.DebugString()
                      << ", value_node_name:" << value_node_name;
        return false;
      }
      new_value_node = NewValueNode(value_tuple_ptr);
      new_value_node->set_abstract(value_tuple_ptr->ToAbstract());
    } else {
      auto value_list_ptr = ParserScalarAttrValue<ValueList>(ref_attr_name, multi_value_map);
      if (value_list_ptr == nullptr) {
        MS_LOG(ERROR) << "Failed to build the value of the ValueNode, attr_proto:" << attr_proto.DebugString()
                      << ", value_node_name:" << value_node_name;
        return false;
      }
      new_value_node = NewValueNode(value_list_ptr);
      new_value_node->set_abstract(value_list_ptr->ToAbstract());
    }
    anfnode_build_map_[value_node_name] = new_value_node;
  }
  return true;
}

bool MSANFModelParser::BuildValueNodeForFuncGraph(const mind_ir::NodeProto &node_proto) {
  if (node_proto.output_size() == 0) {
    MS_LOG(ERROR) << "The Proto output is empty.";
    return false;
  }
  const std::string &value_node_name = node_proto.output(0);
  if (node_proto.attribute_size() == 0) {
    MS_LOG(ERROR) << "The value node '" << value_node_name << "' has no attribute.";
    return false;
  }
  const mind_ir::AttributeProto &attr_proto = node_proto.attribute(0);
  if (attr_proto.has_ref_attr_name()) {
    return GetAttrValueForValueNode(value_node_name, attr_proto);
  }
  return GetAttrValueForValueNodeWithType(value_node_name, attr_proto);
}

mindspore::HashMap<std::string, abstract::AbstractBasePtr> MSANFModelParser::GetAbstractForNode(
  const mind_ir::AttributeProto &attr_proto) {
  mindspore::HashMap<std::string, abstract::AbstractBasePtr> kv;
  for (int i = 0; i < attr_proto.tensors_size(); ++i) {
    const mind_ir::TensorProto &attr_tensor = attr_proto.tensors(i);
    auto tensor_info = GetAbsTensorFromTensorProto(attr_tensor);
    (void)kv.emplace(attr_tensor.name(), tensor_info);
  }
  return kv;
}

AnfNodePtr MSANFModelParser::BuildOperatorNode(const mind_ir::NodeProto &node_proto) {
  const std::string kOperatorTypeFlag = std::string("REF::");
  const size_t kOpTypeFlagSize = kOperatorTypeFlag.length();
  const std::string &node_type = node_proto.op_type();
  MS_LOG(DEBUG) << "Process Operator:" << node_type;

  if (kUnsafeMindIROpTypes.find(node_type) != kUnsafeMindIROpTypes.end()) {
    MS_LOG(ERROR) << "Reject unsafe operator type '" << node_type
                  << "' from MindIR file. Operators that involve dynamic code execution are not allowed to be loaded "
                     "from MindIR files.";
    return nullptr;
  }
  // Operator maybe CNode,FuncGraph or Parameter.

  if (node_type.size() > kOpTypeFlagSize && node_type.substr(0, kOpTypeFlagSize) == kOperatorTypeFlag) {
    auto anfNode = GetAnfNode(node_type.substr(kOpTypeFlagSize));
    if (anfNode == nullptr) {
      MS_LOG(ERROR) << "Can't find the ref:" << node_type;
      return nullptr;
    }
    return anfNode;
  }

  // Operator is  primitive.
  std::shared_ptr<Primitive> prim;
  auto op_primc_fns = ops::OpPrimCRegister::GetInstance().GetPrimCMap();
  if (op_primc_fns.find(node_type) != op_primc_fns.end()) {
    prim = op_primc_fns[node_type]();
  } else {
    if (node_type.compare(0, strlen(kDoSignaturePrimitivePrefix), kDoSignaturePrimitivePrefix) == 0) {
      auto op_name = node_type.substr(strlen(kDoSignaturePrimitivePrefix));
      prim = std::make_shared<prim::DoSignaturePrimitive>(op_name, std::make_shared<Primitive>(op_name));
      MS_EXCEPTION_IF_NULL(prim);
      prim->set_instance_name(op_name);
    } else {
      MS_LOG(DEBUG) << "Special node_type: " << node_type;
      prim = std::make_shared<Primitive>(node_type);
      MS_EXCEPTION_IF_NULL(prim);
      prim->set_instance_name(node_type);
    }
  }
  prim->set_attr("is_load", MakeValue(true));
  return NewValueNodeWithAbstract(prim);
}

bool MSANFModelParser::SetEmptyTensorProtoCNodeAbstract(const AnfNodePtr &node_ptr) {
  auto primitive = GetCNodePrimitive(node_ptr);
  if (primitive != nullptr) {
    auto node_type = primitive->name();
    if (node_type == "UpdateState") {
      node_ptr->set_abstract(kUMonad->ToAbstract());
    } else if (node_type == "Depend") {
      node_ptr->set_abstract(kBool->ToAbstract());
    } else {
      auto cnode_ptr = node_ptr->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(cnode_ptr);
      AbstractBasePtrList elem;
      for (size_t index = 1; index < cnode_ptr->size(); ++index) {
        MS_EXCEPTION_IF_NULL(cnode_ptr);
        auto input = cnode_ptr->input(index);
        MS_EXCEPTION_IF_NULL(input);
        auto abs = input->abstract();
        if (abs != nullptr) {
          if (abs->GetValueTrack() == nullptr) {
            abs->set_value(kValueAny);
          }
          elem.push_back(abs);
        }
      }
      if (!elem.empty()) {
        node_ptr->set_abstract(std::make_shared<abstract::AbstractTuple>(elem));
      }
    }
  } else {
    MS_LOG(ERROR) << "Failed to get the abstract of node:" << node_ptr->DebugString();
    return false;
  }
  return true;
}

// Set CNode abstract.
void MSANFModelParser::SetCNodeAbstract(const mind_ir::AttributeProto &attr_proto, const CNodePtr &cnode_ptr) {
  if (attr_proto.has_ref_attr_name()) {
    if (!SetNodeAbstractFromAttrProto(attr_proto, cnode_ptr)) {
      MS_LOG(ERROR) << "Failed to get CNode abstract from proto.";
    }
  } else {
    auto abs = GetNodeAbstractFromAttrProtoWithType(attr_proto);
    cnode_ptr->set_abstract(abs);
  }
  if (cnode_ptr->abstract() == nullptr) {
    MS_LOG(INFO) << "Failed to Build CNode abstract from proto. CNode: " << cnode_ptr->ToString()
                 << " attr_proto: " << attr_proto.DebugString();
    node_abstract_protos_.push_back(std::pair(cnode_ptr, &attr_proto));
  }
}

CNodePtr MSANFModelParser::BuildCNodeForFuncGraph(const FuncGraphPtr &outputFuncGraph,
                                                  const mind_ir::NodeProto &node_proto) {
  MS_EXCEPTION_IF_NULL(outputFuncGraph);
  if (!node_proto.has_op_type()) {
    MS_LOG(ERROR) << "Get CNode op_type failed!";
    return nullptr;
  }
  if (node_proto.output_size() <= 0) {
    MS_LOG(ERROR) << "Get CNode out failed!";
    return nullptr;
  }
  const std::string &node_name = node_proto.output(0);
  MS_LOG(DEBUG) << "Process CNode: " << node_name;
  // Build inputs.
  std::vector<AnfNodePtr> inputs;
  auto operator_node = BuildOperatorNode(node_proto);
  if (operator_node == nullptr) {
    MS_LOG(ERROR) << "Build operator node " << node_name << " failed!";
    return nullptr;
  }
  inputs.push_back(operator_node);
  for (int i = 0; i < node_proto.input_size(); ++i) {
    auto anfNode = GetAnfNode(node_proto.input(i));
    if (anfNode == nullptr) {
      MS_LOG(ERROR) << node_name << " input " << i << node_proto.input(i) << "can't find in nodes have parsed";
      return nullptr;
    }
    inputs.push_back(anfNode);
  }

  CNodePtr cnode_ptr = outputFuncGraph->FuncGraph::NewCNode(inputs);
  MS_EXCEPTION_IF_NULL(cnode_ptr);
  if (anfnode_build_map_.count(node_name) > 0) {
    MS_LOG(INTERNAL_EXCEPTION) << "Duplicate CNode name: " << node_name;
  }
  const std::string &fullname_with_scope = node_proto.domain();
  string debug_info_name = ParseCNodeName(node_name);
  auto debug_info_ptr = std::make_shared<NodeDebugInfo>(debug_info_name);
  cnode_ptr->set_debug_info(debug_info_ptr);
  cnode_ptr->set_fullname_with_scope(fullname_with_scope);
  cnode_ptr->set_load_flag(true);
  anfnode_build_map_[node_name] = cnode_ptr;

  // Set Abstract and prim attr for CNode
  if (!SetCNodePrimAttrAndAbstract(node_proto, cnode_ptr)) {
    return nullptr;
  }
  if (!BuildAttrForCNode(cnode_ptr, node_proto)) {
    MS_LOG(ERROR) << "Failed build attr for node: " << cnode_ptr->DebugString()
                  << ", proto: " << node_proto.DebugString();
    return nullptr;
  }
  return cnode_ptr;
}

bool MSANFModelParser::BuildReturnForFuncGraph(const FuncGraphPtr &outputFuncGraph,
                                               const mind_ir::GraphProto &importProto) {
  MS_EXCEPTION_IF_NULL(outputFuncGraph);
  std::vector<AnfNodePtr> inputs;
  if (importProto.output_size() > 1) {
    inputs.push_back(NewValueNode(prim::kPrimMakeTuple));
    AbstractBasePtrList elem;
    for (int out_size = 0; out_size < importProto.output_size(); ++out_size) {
      const mind_ir::ValueInfoProto &output_node = importProto.output(out_size);
      const std::string &out_tuple = output_node.name();
      auto anfNode = GetAnfNode(out_tuple);
      if (anfNode == nullptr) {
        MS_LOG(ERROR) << "Miss return node: " << out_tuple;
        return false;
      }
      inputs.push_back(anfNode);
      elem.push_back(anfNode->abstract());
    }
    auto maketuple_ptr = outputFuncGraph->FuncGraph::NewCNode(inputs);
    MS_EXCEPTION_IF_NULL(maketuple_ptr);
    maketuple_ptr->set_abstract(std::make_shared<abstract::AbstractTuple>(elem));
    inputs.clear();
    inputs.push_back(NewValueNode(prim::kPrimReturn));
    inputs.push_back(maketuple_ptr);
    auto return_node = outputFuncGraph->FuncGraph::NewCNode(inputs);
    MS_EXCEPTION_IF_NULL(return_node);
    return_node->set_abstract(maketuple_ptr->abstract());
    return_node->set_load_flag(true);
    outputFuncGraph->set_return(return_node);
    MS_LOG(DEBUG) << "Construct funcgraph finined, all success.";
    return true;
  } else if (importProto.output_size() == 1) {
    auto graph_name = importProto.name();
    const auto &return_node_input0 = NewValueNode(prim::kPrimReturn);
    anfnode_build_map_[graph_name + kReturnPrimNode] = return_node_input0;
    inputs.push_back(return_node_input0);
    auto node_name = importProto.output(0).name();
    auto anf_node = GetAnfNode(node_name);
    if (anf_node == nullptr) {
      MS_LOG(ERROR) << "Miss return node: " << node_name;
      return false;
    }
    inputs.push_back(anf_node);
    anfnode_build_map_[node_name] = anf_node;
    auto return_node = outputFuncGraph->FuncGraph::NewCNode(inputs);
    MS_EXCEPTION_IF_NULL(return_node);
    return_node->set_abstract(anf_node->abstract());
    return_node->set_load_flag(true);
    outputFuncGraph->set_return(return_node);
    anfnode_build_map_[graph_name + kReturnNode] = return_node;
    MS_LOG(DEBUG) << "Construct funcgraph finined, all success!";
    return true;
  }

  return false;
}

bool MSANFModelParser::ImportNodesForGraph(const FuncGraphPtr &outputFuncGraph,
                                           const mind_ir::GraphProto &importProto) {
  MS_EXCEPTION_IF_NULL(outputFuncGraph);
  CNodePtr cnode_ptr = nullptr;
  for (int i = 0; i < importProto.node_size(); ++i) {
    const mind_ir::NodeProto &node_proto = importProto.node(i);
    if (is_kernel_graph_ && node_proto.output_size() > 0 && anfnode_build_map_.count(node_proto.output(0)) > 0) {
      continue;
    }
    const std::string &node_type = node_proto.op_type();
    if (node_type == kConstantValueNode) {
      if (!BuildValueNodeForFuncGraph(node_proto)) {
        MS_LOG(ERROR) << "Build ValueNode for funcgraph fail at index: " << i;
        return false;
      }
      continue;
    }
    cnode_ptr = BuildCNodeForFuncGraph(outputFuncGraph, node_proto);
    if (cnode_ptr == nullptr) {
      MS_LOG(ERROR) << "Build CNode for funcgraph fail at index: " << i;
      return false;
    }
  }
  return BuildReturnForFuncGraph(outputFuncGraph, importProto);
}

bool MSANFModelParser::BuildAttrForFuncGraph(const FuncGraphPtr &outputFuncGraph,
                                             const mind_ir::GraphProto &importProto) {
  for (auto i = 0; i < importProto.attribute_size(); ++i) {
    const mind_ir::AttributeProto &attr_proto = importProto.attribute(i);
    auto value = GetValueFromAttributeProto(attr_proto);
    if (value == nullptr) {
      MS_LOG(ERROR) << "Failed set func_graph attr to func_graph";
      return false;
    }
    outputFuncGraph->set_attr(attr_proto.name(), value);
  }
  return true;
}

bool MSANFModelParser::BuildFuncGraph(const FuncGraphPtr &output_graph, const mind_ir::GraphProto &import_proto) {
  MS_EXCEPTION_IF_NULL(output_graph);
  GraphDebugInfoPtr debug_info_ptr = output_graph->debug_info();
  MS_EXCEPTION_IF_NULL(debug_info_ptr);
  if (import_proto.has_name()) {
    debug_info_ptr->set_name(import_proto.name());
  } else {
    MS_LOG(ERROR) << "FuncGraph under converting has not name!";
    return false;
  }
  if (import_proto.has_bprop_hash()) {
    output_graph->set_bprop_hash(import_proto.bprop_hash());
  }

  if (import_proto.has_bprop_filepath()) {
    output_graph->set_bprop_filepath(import_proto.bprop_filepath());
  }
  if (!BuildAttrForFuncGraph(output_graph, import_proto)) {
    MS_LOG(ERROR) << "Build attribute for graph fail!";
    return false;
  }
  if (!ImportParametersForGraph(output_graph, import_proto)) {
    MS_LOG(ERROR) << "Import parameters for graph fail!";
    return false;
  }
  if (!ImportMapParametersForGraph(output_graph, import_proto)) {
    MS_LOG(ERROR) << "Import map parameters for graph failed!";
    return false;
  }
  if (!ImportNodesForGraph(output_graph, import_proto)) {
    MS_LOG(ERROR) << "Import nodes for graph failed! " << import_proto.has_name();
    return false;
  }

  if (output_graph->has_flag(FUNC_GRAPH_FLAG_CELL_REUSE)) {
    auto cell_reuse_level = CellReuseLevel::kLazyInline;
    const auto &value = common::GetConfigValue("MS_DEV_RUNTIME_CONF", "inline");
    if ((value == "False") || (value == "false")) {
      cell_reuse_level = CellReuseLevel::kNoInline;
    }

    auto context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(context);
    context->SetCellReuseLevel(cell_reuse_level);
  }
  output_graph->set_reserved(true);
  return true;
}

bool MSANFModelParser::SetValueForTopGraphParameter(const FuncGraphPtr &topGraph,
                                                    const std::map<std::string, ValuePtr> &weights) {
  size_t fv_param_count = 0;
  auto parameters = topGraph->parameters();
  for (int64_t i = SizeToLong(parameters.size()) - 1; i >= 0; --i) {
    auto parameter = parameters[i]->cast<ParameterPtr>();
    if (parameter == nullptr) {
      MS_LOG(ERROR) << "AnfNode " << parameters[i]->DebugString() << " should be Parameter.";
      return false;
    }
    auto type = parameter->Type();
    if (type == nullptr) {
      MS_LOG(ERROR) << "Parameter " << parameter->DebugString() << " has no type.";
      return false;
    }
    if (!type->isa<RefType>()) {
      break;
    }
    auto parameter_name = parameter->name();
    auto weights_iter = weights.find(parameter_name);
    if (weights_iter == weights.end()) {
      MS_LOG(INFO) << "Find initial weight value for " << parameter_name << " failed.";
      continue;
    }
    parameter->set_default_param(weights_iter->second);
    fv_param_count++;
  }
  topGraph->set_fv_param_count(fv_param_count);
  return true;
}

void MSANFModelParser::BuildCNodeAbstract(const AnfNodePtr &node, const mind_ir::AttributeProto *proto) {
  if (node->isa<CNode>()) {
    const auto &cnode = node->cast<CNodePtr>();
    SetCNodeAbstract(*(proto), cnode);
  } else if (node->isa<Parameter>()) {
    auto abs = GetNodeAbstractFromAttrProtoWithType(*(proto));
    if (abs == nullptr) {
      node_abstract_protos_.push_back(std::pair(node, proto));
      MS_LOG(ERROR) << "Failed to get abstract for input node " << node->DebugString()
                    << " from attr_proto:" << proto->DebugString();
    }
    node->set_abstract(abs);
  } else {
    MS_LOG(ERROR) << "Trying to rebuild unexpected node: " << node->DebugString();
  }
}

void MSANFModelParser::TrytoBuildCNodeAbstract() {
  std::map<AnfNodePtr, int> visited_times;
  constexpr int kMaxCount = 3;
  while (!node_abstract_protos_.empty()) {
    auto &item = node_abstract_protos_.front();
    const auto &node = item.first;
    const mind_ir::AttributeProto *proto = item.second;
    auto &count = visited_times[node];
    if (count++ > kMaxCount) {
      abstract_valid_ = false;
      MS_LOG(ERROR) << "Parse CNode: " << node->ToString() << " abstract error: " << item.second->DebugString();
    } else {
      BuildCNodeAbstract(node, proto);
    }
    node_abstract_protos_.pop_front();
  }
}

bool ParseVersion(const std::string &version_str, int32_t *major, int32_t *minor) {
  if (version_str.empty()) {
    return false;
  }

  std::vector<std::string> parts;
  size_t start = 0;
  size_t end = version_str.find('.');
  while (end != std::string::npos) {
    parts.push_back(version_str.substr(start, end - start));
    start = end + 1;
    end = version_str.find('.', start);
  }
  parts.push_back(version_str.substr(start));
  constexpr size_t kMinVersionParts = 2;
  if (parts.size() < kMinVersionParts) {
    return false;
  }
  try {
    *major = std::stoi(parts[0]);
    *minor = std::stoi(parts[1]);
    return true;
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "Failed to parse version string: " << version_str << ", error: " << e.what();
    return false;
  }
}

void CheckAndWarnMindIRVersion(const mind_ir::ModelProto &model_proto) {
  std::string loaded_version;
  if (model_proto.has_ir_version()) {
    loaded_version = model_proto.ir_version();
  } else {
    loaded_version = kLegacyMindIRVersion;
    MS_LOG(DEBUG) << "Loaded legacy MindIR without version info, using version: " << kLegacyMindIRVersion;
  }

  int32_t loaded_major;
  int32_t loaded_minor;
  int32_t current_major;
  int32_t current_minor;
  if (!ParseVersion(loaded_version, &loaded_major, &loaded_minor) ||
      !ParseVersion(kCurrentMindIRVersion, &current_major, &current_minor)) {
    MS_LOG(ERROR) << "Failed to parse MindIR version, compatibility check skipped.";
    return;
  }
  if (loaded_major != current_major) {
    MS_LOG(WARNING) << "Loaded MindIR version is " << loaded_version
                    << ", but current MindSpore supported MindIR major version is " << std::to_string(current_major)
                    << ". Cross-major version compatibility is not guaranteed, which may cause model load failure or "
                       "functional errors.";
    return;
  }
  if (loaded_minor > current_minor) {
    MS_LOG(WARNING) << "Loaded MindIR version is " << loaded_version
                    << ", which is higher than current supported minor version " << kCurrentMindIRVersion
                    << ". The model may rely on new features not supported by the current framework, which may cause "
                       "functional errors.";
    return;
  }
  MS_LOG(DEBUG) << "Loaded MindIR version " << loaded_version << " is compatible with current version "
                << kCurrentMindIRVersion;
}

bool CheckMindIRVseriosn(const mind_ir::ModelProto &model_proto) {
  if (model_proto.has_mind_ir_version()) {
    auto mind_ir_version = model_proto.mind_ir_version();
    if (mind_ir_version >= 2) {
      return true;
    }
  }
  return false;
}

FuncGraphPtr MSANFModelParser::Parse(const mind_ir::ModelProto &model_proto,
                                     const std::map<std::string, ValuePtr> &weights,
                                     mindspore::HashMap<std::string, AnfNodePtr> *name_to_node) {
  CheckAndWarnMindIRVersion(model_proto);
  if (IsLite()) {
    abstract_valid_ = true;
  }
  if (name_to_node) {
    anfnode_build_map_ = *name_to_node;
  }
  for (int i = 0; i < model_proto.primitives_size(); ++i) {
    if (!BuildPrimitiveNode(model_proto.primitives(i))) {
      MS_LOG(ERROR) << "Parse primitives info for pb file failed! " << model_proto.primitives(i).DebugString();
      return nullptr;
    }
  }
  FuncGraphPtr dstGraph = std::make_shared<FuncGraph>();
  const mind_ir::GraphProto &graphBuild = model_proto.graph();

  // Forward declare FuncGraph name
  // Compatible with the previous proto.
  if (graphBuild.has_name()) {
    anfnode_build_map_[graphBuild.name()] = NewValueNodeWithAbstract(dstGraph);
  }
  for (int i = 0; i < model_proto.functions_size(); ++i) {
    FuncGraphPtr graph = std::make_shared<FuncGraph>();
    const auto &graph_proto = model_proto.functions(i);
    if (!graph_proto.has_name()) {
      MS_LOG(ERROR) << "The function has not a name. Please export mindIR again. ";
      return nullptr;
    }
    if (anfnode_build_map_.count(graph_proto.name()) > 0) {
      MS_LOG(ERROR) << "There is a duplication function graph name: " << graph_proto.name();
      return nullptr;
    }
    anfnode_build_map_[graph_proto.name()] = NewValueNodeWithAbstract(graph);
  }

  // Parser the proto.
  if (!BuildFuncGraph(dstGraph, graphBuild)) {
    MS_LOG(ERROR) << "Build funcgraph failed!";
    return nullptr;
  }

  bool generated_from_mindir_with_prim_func = CheckMindIRVseriosn(model_proto);
  dstGraph->set_flag("generated_from_mindir_with_prim_func", generated_from_mindir_with_prim_func);
  MS_LOG(DEBUG) << "Parse pb to build FuncGraph Success! graph: " << graphBuild.name() << ": " << dstGraph.get();
  top_graph_ = dstGraph;
  for (int i = 0; i < model_proto.functions_size(); ++i) {
    const auto &graph_proto = model_proto.functions(i);
    FuncGraphPtr graph = GetValueNode<FuncGraphPtr>(anfnode_build_map_[graph_proto.name()]);
    if (!BuildFuncGraph(graph, graph_proto)) {
      MS_LOG(ERROR) << "Build funcgraph failed!";
      return nullptr;
    }
    graph->set_flag("generated_from_mindir_with_prim_func", generated_from_mindir_with_prim_func);
    MS_LOG(DEBUG) << "Parse pb to build FuncGraph Success! graph: " << graph_proto.name() << ": " << graph.get();
  }
  TrytoBuildCNodeAbstract();
  if (!weights.empty() && !SetValueForTopGraphParameter(dstGraph, weights)) {
    MS_LOG(ERROR) << "Set value for top graph fail.";
    return nullptr;
  }
  if (name_to_node) {
    *name_to_node = anfnode_build_map_;
  }
  // Release resource
  anfnode_build_map_.clear();
  attribute_graphs_.clear();
  // Correct the null abstract for compatibility with previous versions.
  if (!abstract_valid_ && weights.empty()) {
    CorrectFuncGraph(dstGraph);
  }
  return dstGraph;
}

bool MSANFModelParser::BuildPrimitiveNodeFromProto(const mind_ir::ModelProto &model_proto) {
  // GraphKernel contains attribute with graph, so build other primitives first, than deal with the GraphKernels.
  // Deferred abstracts borrow attributes from the model, so do not copy the primitives here.
  std::vector<int> graph_kernel_prim_indices;
  for (int i = 0; i < model_proto.primitives_size(); ++i) {
    auto prim_name = model_proto.primitives(i).name();
    if (prim_name.find("GraphKernel") == 0 || prim_name.find("_packet") != std::string::npos) {
      graph_kernel_prim_indices.push_back(i);
    } else if (!BuildPrimitiveNode(model_proto.primitives(i))) {
      MS_LOG(ERROR) << "Parse primitives info for pb file failed! " << prim_name;
      return false;
    }
  }
  for (int index : graph_kernel_prim_indices) {
    const auto &proto = model_proto.primitives(index);
    if (!BuildPrimitiveNode(proto)) {
      MS_LOG(ERROR) << "Parse primitives info for pb file failed! " << proto.DebugString();
      return false;
    }
  }

  return true;
}

bool MSANFModelParser::BuildParamsAndAttrs(const FuncGraphPtr &graph, const mind_ir::GraphProto &proto) {
  MS_EXCEPTION_IF_NULL(graph);
  if (!proto.has_name()) {
    MS_LOG(ERROR) << "KernelGraph under converting has not name!";
    return false;
  }
  GraphDebugInfoPtr debug_info_ptr = graph->debug_info();
  MS_EXCEPTION_IF_NULL(debug_info_ptr);
  debug_info_ptr->set_name(proto.name());
  if (!BuildAttrForFuncGraph(graph, proto)) {
    MS_LOG(ERROR) << "Build attribute for graph fail!";
    return false;
  }
  if (!ImportParametersForGraph(graph, proto)) {
    MS_LOG(ERROR) << "Import parameters for graph fail!";
    return false;
  }
  if (!ImportMapParametersForGraph(graph, proto)) {
    MS_LOG(ERROR) << "Import map parameters for graph failed!";
    return false;
  }
  return true;
}

bool MSANFModelParser::BuildValueNodes(const mind_ir::ModelProto &model_proto) {
  const mind_ir::GraphProto &proto = model_proto.graph();
  for (int i = 0; i < proto.node_size(); ++i) {
    const mind_ir::NodeProto &node_proto = proto.node(i);
    if (node_proto.op_type() == kConstantValueNode && !BuildValueNodeForFuncGraph(node_proto)) {
      MS_LOG(ERROR) << "Build value node failed for "
                    << (node_proto.output_size() > 0 ? node_proto.output(0) : "node index " + std::to_string(i));
      return false;
    }
  }

  for (int i = 0; i < model_proto.functions_size(); ++i) {
    const auto &graph_proto = model_proto.functions(i);
    if (!graph_proto.has_name()) {
      continue;
    }
    for (int j = 0; j < graph_proto.node_size(); ++j) {
      const mind_ir::NodeProto &node_proto = graph_proto.node(j);
      if (node_proto.op_type() == kConstantValueNode && !BuildValueNodeForFuncGraph(node_proto)) {
        MS_LOG(WARNING) << "Build value node failed for "
                        << (node_proto.output_size() > 0 ? node_proto.output(0) : "node index " + std::to_string(j));
      }
    }
  }
  return true;
}

bool MSANFModelParser::Parse(const mind_ir::ModelProto &model_proto, const std::vector<FuncGraphPtr> &graphs,
                             mindspore::HashMap<std::string, AnfNodePtr> *name_to_node) {
  is_kernel_graph_ = graphs.front()->type_name() == kKernelGraphTypeName;
  if (name_to_node) {
    anfnode_build_map_ = *name_to_node;
  }

  // Build value node first
  if (!BuildValueNodes(model_proto)) {
    return false;
  }

  if (!BuildPrimitiveNodeFromProto(model_proto)) {
    return false;
  }

  const mind_ir::GraphProto &graph_build = model_proto.graph();
  const auto &root = FindGraphByName(graphs, graph_build.name());
  MS_EXCEPTION_IF_NULL(root);
  anfnode_build_map_[graph_build.name()] = NewValueNodeWithAbstract(root);
  top_graph_ = root;
  if (!BuildParamsAndAttrs(root, graph_build)) {
    MS_LOG(ERROR) << "Build funcgraph params and attrs failed.";
    return false;
  }
  for (int i = 0; i < model_proto.functions_size(); ++i) {
    const auto &graph_proto = model_proto.functions(i);
    if (!graph_proto.has_name()) {
      MS_LOG(ERROR) << "The function has not a name. Please export mindIR again. ";
      return false;
    }
    const auto &graph_name = graph_proto.name();
    if (anfnode_build_map_.count(graph_name) > 0) {
      MS_LOG(ERROR) << "There is a duplication function graph name: " << graph_proto.name();
      return false;
    }
    const auto &graph = FindGraphByName(graphs, graph_name);
    MS_EXCEPTION_IF_NULL(graph);
    auto debug_info = graph->debug_info();
    debug_info->set_name(graph_name);
    anfnode_build_map_[graph_name] = NewValueNodeWithAbstract(graph);
    if (!BuildParamsAndAttrs(graph, graph_proto)) {
      MS_LOG(ERROR) << "Build funcgraph params and attrs failed.";
      return false;
    }
  }

  // Parser the proto.
  if (!ImportNodesForGraph(root, graph_build)) {
    MS_LOG(ERROR) << "Build funcgraph " << graph_build.name() << " value node and cnode failed.";
    return false;
  } else {
    MS_LOG(DEBUG) << "Parse pb to build FuncGraph Success! graph: " << graph_build.name();
  }
  std::map<std::string, mind_ir::GraphProto> sorted_proto;
  std::for_each(model_proto.functions().begin(), model_proto.functions().end(),
                [&sorted_proto](const auto &proto) { sorted_proto[proto.name()] = proto; });
  for (const auto &[name, proto] : sorted_proto) {
    FuncGraphPtr graph = GetValueNode<FuncGraphPtr>(anfnode_build_map_[name]);
    if (!ImportNodesForGraph(graph, proto)) {
      MS_LOG(ERROR) << "Build funcgraph: " << name << "'s value_node and cnode failed.";
      return false;
    } else {
      MS_LOG(INFO) << "Build FuncGraph Success! graph: " << name;
    }
  }
  TrytoBuildCNodeAbstract();
  if (name_to_node) {
    *name_to_node = anfnode_build_map_;
  }
  // Release resource
  anfnode_build_map_.clear();
  attribute_graphs_.clear();
  return true;
}

const LayoutMap MSANFModelParser::ParseLayout(const mind_ir::ModelProto &model_proto) {
  LayoutMap ret;
  mind_ir::ParallelProto parallel_proto = model_proto.parallel();
  for (int i = 0; i < parallel_proto.layout_size(); ++i) {
    const mind_ir::LayoutProto &layout_proto = parallel_proto.layout(i);
    LayoutPtr cur_layout = std::make_shared<Layout>();
    const std::string name = layout_proto.name();
    std::vector<int64_t> device_arrangement;
    for (int num = 0; num < layout_proto.device_arrangement_int_size(); ++num) {
      (void)device_arrangement.emplace_back(layout_proto.device_arrangement_int(num));
    }
    std::vector<int64_t> tensor_map;
    for (int num = 0; num < layout_proto.tensor_map_int_size(); ++num) {
      (void)tensor_map.emplace_back(layout_proto.tensor_map_int(num));
    }
    std::vector<int64_t> slice_shape;
    for (int num = 0; num < layout_proto.slice_shape_int_size(); ++num) {
      (void)slice_shape.emplace_back(layout_proto.slice_shape_int(num));
    }
    int64_t field_size = layout_proto.field_size();
    bool uniform_spilt = layout_proto.uniform_split();
    const std::string opt_shard_group = layout_proto.opt_shard_group();

    cur_layout->set_device_arrangement(device_arrangement);
    cur_layout->set_tensor_map(tensor_map);
    cur_layout->set_slice_shape(slice_shape);
    cur_layout->set_field_size(field_size);
    cur_layout->set_uniform_split(uniform_spilt);
    cur_layout->set_opt_shard_group(opt_shard_group);

    // Check optional field for backward compatibility.
    if (layout_proto.has_pipeline_shared()) {
      bool pipeline_shared = layout_proto.pipeline_shared();
      bool is_send = layout_proto.is_send();
      int64_t peer_rank = layout_proto.peer_rank();
      int64_t sr_tag = layout_proto.sr_tag();

      cur_layout->set_pipeline_shared(pipeline_shared);
      cur_layout->set_is_send(is_send);
      cur_layout->set_peer_rank(peer_rank);
      cur_layout->set_sr_tag(sr_tag);
    }

    std::vector<int64_t> opt_shard_slice_shape;
    for (int num = 0; num < layout_proto.opt_shard_slice_shape_int_size(); ++num) {
      (void)opt_shard_slice_shape.emplace_back(layout_proto.opt_shard_slice_shape_int(num));
    }
    cur_layout->set_opt_shard_slice_shape(opt_shard_slice_shape);
    ret[name] = cur_layout;
  }
  return ret;
}

AnfNodePtr MSANFModelParser::GetAnfNode(const std::string &node_name) {
  if (node_name.find("MetaFuncGraph::") == 0) {
    auto fg_name = node_name.substr(std::string("MetaFuncGraph::").length());
    auto mindir_meta_fg = std::make_shared<MindIRMetaFuncGraph>(fg_name);
    return NewValueNode(mindir_meta_fg);
  }
  if (node_name.find("ClassType::") == 0) {
    auto class_type = node_name.substr(std::string("ClassType::").length());
    auto mindir_class_type = std::make_shared<MindIRClassType>(class_type);
    return NewValueNode(mindir_class_type);
  }
  auto it = anfnode_build_map_.find(node_name);
  if (it == anfnode_build_map_.end()) {
    return nullptr;
  }
  // The FunctionGraph node can't been shared.
  FuncGraphPtr func_graph_ptr = GetValueNode<FuncGraphPtr>(it->second);
  if (func_graph_ptr != nullptr) {
    auto node = NewValueNode(func_graph_ptr);
    node->set_abstract(func_graph_ptr->ToAbstract());
    return node;
  } else {
    return it->second;
  }
}

bool MSANFModelParser::BuildPrimitiveNode(const mind_ir::PrimitiveProto &primitive_proto) {
  static auto op_primc_fns = ops::OpPrimCRegister::GetInstance().GetPrimCMap();
  auto &prim_type = primitive_proto.op_type();
  const auto &type = primitive_proto.prim_type();
  std::shared_ptr<Primitive> prim;

  auto it = op_primc_fns.find(prim_type);
  if (it != op_primc_fns.end()) {
    prim = it->second();
  } else {
    if (prim_type.compare(0, strlen(kDoSignaturePrimitivePrefix), kDoSignaturePrimitivePrefix) == 0) {
      auto op_name = prim_type.substr(strlen(kDoSignaturePrimitivePrefix));
      prim = std::make_shared<prim::DoSignaturePrimitive>(op_name, std::make_shared<Primitive>(op_name));
    } else {
      prim = std::make_shared<Primitive>(prim_type);
    }
  }
  if (type == mind_ir::PrimitiveProto_PrimType_PRIMITIVE_FUNCTION) {
    MS_LOG(DEBUG) << "PrimitiveFunction special node_type: " << prim_type;
    prim->AddAttr("primitive_function", MakeValue(true));
  }

  if (primitive_proto.has_instance_name()) {
    prim->set_instance_name(primitive_proto.instance_name());
  }

  // Set primitive view inplace attributes
  auto op_name = prim->name();
  if (mindspore::ops::IsPrimitiveFunction(op_name)) {
    auto op_def = mindspore::ops::GetOpDef(op_name);
    MS_EXCEPTION_IF_NULL(op_def);
    auto signatures = op_def->signatures_;
    std::vector<size_t> rw_write_input_indexes;
    for (size_t i = 0; i < signatures.size(); ++i) {
      if (signatures[i].rw == SignatureEnumRW::kRWWrite) {
        (void)rw_write_input_indexes.emplace_back(i);
        prim->set_inplace_prim(true);
      }
    }
    auto inplace_input_indexes = prim->GetInplaceIndexes();
    prim->set_inplace_input_indexes(inplace_input_indexes);
    prim->set_rw_write_input_indexes(rw_write_input_indexes);
    prim->set_graph_view_prim(op_def->is_graph_view_);
    if (prim->inplace_prim() || prim->graph_view_prim()) {
      prim->set_attr(GRAPH_FLAG_SIDE_EFFECT_MEM, MakeValue(true));
    }
  }

  // Set primitive attributes
  auto prim_to_add_attr = GetValueWithoutDoSignature(prim)->cast<PrimitivePtr>();
  MS_EXCEPTION_IF_NULL(prim_to_add_attr);
  prim_to_add_attr->set_attr("is_load", MakeValue(true));
  for (int i = 0; i < primitive_proto.attribute_size(); ++i) {
    const mind_ir::AttributeProto &attr_proto = primitive_proto.attribute(i);
    if (!SetPrimitiveAttrWithType(prim_to_add_attr, attr_proto)) {
      MS_LOG(ERROR) << "Parse prim: " << prim->ToString() << " attributes error: " << attr_proto.DebugString();
      return false;
    }
  }
  if (anfnode_build_map_.count(primitive_proto.name()) > 0) {
    MS_LOG(ERROR) << "There is a duplication primitive instance name: " << primitive_proto.name();
    return false;
  }
  anfnode_build_map_[primitive_proto.name()] = NewValueNodeWithAbstract(prim);
  return true;
}

abstract::AbstractBasePtr MSANFModelParser::BuildAbstractFunction(const mind_ir::AttributeProto &attr_proto) {
  switch (attr_proto.type()) {
    case mind_ir::AttributeProto_AttributeType_PRIMITIVECLOSURE:
    case mind_ir::AttributeProto_AttributeType_FUNCGRAPHCLOSURE: {
      auto func_node = GetAnfNode(attr_proto.s());
      if (func_node == nullptr) {
        FuncGraphPtr dummy_graph = std::make_shared<FuncGraph>();
        MS_LOG(DEBUG) << "Failed to get function graph closure: " << attr_proto.DebugString();
        return dummy_graph->ToAbstract();
      }
      return func_node->abstract();
    }
    case mind_ir::AttributeProto_AttributeType_PARTIALCLOSURE: {
      auto anf_node = GetAnfNode(attr_proto.s());
      if (anf_node == nullptr) {
        return nullptr;
      }
      auto partial_node = anf_node->cast<CNodePtr>();
      MS_EXCEPTION_IF_NULL(partial_node);
      if (!IsPrimitiveCNode(partial_node, prim::kPrimPartial)) {
        MS_LOG(INTERNAL_EXCEPTION) << "Not partial CNode, but got " << partial_node->DebugString();
      }
      AbstractBasePtrList args_spec_list;
      auto &inputs = partial_node->inputs();
      const size_t kPartial_args_begin_pos = 2;
      const size_t kPartial_fn_pos = 1;
      if (inputs.size() < kPartial_args_begin_pos) {
        MS_LOG(ERROR) << "The input size of Partial node is expected to be greater or equal than "
                      << kPartial_args_begin_pos << ", but got " << inputs.size()
                      << ", node: " << partial_node->DebugString();
        return nullptr;
      }
      (void)std::transform(inputs.begin() + kPartial_args_begin_pos, inputs.end(), std::back_inserter(args_spec_list),
                           [](const AnfNodePtr &arg) -> AbstractBasePtr { return arg->abstract(); });
      auto &op_node = inputs[kPartial_fn_pos];
      MS_EXCEPTION_IF_NULL(op_node);
      abstract::AbstractFuncAtomPtr fn;
      if (op_node->abstract() != nullptr) {
        fn = op_node->abstract()->cast<abstract::AbstractFuncAtomPtr>();
        if (fn == nullptr) {
          MS_LOG(DEBUG) << "Can't get the abstract of partial node: " << op_node->ToString();
          FuncGraphPtr fg = GetValueNode<FuncGraphPtr>(op_node);
          if (fg == nullptr) {
            MS_LOG(INTERNAL_EXCEPTION) << "partial_node: " << partial_node->DebugString()
                                       << ", op_node: " << op_node->DebugString() << ", "
                                       << op_node->abstract()->ToString();
          }
          fn = fg->ToAbstract()->cast<abstract::AbstractFuncAtomPtr>();
        }
      } else {
        MS_LOG(DEBUG) << "Can't get the abstract of partial node: " << op_node->ToString();
        FuncGraphPtr fg = GetValueNode<FuncGraphPtr>(op_node);
        MS_EXCEPTION_IF_NULL(fg);
        fn = fg->ToAbstract()->cast<abstract::AbstractFuncAtomPtr>();
      }
      return std::make_shared<abstract::PartialAbstractClosure>(fn, args_spec_list, partial_node);
    }
    case mind_ir::AttributeProto_AttributeType_UNIONFUNCCLOSURE: {
      abstract::AbstractFuncAtomPtrList func_list;
      for (int index = 0; index < attr_proto.values_size(); index++) {
        auto &item_proto = attr_proto.values(index);
        auto item_abstract = BuildAbstractFunction(item_proto);
        if (item_abstract == nullptr) {
          MS_LOG(INFO) << "Can't get the abstract of function union closure: " << item_proto.DebugString();
          return nullptr;
        }
        (void)func_list.emplace_back(item_abstract->cast<abstract::AbstractFuncAtomPtr>());
      }
      return std::make_shared<abstract::AbstractFuncUnion>(func_list);
    }
    default: {
      MS_LOG(ERROR) << "Not support function abstract: " << attr_proto.DebugString();
      return nullptr;
    }
  }
}

void MSANFModelParser::CorrectFuncGraph(const FuncGraphPtr &root) {
  MS_LOG(DEBUG) << "Begin to correct the funcgraph.";
  MS_EXCEPTION_IF_NULL(root);
  auto inputs = root->get_inputs();
  auto valid =
    std::all_of(inputs.begin(), inputs.end(), [](const AnfNodePtr &arg) -> bool { return arg->abstract() != nullptr; });
  if (valid) {
    (void)ValidMindir(root);
  } else {
    MS_LOG(INFO) << "There are some nullptr of abstract in the top function graph parameters." << root->DumpText();
  }
  MS_LOG(DEBUG) << "End to correct the funcgraph.";
}

bool MSANFModelParser::BuildAttrForCNode(const CNodePtr &cnode, const mind_ir::NodeProto &node_proto) {
  for (auto i = 0; i < node_proto.node_attr_size(); ++i) {
    const auto &attr_proto = node_proto.node_attr(i);
    auto value = GetValueFromAttributeProto(attr_proto);
    if (value == nullptr) {
      MS_LOG(ERROR) << "Failed set func_graph attr to func_graph";
      return false;
    }
    cnode->AddAttr(attr_proto.name(), value);
  }
  for (auto i = 0; i < node_proto.primal_attr_size(); ++i) {
    const auto &attr_proto = node_proto.primal_attr(i);
    auto value = GetValueFromAttributeProto(attr_proto);
    if (value == nullptr) {
      MS_LOG(ERROR) << "Failed set func_graph attr to func_graph";
      return false;
    }
    cnode->AddPrimalAttr(attr_proto.name(), value);
  }
  return true;
}

bool get_all_files(const std::string &dir_in, std::vector<std::string> *files, size_t depth = 0) {
  if (dir_in.empty()) {
    return false;
  }
  if (depth >= kVarDirMaxDepth) {
    MS_LOG(ERROR) << "Directory scan depth exceeds limit: " << kVarDirMaxDepth << ", dir: " << dir_in;
    return false;
  }
  struct stat s;
  int ret = stat(dir_in.c_str(), &s);
  if (ret != 0) {
    MS_LOG(ERROR) << "stat error, ret is : " << ret;
    return false;
  }
  if (!S_ISDIR(s.st_mode)) {
    return false;
  }
  DIR *open_dir = opendir(dir_in.c_str());
  if (open_dir == nullptr) {
    MS_LOG(EXCEPTION) << "open dir " << dir_in.c_str() << " failed";
  }
  dirent *p = nullptr;
  while ((p = readdir(open_dir)) != nullptr) {
    if (p->d_name[0] == '.') {
      continue;
    }
    std::string name = dir_in + std::string("/") + std::string(p->d_name);
    // One no-follow call classifies the entry; separate IsSymlink() + stat() calls leave
    // a TOCTOU window where an entry swapped to a symlink in between can pass both checks.
    auto entry_type = GetDirEntryType(name);
    if (entry_type == DirEntryType::kSymlink) {
      MS_LOG(WARNING) << "Skip symbolic link in variables directory: " << name;
      continue;
    }
    if (entry_type == DirEntryType::kError) {
      MS_LOG(ERROR) << "stat error, dir: " << name;
      closedir(open_dir);
      return false;
    }
    if (entry_type == DirEntryType::kDir) {
      if (!get_all_files(name, files, depth + 1)) {
        MS_LOG(ERROR) << "Get files failed, dir: " << name;
        closedir(open_dir);
        return false;
      }
    } else if (entry_type == DirEntryType::kFile) {
      files->push_back(name);
    }
  }
  closedir(open_dir);
  return true;
}

int endsWith(const string s, const string sub) { return s.rfind(sub) == (s.length() - sub.length()) ? 1 : 0; }

bool ParseModelProto(mind_ir::ModelProto *model, const std::string &path, const MindIRLoader *loader) {
  if (loader->dec_key() != nullptr) {
    size_t plain_len;
    auto plain_data = Decrypt(&plain_len, path, loader->dec_key(), loader->key_len(), loader->dec_mode());
    if (plain_data == nullptr) {
      MS_LOG(ERROR) << "Decrypt MindIR file failed, please check the correctness of the dec_key or dec_mode or the "
                       "file integrity.";
      return false;
    }
    if (!model->ParseFromArray(plain_data.get(), SizeToInt(plain_len))) {
      MS_LOG(ERROR) << "Load MindIR file failed, please check the correctness of the file, dec_key or dec_mode.";
      return false;
    }
  } else {
    std::fstream input_graph(path, std::ios::in | std::ios::binary);
    if (!input_graph || !model->ParseFromIstream(&input_graph)) {
      MS_LOG(ERROR) << "Load MindIR file failed, please check the correctness of the file.";
      return false;
    }
  }
  return true;
}

bool ParseGraphProto(mind_ir::GraphProto *graph, const std::string &path, const MindIRLoader *loader) {
  if (loader->dec_key() != nullptr) {
    size_t plain_len;
    auto plain_data = Decrypt(&plain_len, path, loader->dec_key(), loader->key_len(), loader->dec_mode());
    if (plain_data == nullptr) {
      MS_LOG(ERROR) << "Decrypt MindIR file failed, please check the correctness of the dec_key or dec_mode or the "
                       "file integrity.";
      return false;
    }
    if (!graph->ParseFromArray(plain_data.get(), SizeToInt(plain_len))) {
      MS_LOG(ERROR) << "Load variable file failed, please check the correctness of the mindir's variable file, "
                       "dec_key or dec_mode";
      return false;
    }
  } else {
    std::fstream input_param(path, std::ios::in | std::ios::binary);
    if (!input_param || !graph->ParseFromIstream(&input_param)) {
      MS_LOG(ERROR) << "Load variable file failed, please check the correctness of mindir's variable file.";
      return false;
    }
  }
  return true;
}

void InitModelParser(MSANFModelParser *model_parser, const MindIRLoader *loader) {
  model_parser->SetMindIRDecKey(loader->dec_key());
  model_parser->SetMindIRKeySize(loader->key_len());
  model_parser->SetMindIRDecMode(loader->dec_mode());

  if (loader->is_lite()) {
    model_parser->SetLite();
  }
}
}  // namespace

std::vector<std::string> MindIRLoader::LoadPreprocess(const std::string &file_name) {
  if (file_name.length() > PATH_MAX) {
    MS_LOG(ERROR) << "The length of the file name exceeds the limit.";
    return {};
  }
  char abs_path_buff[PATH_MAX];

#ifdef _WIN32
  bool path_resolved = _fullpath(abs_path_buff, file_name.c_str(), PATH_MAX) != nullptr;
#else
  bool path_resolved = realpath(file_name.c_str(), abs_path_buff) != nullptr;
#endif
  if (!path_resolved) {
    MS_LOG(ERROR) << "Load MindIR get absolute path failed";
    return {};
  }

  // Read graph
  mind_ir::ModelProto origin_model;
  if (!ParseModelProto(&origin_model, std::string(abs_path_buff), this)) {
    MS_LOG(ERROR) << "Load MindIR file failed, please check the correctness of the file.";
    return {};
  }

  // Read dataset preprocessor
  auto preprocessor = origin_model.preprocessor();

  // Separate columns and parse
  std::vector<std::string> input_columns;
  for (auto i = 0; i < preprocessor.op_size(); i++) {
    std::string column = preprocessor.op()[i].input_columns();
    if (std::find(input_columns.begin(), input_columns.end(), column) == input_columns.end()) {
      input_columns.push_back(column);
    }
  }

  // Each column has one string to indicate its preprocess behaviour
  std::vector<std::string> map_jsons;
  for (std::string &column : input_columns) {
    nlohmann::json dataset_json;
    nlohmann::json child_dataset_json;
    for (auto i = preprocessor.op_size() - 1; i >= 0; i--) {
      if (preprocessor.op()[i].input_columns() == column) {
        child_dataset_json["input_columns"] = nlohmann::json::parse(preprocessor.op()[i].input_columns());
        child_dataset_json["op_type"] = nlohmann::json::parse(preprocessor.op()[i].op_type());
        child_dataset_json["operations"] = nlohmann::json::parse(preprocessor.op()[i].operations());
        child_dataset_json["output_columns"] = nlohmann::json::parse(preprocessor.op()[i].output_columns());
        child_dataset_json["offload"] = preprocessor.op()[i].offload();

        dataset_json["children"] = child_dataset_json;
        child_dataset_json = dataset_json;
      }
    }
    map_jsons.push_back(dataset_json["children"].dump());
  }
  return map_jsons;
}

std::vector<FuncGraphPtr> MindIRLoader::LoadMindIRs(const std::vector<std::string> &file_names) {
  std::vector<FuncGraphPtr> funcgraph_vec;
  MS_LOG(DEBUG) << "Load multiple MindIR files.";
  for (const auto &file_name : file_names) {
    MS_LOG(DEBUG) << "Load " << file_name;
    funcgraph_vec.push_back(LoadMindIR(file_name));
  }
  return funcgraph_vec;
}

FuncGraphPtr MindIRLoader::LoadMindIR(const void *buffer, const size_t &size) {
  /* mindir -> func_graph
   * only support lite */
  mind_ir::ModelProto model;
  auto ret = model.ParseFromArray(buffer, SizeToInt(size));
  if (!ret) {
    MS_LOG(ERROR) << "ParseFromArray failed.";
    return nullptr;
  }
  if (!CheckModelConfigureInfo(model)) {
    MS_LOG(ERROR) << "Check configuration info for pb file failed!";
    return nullptr;
  }
  MSANFModelParser model_parser;
  InitModelParser(&model_parser, this);
  FuncGraphPtr func_graph = model_parser.Parse(model);

  return func_graph;
}

mindspore::HashMap<std::string, AnfNodePtr> anfnode_build_map_;
FuncGraphPtr MindIRLoader::LoadMindIR(const std::string &file_name,
                                      mindspore::HashMap<std::string, AnfNodePtr> *name_to_node) {
  if (file_name.length() > PATH_MAX) {
    MS_LOG(EXCEPTION) << "The length of the file name exceeds the limit.";
  }
  char abs_path_buff[PATH_MAX];
  std::vector<string> files;

#ifdef _WIN32
  _fullpath(abs_path_buff, file_name.c_str(), PATH_MAX);
#else
  if (!realpath(file_name.c_str(), abs_path_buff)) {
    MS_LOG(EXCEPTION) << "Load MindIR get absolute path of " << file_name
                      << " failed, errno is: " << ErrnoToString(errno);
  }
#endif
  // Read graph
  mind_ir::ModelProto origin_model;
  if (!ParseModelProto(&origin_model, std::string(abs_path_buff), this)) {
    return nullptr;
  }

  if (!CheckModelConfigureInfo(origin_model)) {
    MS_LOG(ERROR) << "Check configuration info for pb file failed!";
    return nullptr;
  }
  // Load parameter into graph
  if (endsWith(std::string(abs_path_buff), "_graph.mindir") && (origin_model.graph().parameter_size() == 0)) {
    if (strlen(abs_path_buff) < strlen("graph.mindir")) {
      MS_LOG(ERROR) << "The abs_path_buff length is less than 'graph.mindir'.";
      return nullptr;
    }
    size_t path_len = strlen(abs_path_buff) - strlen("graph.mindir");
    string var_path = std::string(abs_path_buff).substr(0, path_len);
    var_path += "variables";
    if (IsSymlink(var_path)) {
      MS_LOG(ERROR) << "Refusing to use symbolic link as variables directory: " << var_path;
      return nullptr;
    }
    std::ifstream ifs(var_path);
    if (ifs.good()) {
      MS_LOG(DEBUG) << "MindIR file has variables path, load parameter into graph.";
      (void)get_all_files(var_path, &files);
    } else {
      MS_LOG(ERROR) << "Load graph's variable folder failed, please check the correctness of variable folder.";
      return nullptr;
    }

    size_t file_size = files.size();
    mind_ir::GraphProto *mod_graph = origin_model.mutable_graph();
    for (size_t file_index = 0; file_index < file_size; file_index++) {
      mind_ir::GraphProto param_graph;
      if (!ParseGraphProto(&param_graph, files[file_index], this)) {
        return nullptr;
      }

      for (int param_index = 0; param_index < param_graph.parameter_size(); param_index++) {
        mind_ir::TensorProto *param_proto = mod_graph->add_parameter();
        param_proto->set_name(param_graph.parameter(param_index).name());
        param_proto->set_data_type(param_graph.parameter(param_index).data_type());
        param_proto->set_raw_data(param_graph.parameter(param_index).raw_data());
        param_proto->set_compression_type(param_graph.parameter(param_index).compression_type());
        for (const auto &dim : param_graph.parameter(param_index).dims()) {
          param_proto->add_dims(dim);
        }
      }
    }
  }

  MSANFModelParser model_parser;

  auto mindir_path = std::string(abs_path_buff);
  auto mindir_sep_pos = mindir_path.find_last_of("/\\");
  model_parser.SetMindIRPath(ResolveWeightRoot(
    origin_model, mindir_sep_pos == std::string::npos ? mindir_path : mindir_path.substr(0, mindir_sep_pos)));
  InitModelParser(&model_parser, this);
  FuncGraphPtr dstgraph_ptr = model_parser.Parse(origin_model, weights_value_map_, name_to_node);
  if (has_parallel_info_) {
    layout_map_ = model_parser.ParseLayout(origin_model);
  }
  return dstgraph_ptr;
}

bool MindIRLoader::LoadMindIR(const void *buffer, const size_t &size, const std::string &mindir_path,
                              FuncGraphPtr *func_graph, std::string *user_info_string) {
  mind_ir::ModelProto model;
  auto ret = model.ParseFromArray(buffer, SizeToInt(size));
  if (!ret) {
    MS_LOG(ERROR) << "ParseFromArray failed.";
    return false;
  }
  if (!CheckModelConfigureInfo(model)) {
    MS_LOG(ERROR) << "Check configuration info for pb file failed!";
    return false;
  }
  MSANFModelParser model_parser;
  InitModelParser(&model_parser, this);
  model_parser.SetMindIRPath(ResolveWeightRoot(model, mindir_path));
  *func_graph = model_parser.Parse(model);
  if (*func_graph == nullptr) {
    MS_LOG(ERROR) << "Parse MindIR model failed.";
    return false;
  }
  std::stringstream user_info_buffer;
  // user_info to string
  auto user_info = model.user_info();
  user_info_buffer << "{";
  for (auto it = user_info.begin(); it != user_info.end(); it++) {
    if (it != user_info.begin()) {
      user_info_buffer << ", ";
    }
    user_info_buffer << "\"" << it->first << "\": \"" << it->second + "\"";
  }
  user_info_buffer << "}";
  *user_info_string = user_info_buffer.str();
  return true;
}

FuncGraphPtr MindIRLoader::LoadMindIR(const void *buffer, const size_t &size, const std::string &mindir_path) {
  mind_ir::ModelProto model;
  auto ret = model.ParseFromArray(buffer, SizeToInt(size));
  if (!ret) {
    MS_LOG(ERROR) << "ParseFromArray failed.";
    return nullptr;
  }
  if (!CheckModelConfigureInfo(model)) {
    MS_LOG(ERROR) << "Check configuration info for pb file failed!";
    return nullptr;
  }
  MSANFModelParser model_parser;
  InitModelParser(&model_parser, this);
  model_parser.SetMindIRPath(ResolveWeightRoot(model, mindir_path));
  FuncGraphPtr func_graph = model_parser.Parse(model);
  return func_graph;
}

bool MindIRLoader::LoadMindIR(const std::string &file_name, const std::vector<FuncGraphPtr> &graphs,
                              mindspore::HashMap<std::string, AnfNodePtr> *name_to_node) {
  if (file_name.length() > PATH_MAX) {
    MS_LOG(ERROR) << "The length of the file name exceeds the limit.";
    return false;
  }
  char abs_path_buff[PATH_MAX];
#ifdef _WIN32
  _fullpath(abs_path_buff, file_name.c_str(), PATH_MAX);
#else
  if (!realpath(file_name.c_str(), abs_path_buff)) {
    MS_LOG(EXCEPTION) << "Load MindIR get absolute path of " << file_name
                      << " failed, errno is: " << ErrnoToString(errno);
  }
#endif
  mind_ir::ModelProto model_proto;
  // Read graph
  if (!ParseModelProto(&model_proto, std::string(abs_path_buff), this)) {
    return false;
  }
  if (!CheckModelConfigureInfo(model_proto)) {
    MS_LOG(ERROR) << "Check configuration info for pb file failed!";
    return false;
  }
  MSANFModelParser model_parser;
  InitModelParser(&model_parser, this);
  if (!model_parser.Parse(model_proto, graphs, name_to_node)) {
    MS_LOG(ERROR) << "Parse model failed!";
    return false;
  }
  return true;
}

bool MindIRLoader::LoadMindIR(const void *buffer, const size_t &size, const std::string &mindir_path,
                              const CryptoInfo &cryptoInfo, FuncGraphPtr *func_graph, std::string *user_info_string) {
  mind_ir::ModelProto model;
  auto ret = model.ParseFromArray(buffer, SizeToInt(size));
  if (!ret) {
    MS_LOG(ERROR) << "ParseFromArray failed!";
    return false;
  }
  if (!CheckModelConfigureInfo(model)) {
    MS_LOG(ERROR) << "Check configuration info for pb file failed!";
    return false;
  }
  MSANFModelParser model_parser;
  InitModelParser(&model_parser, this);
  model_parser.SetMindIRPath(ResolveWeightRoot(model, mindir_path));
  model_parser.SetMindIRDecKey(cryptoInfo.key.key);
  model_parser.SetMindIRKeySize(cryptoInfo.key.len);
  model_parser.SetMindIRDecMode(cryptoInfo.mode);
  model_parser.SetMindIRDecParallelNum(cryptoInfo.parallel_num);
  *func_graph = model_parser.Parse(model);
  if (*func_graph == nullptr) {
    MS_LOG(ERROR) << "Parse MindIR model failed.";
    return false;
  }
  std::stringstream user_info_buffer;
  // user_info to string
  auto user_info = model.user_info();
  user_info_buffer << "{";
  for (auto it = user_info.begin(); it != user_info.end(); it++) {
    if (it != user_info.begin()) {
      user_info_buffer << ", ";
    }
    user_info_buffer << "\"" << it->first << "\": \"" << it->second + "\"";
  }
  user_info_buffer << "}";
  *user_info_string = user_info_buffer.str();
  return true;
}

bool MindIRLoader::LoadMindIR(const void *model_buffer, const size_t &model_size, const void *weight_buffer,
                              const size_t &weight_size, FuncGraphPtr *func_graph, std::string *user_info_string) {
  if (func_graph == nullptr) {
    MS_LOG(ERROR) << "LoadMindIR parameter [func_graph] is a nullptr.";
    return false;
  }
  mind_ir::ModelProto model;
  auto ret = model.ParseFromArray(model_buffer, SizeToInt(model_size));
  if (!ret) {
    MS_LOG(ERROR) << "ParseFromArray failed.";
    return false;
  }
  if (!CheckModelConfigureInfo(model)) {
    MS_LOG(ERROR) << "Check configuration info for pb file failed!";
    return false;
  }
  MSANFModelParser model_parser;
  InitModelParser(&model_parser, this);
  model_parser.SetMindIRPath(ResolveWeightRoot(model, ""));
  model_parser.SetExternalWeightBuffer(weight_buffer, weight_size);
  *func_graph = model_parser.Parse(model);
  if (*func_graph == nullptr) {
    MS_LOG(ERROR) << "Parse MindIR model failed.";
    return false;
  }
  if (user_info_string == nullptr) {
    return true;
  }
  std::stringstream user_info_buffer;
  // user_info to string
  auto user_info = model.user_info();
  user_info_buffer << "{";
  for (auto it = user_info.begin(); it != user_info.end(); it++) {
    if (it != user_info.begin()) {
      user_info_buffer << ", ";
    }
    user_info_buffer << "\"" << it->first << "\": \"" << it->second + "\"";
  }
  user_info_buffer << "}";
  *user_info_string = user_info_buffer.str();
  return true;
}

std::shared_ptr<std::vector<char>> ReadProtoFile(const std::string &file) {
  if (file.empty()) {
    MS_LOG(ERROR) << "file is nullptr";
    return nullptr;
  }

  char real_path[PATH_MAX] = {0};
#if defined(_WIN32) || defined(_WIN64)
  if (_fullpath(real_path, file.c_str(), PATH_MAX) == nullptr) {
    MS_LOG(ERROR) << "Get realpath failed, mind ir file is" << file;
    return nullptr;
  }
#else
  if (realpath(file.c_str(), real_path) == nullptr) {
    MS_LOG(ERROR) << "Get realpath failed, mind ir file is" << file;
    return nullptr;
  }
#endif

  std::ifstream ifs(real_path);
  if (!ifs.good()) {
    MS_LOG(ERROR) << "file: " << real_path << " is not exist";
    return nullptr;
  }

  if (!ifs.is_open()) {
    MS_LOG(ERROR) << "file: " << real_path << "open failed";
    return nullptr;
  }

  ifs.seekg(0, std::ios::end);
  size_t size = ifs.tellg();
  std::shared_ptr<std::vector<char>> buf(new (std::nothrow) std::vector<char>(size));
  if (buf == nullptr) {
    MS_LOG(ERROR) << "malloc buf failed, file: " << real_path;
    ifs.close();
    return nullptr;
  }

  ifs.seekg(0, std::ios::beg);
  ifs.read(buf->data(), size);
  ifs.close();

  return buf;
}

FuncGraphPtr ConvertStreamToFuncGraph(const char *buf, const size_t buf_size, bool is_lite) {
  MS_EXCEPTION_IF_NULL(buf);
  std::string str(buf, buf_size);
  mind_ir::ModelProto model_;
  if (!model_.ParseFromString(str)) {
    MS_LOG(ERROR) << "Parse model from buffer fail!";
  }
  MSANFModelParser model_parser;
  if (is_lite) {
    model_parser.SetLite();
  }
  FuncGraphPtr dstgraph_ptr = model_parser.Parse(model_);
  return dstgraph_ptr;
}
}  // namespace mindspore
