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

#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_format_cast.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/npu_format_cast_tensor.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <utility>
#include <vector>
#include "include/backend/common/ms_device_shape_transfer.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "include/pynative/utils/runtime/op_runner.h"
#include "include/utils/pynative/variable.h"
#include "kernel/ascend/acl_ir/acl_convert.h"
#include "kernel/ascend/aclnn/pyboost_impl/aclnn_tensor_wrapper.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/contiguous.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/copy.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_i.h"
#include "utils/ms_context.h"

namespace mindspore::device::ascend {
// FormatCast requires an exact storage shape and format on both sides. The same
// logical shape can refer to ND or several NZ layouts with different block sizes.
struct FormatCastArg {
  tensor::TensorPtr tensor;
  aclDataType dtype;
  aclFormat format;
  ShapeVector storage;
};

inline bool IsPackedCast(aclDataType type) { return type == ACL_INT4 || acl_tensor_wrapper::IsFourBitType(type); }

inline aclFormat PackedCastFormat(aclFormat format) {
  switch (format) {
    case ACL_FORMAT_FRACTAL_NZ_C0_8:
      return ACL_FORMAT_FRACTAL_NZ_C0_16;
    case ACL_FORMAT_FRACTAL_NZ_C0_16:
      return ACL_FORMAT_FRACTAL_NZ_C0_32;
    case ACL_FORMAT_ND:
    case ACL_FORMAT_NCL:
    case ACL_FORMAT_NCHW:
    case ACL_FORMAT_NCDHW:
    case ACL_FORMAT_FRACTAL_NZ:
      return format;
    default:
      MS_LOG(EXCEPTION) << "For 'NpuFormatCast', unsupported packed format " << format << ".";
  }
}

inline aclTensor *FormatCastDescriptor(const FormatCastArg &arg, void *data) {
  static const auto create = GET_OP_API_FUNC(aclCreateTensor);
  MS_EXCEPTION_IF_NULL(create);
  auto shape = arg.tensor->shape();
  auto strides = arg.tensor->stride();
  auto format = arg.format;
  auto storage = arg.storage;
  if (IsPackedCast(arg.dtype)) {
    if (storage.empty() || storage.back() > std::numeric_limits<int64_t>::max() / 2) {
      MS_LOG(EXCEPTION) << "For 'NpuFormatCast', invalid packed storage " << storage << ".";
    }
    format = PackedCastFormat(format);
    storage.back() *= acl_tensor_wrapper::kFourBitStorageExpansionFactor;
    acl_tensor_wrapper::ExpandFourBitShapeAndStrides(&shape, &strides);
  }
  auto desc = create(shape.data(), shape.size(), arg.dtype, strides.data(), arg.tensor->storage_offset(), format,
                     storage.data(), storage.size(), data);
  MS_EXCEPTION_IF_NULL(desc);
  return desc;
}

inline aclTensor *ConvertType(const FormatCastArg &arg) {
  const auto &address = arg.tensor->device_address();
  MS_EXCEPTION_IF_NULL(address);
  auto ptr = address->GetMutablePtr();
  if (address->size() != 0) {
    MS_EXCEPTION_IF_NULL(ptr);
  }
  return FormatCastDescriptor(arg, ptr);
}

inline void GatherInfo(const FormatCastArg &arg) {
  GatherInfo(arg.tensor);
  GatherInfo(arg.dtype);
  GatherInfo(arg.format);
  GatherInfo(arg.storage);
}
inline void GatherHash(const FormatCastArg &arg) {
  GatherHash(arg.tensor);
  GatherHash(arg.dtype);
  GatherHash(arg.format);
  GatherHash(arg.storage);
}
inline std::vector<void *> GetAddr(const FormatCastArg &arg) { return GetAddr(arg.tensor); }
inline void RefreshAddr(const FormatCastArg &arg) { RefreshAddr(arg.tensor); }

using QueryLayout = int (*)(const aclTensor *, int, int, int64_t **, uint64_t *, int *);

inline bool QueryFormatLayout(const FormatCastArg &src, aclFormat target, aclDataType additional, FormatCastArg *out,
                              bool aclnn_only, bool customized) {
  static const auto query = reinterpret_cast<QueryLayout>(GetOpApiFunc("aclnnNpuFormatCastCalculateSizeAndFormat"));
  static const auto destroy = GET_OP_API_FUNC(aclDestroyTensor);
  static const bool available =
    query && destroy && GetOpApiFunc("aclnnNpuFormatCast") && GetOpApiFunc("aclnnNpuFormatCastGetWorkspaceSize");
  if (!available) {
    if (aclnn_only || customized) {
      MS_LOG(EXCEPTION) << "For 'NpuFormatCast', the current CANN version does not provide aclnnNpuFormatCast.";
    }
    return false;
  }
  // This host query reads only the descriptor. Device memory may still be pending.
  std::unique_ptr<aclTensor, _aclDestroyTensor> desc(FormatCastDescriptor(src, nullptr), destroy);
  int64_t *dims = nullptr;
  uint64_t rank = 0;
  int actual = 0;
  const auto status = query(desc.get(), target, additional, &dims, &rank, &actual);
  std::unique_ptr<int64_t[]> owner(dims);
  if (status != 0) {
    if (aclnn_only) {
      MS_LOG(EXCEPTION) << "For 'NpuFormatCast', aclnnNpuFormatCastCalculateSizeAndFormat failed with " << status
                        << ", source format " << src.format << ", target format " << target << ".";
    }
    return false;
  }
  MS_EXCEPTION_IF_NULL(dims);
  out->format = static_cast<aclFormat>(actual);
  out->storage.assign(dims, dims + rank);
  if (IsPackedCast(src.dtype) && (aclnn_only || additional != ACL_INT32)) {
    if ((out->format != ACL_FORMAT_FRACTAL_NZ_C0_32 && out->format != ACL_FORMAT_ND) || out->storage.empty() ||
        out->storage.back() % 2 != 0) {
      MS_LOG(EXCEPTION) << "For 'NpuFormatCast', aclnnNpuFormatCast cannot recover a packed layout.";
    }
    out->storage.back() /= acl_tensor_wrapper::kFourBitStorageExpansionFactor;
    if (out->format == ACL_FORMAT_FRACTAL_NZ_C0_32) {
      out->format = ACL_FORMAT_FRACTAL_NZ_C0_16;
    }
  }
  return true;
}
}  // namespace mindspore::device::ascend

namespace mindspore::kernel::pyboost {
// The Ascend Identity implementation also supports layout conversion on 910B.
void IdentityCustomizeCall(const std::shared_ptr<OpRunner> &op, const tensor::TensorPtr &x_tensor);

namespace {
using device::ascend::FormatCastArg;
using OptionalInt = std::optional<Int64ImmPtr>;
constexpr size_t kMinNzRank = 2;
constexpr int64_t kNzBlock = 16;
constexpr int64_t kExtendedDtype = 256;
bool IsNz(aclFormat fmt) {
  return fmt == ACL_FORMAT_FRACTAL_NZ || (fmt >= ACL_FORMAT_FRACTAL_NZ_C0_16 && fmt <= ACL_FORMAT_FRACTAL_NZ_C0_8);
}

bool IsBase(aclFormat fmt) {
  return fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW || fmt == ACL_FORMAT_NHWC || fmt == ACL_FORMAT_NCDHW;
}

Format StorageFormat(aclFormat fmt) {
  if (IsNz(fmt)) {
    return Format::FRACTAL_NZ;
  }
  switch (fmt) {
    case ACL_FORMAT_ND:
      return Format::ND;
    case ACL_FORMAT_NCHW:
      return Format::NCHW;
    case ACL_FORMAT_NHWC:
      return Format::NHWC;
    case ACL_FORMAT_NCDHW:
      return Format::NCDHW;
    case ACL_FORMAT_NDHWC:
      return Format::NDHWC;
    case ACL_FORMAT_NC1HWC0:
      return Format::NC1HWC0;
    case ACL_FORMAT_FRACTAL_Z:
      return Format::FRACTAL_Z;
    case ACL_FRACTAL_Z_3D:
      return Format::FRACTAL_Z_3D;
    case ACL_FORMAT_NDC1HWC0:
      return Format::NDC1HWC0;
    default:
      MS_LOG(EXCEPTION) << "For 'NpuFormatCast', unsupported acl_format " << fmt << ".";
  }
}

aclFormat NzVariant(int64_t tile) {
  switch (tile) {
    case 2:
      return ACL_FORMAT_FRACTAL_NZ_C0_2;
    case 4:
      return ACL_FORMAT_FRACTAL_NZ_C0_4;
    case 8:
      return ACL_FORMAT_FRACTAL_NZ_C0_8;
    case 16:
      return ACL_FORMAT_FRACTAL_NZ_C0_16;
    case 32:
      return ACL_FORMAT_FRACTAL_NZ_C0_32;
    default:
      MS_LOG(EXCEPTION) << "For 'NpuFormatCast', unexpected C0 dimension " << tile << ".";
  }
}

aclFormat TensorFormat(const tensor::TensorPtr &x) {
  const auto format = x->format();
  if (format == Format::DEFAULT_FORMAT) {
    constexpr size_t kImageRank = 4;
    constexpr size_t kVolumeRank = 5;
    const auto rank = x->shape().size();
    if (rank == kImageRank) {
      return ACL_FORMAT_NCHW;
    }
    return rank == kVolumeRank ? ACL_FORMAT_NCDHW : ACL_FORMAT_ND;
  }
  const auto &info = x->storage_info();
  if (format == Format::FRACTAL_NZ && info && !info->ori_shape.empty() &&
      MsContext::GetInstance()->ascend_soc_version() == "ascend950") {
    // A non-native C0 is reflected in the last dimension of the physical shape.
    const auto tile = info->ori_shape.back();
    if (tile * x->DataItemSize() != 2 * kNzBlock) {
      return NzVariant(tile);
    }
  }
  return device::ascend::AclConverter::ConvertFormat(kernel::GetFormatFromEnumToStr(format));
}

aclDataType ScalarTypeCode(int64_t code) {
  switch (code) {
    case 0:
      return ACL_UINT8;
    case 1:
      return ACL_INT8;
    case 2:
      return ACL_INT16;
    case 3:
      return ACL_INT32;
    case 4:
      return ACL_INT64;
    case 5:
      return ACL_FLOAT16;
    case 6:
      return ACL_FLOAT;
    case 7:
      return ACL_DOUBLE;
    case 11:
      return ACL_BOOL;
    case 15:
      return ACL_BF16;
    case 23:
      return ACL_FLOAT8_E5M2;
    case 24:
      return ACL_FLOAT8_E4M3FN;
    case 44:
      return ACL_FLOAT8_E8M0;
    case 45:
      return ACL_FLOAT4_E2M1;
    default:
      MS_LOG(EXCEPTION) << "For 'NpuFormatCast', invalid dtype code " << code << ".";
  }
}

aclDataType Hint(const OptionalInt &arg, aclDataType fallback) {
  if (!arg.has_value()) {
    return fallback;
  }
  // ScalarType numbers and extended ACL dtype numbers are distinct namespaces.
  const auto code = GetValue<int64_t>(arg.value());
  if (code >= kExtendedDtype && code <= kExtendedDtype + ACL_FLOAT4_E1M2) {
    return static_cast<aclDataType>(code - kExtendedDtype);
  }
  return ScalarTypeCode(code);
}

size_t BufferSize(const ShapeVector &storage, size_t width) {
  for (const auto dim : storage) {
    if (dim < 0 || (dim != 0 && width > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim))) {
      MS_LOG(EXCEPTION) << "For 'NpuFormatCast', invalid storage shape " << storage << ".";
    }
    width *= static_cast<size_t>(dim);
  }
  return width;
}

ShapeVector StorageShape(const tensor::TensorPtr &x) {
  if (IsBase(TensorFormat(x))) {
    return x->shape();
  }
  const auto &info = x->storage_info();
  if (info) {
    return info->ori_shape;
  }
  return trans::TransShapeToDevice(x->shape(), kernel::GetFormatFromEnumToStr(x->format()), x->data_type());
}

aclFormat BaseFor(aclFormat fmt) {
  switch (fmt) {
    case ACL_FORMAT_NHWC:
    case ACL_FORMAT_NC1HWC0:
    case ACL_FORMAT_FRACTAL_Z:
      return ACL_FORMAT_NCHW;
    case ACL_FORMAT_NDHWC:
    case ACL_FORMAT_NDC1HWC0:
    case ACL_FRACTAL_Z_3D:
      return ACL_FORMAT_NCDHW;
    default:
      return ACL_FORMAT_ND;
  }
}

void PrepareStorage(const FormatCastArg &out) {
  const auto &y = out.tensor;
  const auto bytes = BufferSize(out.storage, y->DataItemSize());
  if (bytes < y->Size()) {
    MS_LOG(EXCEPTION) << "For 'NpuFormatCast', the queried storage cannot hold the logical shape.";
  }
  ::mindspore::pyboost::CreateOutputTensorAddress(CurrentDeviceContext::get(), CurrentStream::id(), y, bytes);
  y->set_format(StorageFormat(out.format));
  if (!IsBase(out.format)) {
    auto strides = y->stride();
    y->set_storage_info(std::make_shared<TensorStorageInfo>(y->shape(), strides, out.storage, strides, true));
  }
}

aclFormat BaseDescriptor(size_t rank) {
  // CANN receives the rank-specific descriptor even after an in-place base relabel.
  switch (rank) {
    case 3:
      return ACL_FORMAT_NCL;
    case 4:
      return ACL_FORMAT_NCHW;
    case 5:
      return ACL_FORMAT_NCDHW;
    default:
      return ACL_FORMAT_ND;
  }
}

tensor::TensorPtr LaunchCast(const tensor::TensorPtr &x, aclFormat target, aclDataType type, aclDataType additional,
                             bool aclnn_only, bool customized = false) {
  const auto origin = TensorFormat(x);
  FormatCastArg src{x, type, origin, StorageShape(x)};
  if (IsBase(origin)) {
    src.format = BaseDescriptor(x->shape().size());
  }
  auto output = PyBoostUtils::CreateOutTensor(x->data_type(), x->shape());
  FormatCastArg out{output, type, target, {}};
  const bool use_aclnn = QueryFormatLayout(src, target, additional, &out, aclnn_only, customized);
  if (!use_aclnn) {
    out.storage =
      trans::TransShapeToDevice(x->shape(), kernel::GetFormatFromEnumToStr(StorageFormat(target)), x->data_type());
  }
  TensorToDevice(x);
  PrepareStorage(out);
  if (output->DataSize() == 0) {
    return output;
  }
  if (use_aclnn) {
    // The explicit-size address preserves the physical shape. The vector overload
    // used by TensorMalloc enqueues the allocation for that existing address.
    TensorMalloc(output);
    DISPATCH_ACLNN(aclnnNpuFormatCast, src, out);
  } else {
    auto op =
      std::make_shared<OpRunner>(prim::kPrimIdentity, runtime::OpRunner::GetDeviceContext(device::DeviceType::kAscend));
    op->set_stream_id(CurrentStream::id());
    // A later base-format relabel must not change the descriptors of a queued Identity.
    op->set_outputs({std::make_shared<tensor::Tensor>(*output)});
    IdentityCustomizeCall(op, std::make_shared<tensor::Tensor>(*x));
  }
  return output;
}

aclDataType InputTypeForCast(const tensor::TensorPtr &input, const OptionalInt &input_dtype) {
  const auto actual = device::ascend::AclConverter::ConvertType(input->data_type());
  const auto type = Hint(input_dtype, actual);
  const bool byte_cast = (actual == ACL_UINT8 || actual == ACL_INT8) &&
                         (type == ACL_FLOAT8_E4M3FN || type == ACL_FLOAT8_E5M2 || type == ACL_FLOAT8_E8M0 ||
                          type == ACL_HIFLOAT8 || device::ascend::IsPackedCast(type));
  const bool half_cast = (actual == ACL_FLOAT16 || actual == ACL_BF16) && (type == ACL_FLOAT16 || type == ACL_BF16);
  const bool word_cast = (actual == ACL_FLOAT || actual == ACL_INT32) && (type == ACL_FLOAT || type == ACL_INT32);
  if (type != actual && !byte_cast && !half_cast && !word_cast) {
    MS_LOG(EXCEPTION) << "For 'NpuFormatCast', input_dtype does not match the input storage.";
  }
  return type;
}

tensor::TensorPtr RestoreLayoutView(const tensor::TensorPtr &input, const tensor::TensorPtr &converted) {
  // The new allocation belongs to the converted base. The caller still sees its original view.
  const bool dense = IsBase(TensorFormat(converted));
  auto info = std::make_shared<TensorStorageInfo>(input->shape(), input->stride(), input->storage_offset(),
                                                  dense ? converted->shape() : StorageShape(converted),
                                                  converted->stride(), input->is_contiguous());
  std::vector<tensor::TensorPtr> views;
  PyBoostUtils::CreateOutputTensor(CurrentDeviceContext::get(), converted, info, &views);
  auto result = views.front();
  result->set_format(converted->format());
  if (!dense) {
    // Private addressing must use the base layout before applying logical strides.
    result->set_contiguous_callback(nullptr);
    auto base = std::make_shared<tensor::Tensor>(*converted);
    base->set_device_address(nullptr);
    result->set_auto_grad_meta_data(std::make_shared<pynative::autograd::ViewAutoGradMetaData>(
      pynative::autograd::ViewInfo(base), InputType::kUnkown));
    result->set_version(converted->version());
  }
  return result;
}

aclFormat LegacyBaseLayout(aclFormat target, size_t rank) {
  // The 910B allocator infers a dense image layout from the unpadded logical rank.
  if (target == ACL_FORMAT_NHWC || (target == ACL_FORMAT_NCDHW && rank == 5)) {
    return target;
  }
  return rank == 4 ? ACL_FORMAT_NCHW : ACL_FORMAT_ND;
}

tensor::TensorPtr CastInternalView(const tensor::TensorPtr &input, const tensor::TensorPtr &base, aclFormat target,
                                   aclDataType type, aclDataType additional, bool aclnn_only) {
  if (aclnn_only && !input->is_contiguous()) {
    MS_LOG(EXCEPTION) << "npu_format_cast aclnn interface does not support non-contiguous tensor with internal format.";
  }
  auto source = std::make_shared<tensor::Tensor>(*base);
  source->set_device_address(input->device_address());
  auto dense = LaunchCast(source, BaseFor(TensorFormat(base)), type, additional, aclnn_only);
  auto restored = RestoreLayoutView(input, dense);
  if (IsBase(target)) {
    if (!aclnn_only && !IsNz(TensorFormat(base))) {
      // The allocation is for the original base, independent of a reshape or slice.
      const auto &info = base->storage_info();
      target = LegacyBaseLayout(target, info ? info->ori_strides.size() : base->shape().size());
    }
    restored->set_format(StorageFormat(target));
    return restored;
  }
  return LaunchCast(ContiguousAscendCustomize(restored), target, type, additional, aclnn_only);
}

bool ReuseBaseLayout(const tensor::TensorPtr &input, aclFormat origin, aclFormat target, bool allow_vector_alias) {
  if (origin == target || (allow_vector_alias && origin == ACL_FORMAT_ND && IsNz(target))) {
    return true;
  }
  if (!IsBase(origin) || !IsBase(target)) {
    return false;
  }
  input->set_format(StorageFormat(target));
  return true;
}

tensor::TensorPtr DenseSource(const tensor::TensorPtr &input) {
  if (!input->is_contiguous()) {
    return ContiguousAscendCustomize(input);
  }
  return input->storage_offset() == 0 ? input : CopyAscendCustomize(input);
}

tensor::TensorPtr CastBaseView(const tensor::TensorPtr &input, const tensor::TensorPtr &base, aclFormat target,
                               aclDataType type, aclDataType additional) {
  auto source = std::make_shared<tensor::Tensor>(*base);
  source->set_device_address(input->device_address());
  return RestoreLayoutView(input, LaunchCast(source, target, type, additional, false));
}

tensor::TensorPtr CastShortImage(const tensor::TensorPtr &input, aclFormat target, aclDataType type,
                                 aclDataType additional) {
  // The 910B fallback treats ranks 1, 2 and 3 as C, CH and CHW.
  ShapeVector image_shape(4, 1);
  const auto &shape = input->shape();
  std::copy(shape.begin(), shape.end(), image_shape.begin() + 1);
  TensorToDevice(input);
  auto image = std::make_shared<tensor::Tensor>(input->data_type(), image_shape, input->device_address());
  image->set_format(Format::NCHW);
  auto packed = LaunchCast(image, target, type, additional, false);
  // Only Identity needs the padded image rank. Keep the original logical base
  // strides on a separate descriptor so later views can recover its base format.
  MS_EXCEPTION_IF_NULL(packed->storage_info());
  auto info = std::make_shared<TensorStorageInfo>(*packed->storage_info());
  info->ori_strides = input->stride();
  auto logical = std::make_shared<tensor::Tensor>(*packed);
  logical->set_storage_info(info);
  return RestoreLayoutView(input, logical);
}

tensor::TensorPtr CastLegacyLayout(const tensor::TensorPtr &input, const tensor::TensorPtr &base, aclFormat target,
                                   aclDataType type, aclDataType additional, bool customized) {
  const auto origin = TensorFormat(base);
  if (IsBase(origin) && BaseFor(target) == ACL_FORMAT_NCHW && input->shape().size() < 4) {
    return CastShortImage(DenseSource(input), target, type, additional);
  }
  if (IsBase(origin) && input->shape() != base->shape() && input->data_type() == base->data_type()) {
    return CastBaseView(input, base, target, type, additional);
  }
  auto source = IsBase(origin) ? DenseSource(input) : input;
  if (!IsBase(origin) && (!IsBase(target) || !IsNz(origin))) {
    // Cross-group Identity requires the source group's base format. Only after
    // unpacking can the same dense storage be interpreted as the requested base.
    source = LaunchCast(source, BaseFor(origin), type, additional, false);
    if (IsBase(target)) {
      source->set_format(StorageFormat(LegacyBaseLayout(target, input->shape().size())));
      return source;
    }
  }
  return LaunchCast(source, target, type, additional, false, customized);
}

tensor::TensorPtr ConvertLayout(const tensor::TensorPtr &input, aclFormat target, const OptionalInt &customize_dtype,
                                const OptionalInt &input_dtype) {
  const bool aclnn_only = MsContext::GetInstance()->ascend_soc_version() == "ascend950";
  const auto view = pynative::autograd::impl::GetViewAutogradMetaImpl(input);
  const auto &base = view ? view->view_info().base() : input;
  MS_EXCEPTION_IF_NULL(base);
  const auto origin = TensorFormat(base);
  if (!IsBase(origin) && base->data_type() != input->data_type()) {
    MS_LOG(EXCEPTION) << "For 'NpuFormatCast', a private format view cannot reinterpret the base dtype.";
  }
  if (ReuseBaseLayout(input, origin, target, !aclnn_only && base->shape().size() < kMinNzRank)) {
    return input;
  }
  const auto type = InputTypeForCast(input, input_dtype);
  const auto &tiling = customize_dtype ? customize_dtype : input_dtype;
  const auto additional = Hint(tiling, input->DataItemSize() >= 4 ? ACL_FLOAT16 : type);
  if (aclnn_only && IsNz(target)) {
    target = ACL_FORMAT_FRACTAL_NZ;
  }
  if (view && !IsBase(origin)) {
    return CastInternalView(input, base, target, type, additional, aclnn_only);
  }
  if (!aclnn_only) {
    return CastLegacyLayout(input, base, target, type, additional, tiling.has_value());
  }
  return LaunchCast(IsBase(origin) ? DenseSource(input) : input, target, type, additional, true);
}
}  // namespace

tensor::TensorPtr NpuFormatCastAscendCustomize(const tensor::TensorPtr &input, const Int64ImmPtr &acl_format,
                                               const OptionalInt &customize_dtype, const OptionalInt &input_dtype) {
  const auto code = GetValue<int64_t>(acl_format);
  if (code < 0 || code > ACL_FORMAT_FRACTAL_NZ_C0_8) {
    MS_LOG(EXCEPTION) << "For 'NpuFormatCast', invalid acl_format " << code << ".";
  }
  const auto target = static_cast<aclFormat>(code);
  (void)StorageFormat(target);
  return ConvertLayout(input, target, customize_dtype, input_dtype);
}

tensor::TensorPtr NpuFormatCastTensorAscendCustomize(const tensor::TensorPtr &input, const tensor::TensorPtr &dst,
                                                     const OptionalInt &customize_dtype,
                                                     const OptionalInt &input_dtype) {
  if (dst->device_type() != device::DeviceType::kAscend) {
    MS_LOG(EXCEPTION) << "For 'NpuFormatCast', dst must be an Ascend tensor.";
  }
  const auto view = pynative::autograd::impl::GetViewAutogradMetaImpl(dst);
  return ConvertLayout(input, TensorFormat(view ? view->view_info().base() : dst), customize_dtype, input_dtype);
}
}  // namespace mindspore::kernel::pyboost
