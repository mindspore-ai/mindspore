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
#ifndef MINDSPORE_CORE_IR_FORMAT_UTILS_H_
#define MINDSPORE_CORE_IR_FORMAT_UTILS_H_

#include <cstddef>
#include <string>
#include "mindapi/base/format.h"
#include "mindapi/base/macros.h"
namespace mindspore {
namespace kernel {
inline Format NpuStorageFormatForRank(size_t rank) {
  return rank == 4 ? Format::NCHW : (rank == 5 ? Format::NCDHW : Format::ND);
}

MS_CORE_API Format GetFormatFromStrToEnum(const std::string &format_str);
MS_CORE_API std::string GetFormatFromEnumToStr(Format format);
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CORE_IR_FORMAT_UTILS_H_
