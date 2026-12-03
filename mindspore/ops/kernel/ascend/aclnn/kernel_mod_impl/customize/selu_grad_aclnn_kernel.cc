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

#include <vector>

#include "kernel/ascend/aclnn/kernel_mod_impl/aclnn_kernel_mod.h"
#include "view/expand_dims_strides_calc.h"

namespace mindspore::kernel {
namespace {
KernelTensorPtr ExpandScalarView(KernelTensor *tensor) {
  auto view = tensor->CloneKernelTensor();
  view->SetShapeVector({1});
  const auto &storage = tensor->tensor_storage_info();
  if (storage != nullptr) {
    auto expanded = ops::ExpandDimsStrideCalc(tensor->GetShapeVector(), storage->strides, storage, 0)[kIndex0];
    if (expanded->ori_shape.empty()) {
      expanded->ori_shape = expanded->shape;
      expanded->ori_strides = expanded->strides;
    }
    view->set_tensor_storage_info(expanded);
  }
  return view;
}
}  // namespace

class SeluGradAscend : public AclnnKernelMod {
 public:
  SeluGradAscend() : AclnnKernelMod("aclnnSeluBackward") {}
  ~SeluGradAscend() override = default;

  void GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                        const std::vector<KernelTensor *> &outputs) override {
    if (inputs[kIndex0]->GetShapeVector().empty() && inputs[kIndex1]->GetShapeVector().empty()) {
      // aclnnSeluBackward requires tensors with rank at least one.
      gradient_view_ = ExpandScalarView(inputs[kIndex0]);
      result_view_ = ExpandScalarView(inputs[kIndex1]);
      output_view_ = ExpandScalarView(outputs[kIndex0]);
      GetWorkspaceForResize(gradient_view_.get(), result_view_.get(), output_view_.get());
    } else {
      gradient_view_.reset();
      result_view_.reset();
      output_view_.reset();
      GetWorkspaceForResize(inputs[kIndex0], inputs[kIndex1], outputs[kIndex0]);
    }
  }

  bool Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs, void *stream_ptr) override {
    MS_EXCEPTION_IF_NULL(stream_ptr);
    if (gradient_view_ != nullptr) {
      gradient_view_->set_device_ptr(inputs[kIndex0]->device_ptr());
      result_view_->set_device_ptr(inputs[kIndex1]->device_ptr());
      output_view_->set_device_ptr(outputs[kIndex0]->device_ptr());
      RunOp(stream_ptr, workspace, gradient_view_.get(), result_view_.get(), output_view_.get());
    } else {
      RunOp(stream_ptr, workspace, inputs[kIndex0], inputs[kIndex1], outputs[kIndex0]);
    }
    return true;
  }

 private:
  DEFINE_GET_WORKSPACE_FOR_RESIZE()
  KernelTensorPtr gradient_view_;
  KernelTensorPtr result_view_;
  KernelTensorPtr output_view_;
};

MS_ACLNN_KERNEL_FACTORY_REG(SeluGrad, SeluGradAscend);
}  // namespace mindspore::kernel
