# Copyright 2024-2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Build FasterRCNN detection backbones and optional MindCV models."""
import os
import sys

import mindspore as ms
from mindspore import nn, ops
from .fpn import FPN
from . import det_resnet


def _add_mindcv_to_path():
    """Make the optional MindCV submodule importable when it is checked out."""
    mindcv_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "../../../../mindcv")
    if os.path.isdir(mindcv_path) and mindcv_path not in sys.path:
        sys.path.insert(5, mindcv_path)


def create_model(model_name: str, num_classes: int = 1000, in_channels: int = 3,
                 pretrained: bool = False, checkpoint_path: str = "", **kwargs) -> nn.Cell:
    """Build local detection backbones without importing MindCV training utilities."""
    if model_name not in det_resnet.__all__:
        # MindCV is optional for the local detection models used by this test.
        _add_mindcv_to_path()
        from mindcv.models import create_model as create_mindcv_model
        return create_mindcv_model(
            model_name,
            num_classes=num_classes,
            in_channels=in_channels,
            pretrained=pretrained,
            checkpoint_path=checkpoint_path,
            **kwargs,
        )
    if model_name == "ResNet":
        model = det_resnet.ResNet(num_classes=num_classes, in_channels=in_channels, **kwargs)
    else:
        model = getattr(det_resnet, model_name)(
            num_classes=num_classes, in_channels=in_channels, pretrained=pretrained, **kwargs
        )
    if checkpoint_path:
        ms.load_checkpoint(checkpoint_path, net=model)
    return model


def create_backbone(initializer, in_channels=3, pretrained=True, backbone_ckpt=""):
    """
    Creates a local detection backbone or an optional MindCV model
    Args:
        initializer (str): backbone name.
        in_channels (int): The input channels. Default: 3.
        pretrained (bool): Whether to load the pretrained model. Default: False.
        backbone_ckpt (str): The path of checkpoint files. Default: "".

    """
    if ms.get_auto_parallel_context("device_num") > 1:
        allreduce_sum = ops.AllReduce(ops.ReduceOp.SUM)
        from mindspore.communication.management import get_rank

        local_rank = get_rank() % 8
        # try:
        #     local_rank = get_local_rank()
        # except:
        #     logger.info("Not support get_local_rank, get local_rank by get_rank() % 8")

        if local_rank == 0:
            print(f"==== create_model {local_rank} start")
            net = create_model(
                initializer, in_channels=in_channels, pretrained=pretrained, checkpoint_path=backbone_ckpt
            )
            print(f"==== create_model {local_rank} done")
            r = allreduce_sum(ops.ones((1), ms.float32))
        else:
            r = allreduce_sum(ops.ones((1), ms.float32))
            print(f"==== create_model {local_rank} {r} start")
            net = create_model(
                initializer, in_channels=in_channels, pretrained=pretrained, checkpoint_path=backbone_ckpt
            )
            print(f"==== create_model {local_rank} done")
    else:
        net = create_model(initializer, in_channels=in_channels, pretrained=pretrained, checkpoint_path=backbone_ckpt)
    return net


def build_backbone(cfg):
    """Build the configured backbone and optional feature pyramid."""
    model_name = cfg.name
    network = create_backbone(model_name, pretrained=cfg.pretrained)
    if cfg.frozen_bn or cfg.frozen:
        for _, cell in network.cells_and_names():
            if isinstance(cell, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                cell.use_batch_statistics = False
                cell.gamma.requires_grad = False
                cell.beta.requires_grad = False
    if cfg.frozen_2stage:
        network.frozen_2stage = ops.stop_gradient

    if hasattr(cfg, "fpn"):
        network = FPN(
            bottom_up=network,
            in_channels=cfg.in_channels,
            out_channels=cfg.out_channels,
            num_outs=cfg.fpn.num_outs,
            level_index=cfg.fpn.level_index,
            norm=cfg.fpn.norm,
            act=cfg.fpn.act,
            upsample_mode=cfg.fpn.upsample_mode,
            frozen=cfg.frozen
        )
    else:
        network = SinOut(network, cfg.in_channels, cfg.out_channel)
    if cfg.frozen:
        for p in network.trainable_params():
            p.requires_grad = False
    return network


class SinOut(nn.Cell):
    """Select one feature level and project it to the detector output channels."""
    def __init__(self, network, in_channels, out_channel):
        """Initialize the feature selector and projection layer."""
        super().__init__()
        self.network = network
        self.out_channel = out_channel
        self.idx = in_channels[-1]
        self.last_conv = nn.Conv2d(in_channels[self.idx], out_channel, kernel_size=1, has_bias=True)

    def construct(self, x):
        """Return the selected feature map after channel projection."""
        x = self.network(x)[self.idx]
        return (self.last_conv(x),)
