#################################################################################
# Copyright (c) 2023-2026, Texas Instruments
# All Rights Reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#################################################################################

"""Image classification models."""

from ..utils import py_utils
from .base import GenericModelWithSpec
import torch

class CNN_LENET5(GenericModelWithSpec):
    def __init__(self, config, input_features=(28,28), variables=1, num_classes=10):
        super().__init__(config, input_features=input_features, variables=variables,
                         num_classes=num_classes)
        self.model_spec = self.gen_model_spec()
        self._init_model_from_spec(model_spec=self.model_spec, variables=self.variables,
                                   input_features=self.input_features, num_classes=self.num_classes)

    def gen_model_spec(self):
        layers = py_utils.DictPlus()
        layers += {'0':dict(type='BatchNormLayer', num_features=self.variables)}
        layers += {'1':dict(type='ConvBNReLULayer', in_channels=self.variables, out_channels=8, kernel_size=(3,3), stride=(1,1), padding=(0,0))}
        layers += {'2':dict(type='MaxPoolLayer', kernel_size=(2,2), stride=(2,2), padding=(0,0))}
        layers += {'3':dict(type='ConvBNReLULayer', in_channels=8, out_channels=16, kernel_size=(3,3), stride=(1,1), padding=(0,0))}
        layers += {'4':dict(type='MaxPoolLayer', kernel_size=(2,2), stride=(2,2), padding=(0,0))}
        layers += {'5':dict(type='ReshapeLayer', ndim=2)}
        layers += {'6' :dict(type='LinearLayer', in_features=None, out_features=self.num_classes *12)}  # None -> inferred from input_features after flatten
        layers += {'7' :dict(type='ReluLayer')}
        layers += {'8' :dict(type='LinearLayer', in_features=self.num_classes*12, out_features=84)}
        layers += {'9' :dict(type='ReluLayer')}
        layers += {'10':dict(type='LinearLayer', in_features=84, out_features=self.num_classes)}
        model_spec = dict(model_spec=layers)
        return model_spec


class CNN_IMG_MOBILENETV1_28K_NPU(GenericModelWithSpec):
    """
    NPU-compliant MobileNetV1-inspired tiny model.
    - ~28K parameters

    Similarity to MobileNetV1:
    - Uses MobileNetV1-style depthwise separable blocks:
      Depthwise 3x3 convolution followed by Pointwise 1x1 convolution
    - Uses repeated DWCONV + PWCONV blocks for efficient spatial filtering and channel mixing
    - Uses progressive downsampling and global average pooling before the final classifier

    Architecture:
    BatchNorm -> Conv3x3/s2 -> [DWConv3x3/s2 + PWConv1x1] -> [DWConv3x3 + PWConv1x1] -> [DWConv3x3/s2 + PWConv1x1] -> [DWConv3x3 + PWConv1x1] -> [DWConv3x3/s2 + PWConv1x1] -> [DWConv3x3 + PWConv1x1] -> AdaptiveAvgPool -> FC
    """
    def __init__(self, config, input_features=(96, 128), variables=3, num_classes=10):
        super().__init__(config, input_features=input_features, variables=variables,
                         num_classes=num_classes)
        self.model_spec = self.gen_model_spec()
        self._init_model_from_spec(model_spec=self.model_spec, variables=self.variables,
                                   input_features=self.input_features, num_classes=self.num_classes)

    def gen_model_spec(self):
        layers = py_utils.DictPlus()

        # Input: variables x 96 x 128
        layers += {'0' : dict(type='BatchNormLayer', num_features=self.variables)}

        # Stem: 96x128 -> 48x64
        # Reduced from 16 output channels to 8.
        layers += {'1' : dict(type='ConvBNReLULayer', in_channels=self.variables, out_channels=8,   kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))}

        # Block 1: 48x64 -> 24x32
        # Downsample before channel expansion.
        layers += {'2' : dict(type='ConvBNReLULayer', in_channels=8,   out_channels=8,   kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), groups=8)}
        layers += {'3' : dict(type='ConvBNReLULayer', in_channels=8,   out_channels=16,  kernel_size=(1, 1), stride=(1, 1), padding=(0, 0))}

        # Block 2: 24x32 -> 24x32
        layers += {'4' : dict(type='ConvBNReLULayer', in_channels=16,  out_channels=16,  kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), groups=16)}
        layers += {'5' : dict(type='ConvBNReLULayer', in_channels=16,  out_channels=32,  kernel_size=(1, 1), stride=(1, 1), padding=(0, 0))}

        # Block 3: 24x32 -> 12x16
        layers += {'6' : dict(type='ConvBNReLULayer', in_channels=32,  out_channels=32,  kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), groups=32)}
        layers += {'7' : dict(type='ConvBNReLULayer', in_channels=32,  out_channels=48,  kernel_size=(1, 1), stride=(1, 1), padding=(0, 0))}

        # Block 4: 12x16 -> 12x16
        layers += {'8' : dict(type='ConvBNReLULayer', in_channels=48,  out_channels=48,  kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), groups=48)}
        layers += {'9' : dict(type='ConvBNReLULayer', in_channels=48,  out_channels=64,  kernel_size=(1, 1), stride=(1, 1), padding=(0, 0))}

        # Block 5: 12x16 -> 6x8
        layers += {'10': dict(type='ConvBNReLULayer', in_channels=64,  out_channels=64,  kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), groups=64)}
        layers += {'11': dict(type='ConvBNReLULayer', in_channels=64,  out_channels=96,  kernel_size=(1, 1), stride=(1, 1), padding=(0, 0))}

        # Block 6: 6x8 -> 6x8
        layers += {'12': dict(type='ConvBNReLULayer', in_channels=96,  out_channels=96,  kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), groups=96)}
        layers += {'13': dict(type='ConvBNReLULayer', in_channels=96,  out_channels=128, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0))}

        # Global average pooling: 128 x 6 x 8 -> 128 x 1 x 1
        layers += {'14': dict(type='AdaptiveAvgPoolLayer', output_size=(1, 1))}
        layers += {'15': dict(type='ReshapeLayer', ndim=2)}

        # Classifier: in_features=128
        layers += {'16': dict(type='LinearLayer', in_features=128, out_features=self.num_classes)}

        model_spec = dict(model_spec=layers)
        return model_spec

class CNN_IMG_MOBILENETV1_025_NPU(GenericModelWithSpec):
    """
    NPU-compliant MobileNetV1 with width multiplier 0.25 (the MLPerf Tiny Visual Wake Words reference architecture).
    - ~214K parameters, ~7.5M MACs at 3x96x96
    - Built for Visual Wake Words (person / no person, 2 classes) at 96x96 RGB; any input size / class count works.

    Architecture (channels at width 0.25):
    BatchNorm -> Conv3x3/s2 (8) -> 13 x [DWConv3x3 + PWConv1x1] with strides 1,2,1,2,1,2,1,1,1,1,1,2,1 and
    output channels 16, 32, 32, 64, 64, 128, 128 x5, 256, 256 -> AdaptiveAvgPool -> FC

    Differences from the reference: ReLU instead of ReLU6 (TINPU clips ReLU outputs to the uint8 range, a ReLU6 would
    add a float Clip) and a leading BatchNorm for input normalization, like the other NPU image models. No residual adds.
    Compiled for AM13E230 (TI NPU, 3x96x96, trained): RW ~78 KB unpatched, so it fits the 88 KB SRAM without patching.
    """
    WIDTH_MULT = 0.25
    # (output channels at width 1.0, stride) of the 13 depthwise-separable blocks
    BLOCKS = [(64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2)] + [(512, 1)] * 5 + [(1024, 2), (1024, 1)]

    def __init__(self, config, input_features=(96, 96), variables=3, num_classes=2):
        super().__init__(config, input_features=input_features, variables=variables,
                         num_classes=num_classes)
        self.model_spec = self.gen_model_spec()
        self._init_model_from_spec(model_spec=self.model_spec, variables=self.variables,
                                   input_features=self.input_features, num_classes=self.num_classes)

    def gen_model_spec(self):
        layers = py_utils.DictPlus()
        layers += {'0': dict(type='BatchNormLayer', num_features=self.variables)}
        c = int(32 * self.WIDTH_MULT)
        layers += {'1': dict(type='ConvBNReLULayer', in_channels=self.variables, out_channels=c, kernel_size=(3, 3),
                             stride=(2, 2), padding=(1, 1))}
        k = 2
        for co, s in self.BLOCKS:
            co = int(co * self.WIDTH_MULT)
            layers += {str(k): dict(type='ConvBNReLULayer', in_channels=c, out_channels=c, kernel_size=(3, 3),
                                    stride=(s, s), padding=(1, 1), groups=c)}
            layers += {str(k + 1): dict(type='ConvBNReLULayer', in_channels=c, out_channels=co, kernel_size=(1, 1),
                                        stride=(1, 1), padding=(0, 0))}
            c, k = co, k + 2
        layers += {str(k): dict(type='AdaptiveAvgPoolLayer', output_size=(1, 1))}
        layers += {str(k + 1): dict(type='ReshapeLayer', ndim=2)}
        layers += {str(k + 2): dict(type='LinearLayer', in_features=c, out_features=self.num_classes)}
        return dict(model_spec=layers)


class CNN_IMG_MOBILENETV2_58K_NPU(GenericModelWithSpec):
    """
    NPU-compliant MobileNetV2-inspired probe model.                                                                                                                          Closest possible sequential approximation of MobileNetV2

    """
    def __init__(self, config, input_features=(128, 128), variables=3, num_classes=4):
        super().__init__(
            config,
            input_features=input_features,
            variables=variables,
            num_classes=num_classes,
        )

        stem_ch = 16
        final_ch = 96

        self.stem = torch.nn.Sequential(
            torch.nn.BatchNorm2d(num_features=self.variables),
            torch.nn.Conv2d(
                self.variables, stem_ch,
                kernel_size=(3, 3),
                stride=(2, 2),
                padding=(1, 1),
                bias=False,
            ),
            torch.nn.BatchNorm2d(stem_ch),
            torch.nn.ReLU(),
        )

        cfg = [
            (1, 16, 1, 1),
            (2, 24, 2, 2),
            (2, 24, 1, 1),
            (2, 32, 2, 2),
            (2, 32, 1, 1),
            (2, 48, 2, 2),
        ]

        blocks = []
        in_ch = stem_ch

        for expansion_ratio, out_ch, repeats, stride in cfg:
            for block_idx in range(repeats):
                block_stride = stride if block_idx == 0 else 1

                blocks.append(
                    InvertedResidualBlockTinyQuantFriendly(
                        in_channels=in_ch,
                        out_channels=out_ch,
                        stride=block_stride,
                        expansion_ratio=expansion_ratio,
                    )
                )

                in_ch = out_ch

        self.blocks = torch.nn.Sequential(*blocks)

        self.head = torch.nn.Sequential(
            torch.nn.Conv2d(
                in_ch, final_ch,
                kernel_size=(1, 1),
                stride=(1, 1),
                padding=(0, 0),
                bias=False,
            ),
            torch.nn.BatchNorm2d(final_ch),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d((1, 1)),
            torch.nn.Flatten(start_dim=1),
            torch.nn.Linear(final_ch, self.num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


class InvertedResidualBlockTinyQuantFriendly(torch.nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion_ratio):
        super().__init__()

        hidden_channels = in_channels * expansion_ratio

        layers = []

        if expansion_ratio != 1:
            layers += [
                torch.nn.Conv2d(
                    in_channels, hidden_channels,
                    kernel_size=(1, 1),
                    stride=(1, 1),
                    padding=(0, 0),
                    bias=False,
                ),
                torch.nn.BatchNorm2d(hidden_channels),
                torch.nn.ReLU(),
            ]

        layers += [
            torch.nn.Conv2d(
                hidden_channels, hidden_channels,
                kernel_size=(3, 3),
                stride=(stride, stride),
                padding=(1, 1),
                groups=hidden_channels,
                bias=False,
            ),
            torch.nn.BatchNorm2d(hidden_channels),
            torch.nn.ReLU(),

            torch.nn.Conv2d(
                hidden_channels, out_channels,
                kernel_size=(1, 1),
                stride=(1, 1),
                padding=(0, 0),
                bias=False,
            ),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.ReLU(),
        ]

        self.block = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)
# Export all image classification models
__all__ = [
    'CNN_LENET5',
    'CNN_IMG_MOBILENETV1_28K_NPU',
    'CNN_IMG_MOBILENETV1_025_NPU',
    'CNN_IMG_MOBILENETV2_58K_NPU',
]
