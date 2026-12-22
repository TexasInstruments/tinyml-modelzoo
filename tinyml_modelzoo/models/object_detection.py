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

"""Object detection models."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import GenericModelWithSpec


def _conv_bn_relu(cin, cout, kernel_size=1, stride=1, padding=0, groups=1, conv=nn.Conv2d):
    return nn.Sequential(conv(cin, cout, kernel_size, stride, padding, groups=groups),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def _pw_dw(cin, cout):
    """1x1 conv followed by a depthwise 3x3 conv, each with BN + ReLU."""
    return nn.Sequential(*_conv_bn_relu(cin, cout), *_conv_bn_relu(cout, cout, 3, 1, 1, groups=cout))


def _pred(cin, cout):
    """Prediction conv: 1x1 conv, ReLU, depthwise 3x3 conv (raw output)."""
    return nn.Sequential(nn.Conv2d(cin, cout, 1), nn.ReLU(inplace=True), nn.Conv2d(cout, cout, 3, 1, 1, groups=cout))


class _Lateral(nn.Module):
    """FPN lateral: a shared 1x1 conv feeds a depthwise 3x3 (to the head) and a 2x transposed-conv upsample (to the finer level)."""
    def __init__(self, c):
        super().__init__()
        self.pw = _conv_bn_relu(c, c)
        self.dw = _conv_bn_relu(c, c, 3, 1, 1, groups=c)
        self.up = _conv_bn_relu(c, c, 2, 2, conv=nn.ConvTranspose2d)

    def forward(self, x):
        x = self.pw(x)
        return self.dw(x), self.up(x)


class YUNET_NPU(GenericModelWithSpec):
    """
    YuNet-style anchor-free face detector for the AM13E230 NPU.

    Expected Input : (N, 1, 96, 192) grayscale, raw 0-255 (H and W multiples of 32)

    Architecture: 4x4 stride-4 stem -> 4 stages of 1x1 + depthwise 3x3 convs (strides 4/8/16/32) -> FPN with
    transposed-conv upsampling -> per-level cls / obj / bbox / landmark convs (strides 8/16/32). Prediction conv
    outputs are padded to multiples of 4 for the NPU and sliced in forward.

    Output: (cls, bbox, obj, kps), each a list of 3 NCHW maps; during ONNX export (cls, obj, bbox, kps) as
    [N, HW, C] with sigmoid applied to cls and obj.
    """

    STRIDES = (8, 16, 32)
    ONNX_OUTPUT_NAMES = ([f"cls_{s}" for s in STRIDES] + [f"obj_{s}" for s in STRIDES]
                         + [f"bbox_{s}" for s in STRIDES] + [f"kps_{s}" for s in STRIDES])

    def __init__(self, config=None, input_features=(96, 192), variables=1, num_classes=1):
        super().__init__(config, input_features=input_features, variables=variables, num_classes=num_classes)
        w = 48   # FPN / head width
        self.stem = _conv_bn_relu(int(self.variables), 16, 4, 4)
        self.stages = nn.ModuleList([
            nn.Sequential(_pw_dw(16, 16), _pw_dw(16, 16), _pw_dw(16, 20)),                    # stride 4
            nn.Sequential(_pw_dw(20, 20), _pw_dw(20, 80), _pw_dw(80, 80), _pw_dw(80, 80)),    # stride 8
            nn.Sequential(_pw_dw(80, 80), _pw_dw(80, 128)),                                   # stride 16
            nn.Sequential(_pw_dw(128, 128), _pw_dw(128, 128)),                                # stride 32
        ])
        self.proj = nn.ModuleList([_conv_bn_relu(c, w) for c in (80, 128, 128)])
        self.neck = nn.ModuleList([_pw_dw(w, w), _Lateral(w), _Lateral(w)])
        self.share = nn.ModuleList([_pw_dw(w, w) for _ in self.STRIDES])
        self.cls = nn.ModuleList([_pred(w, 4) for _ in self.STRIDES])
        self.bbox = nn.ModuleList([_pred(w, 4) for _ in self.STRIDES])
        self.obj = nn.ModuleList([_pred(w, 4) for _ in self.STRIDES])
        self.kps = nn.ModuleList([_pred(w, 12) for _ in self.STRIDES])

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        feats = []
        for i, stage in enumerate(self.stages):
            if i > 0:
                x = F.max_pool2d(x, 2)
            x = stage(x)
            if i > 0:
                feats.append(self.proj[i - 1](x))

        p8, p16, p32 = feats
        p32, up = self.neck[2](p32)
        p16, up = self.neck[1](p16 + up)
        p8 = self.neck[0](p8 + up)

        feats = [share(f) for f, share in zip((p8, p16, p32), self.share)]
        cls = [m(f)[:, :1] for f, m in zip(feats, self.cls)]
        bbox = [m(f)[:, :4] for f, m in zip(feats, self.bbox)]
        obj = [m(f)[:, :1] for f, m in zip(feats, self.obj)]
        kps = [m(f)[:, :10] for f, m in zip(feats, self.kps)]

        if torch.onnx.is_in_onnx_export():
            def flat(t, c):
                return t.permute(0, 2, 3, 1).reshape(t.shape[0], -1, c)
            return ([flat(t, 1).sigmoid() for t in cls], [flat(t, 1).sigmoid() for t in obj],
                    [flat(t, 4) for t in bbox], [flat(t, 10) for t in kps])
        return cls, bbox, obj, kps


__all__ = [
    'YUNET_NPU',
]
