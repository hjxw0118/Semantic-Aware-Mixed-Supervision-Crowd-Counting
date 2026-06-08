# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F


class UPerHead(nn.Module):
    def __init__(self, in_channels, channels, pool_scales=(1,2,3,6), num_classes=2, align_corners=False):
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.align_corners = align_corners

        # PSP Module
        self.psp_modules = PPM(pool_scales, in_channels[-1], channels, align_corners)
        self.bottleneck = ConvModule(in_channels[-1] + len(pool_scales) * channels, channels, 3, padding=1)
        # FPN Module
        self.lateral_convs = nn.ModuleList([
            ConvModule(c, channels, 1) for c in in_channels[:-1]
        ])
        self.fpn_convs = nn.ModuleList([
            ConvModule(channels, channels, 3, padding=1) for _ in in_channels[:-1]
        ])
        self.fpn_bottleneck = ConvModule(len(in_channels) * channels, channels, 3, padding=1)
        self.cls_seg = nn.Conv2d(channels, num_classes, 1)
    
    def psp_forward(self, inputs):
       
        x = inputs[-1]
        psp_outs = [x]
        psp_outs.extend(self.psp_modules(x))
        psp_outs = torch.cat(psp_outs, dim=1)
        output = self.bottleneck(psp_outs)
        return output

    def _forward_feature(self, inputs):
        # build laterals
        laterals = [
            lateral_conv(inputs[i])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]
        
        laterals.append(self.psp_forward(inputs))

        # build top-down path
        used_backbone_levels = len(laterals)
        for i in range(used_backbone_levels - 1, 0, -1):
            prev_shape = laterals[i - 1].shape[2:]
            laterals[i - 1] = laterals[i - 1] + resize(
                laterals[i],
                size=prev_shape,
                mode='bilinear',
                align_corners=self.align_corners)

        # build outputs
        fpn_outs = [
            self.fpn_convs[i](laterals[i])
            for i in range(used_backbone_levels - 1)
        ]
        # append psp feature
        fpn_outs.append(laterals[-1])
        
        
        # for i, fpn_out in enumerate(fpn_outs):
        #     print(f'fpn_outs[{i}] shape: {fpn_out.shape}')
        feat_pool1 = fpn_outs[1]
        feat_pool2 = fpn_outs[2]
        feat_pool3 = fpn_outs[3]
        for i in range(len(fpn_outs)):
            fpn_outs[i] = resize(
                fpn_outs[i],
                size=fpn_outs[0].shape[2:],
                mode='bilinear',
                align_corners=self.align_corners)
        fpn_outs = torch.cat(fpn_outs, dim=1)
        feats = self.fpn_bottleneck(fpn_outs)
        return feats , feat_pool2 ,feat_pool1 , feat_pool3

    def forward(self, inputs):
        output, low_feat , feat_pool1 , feat_pool3= self._forward_feature(inputs)
        output = self.cls_seg(output)
        # print(output.shape)
        pool1 = feat_pool1
        pool2 = low_feat
        pool3 = feat_pool3
        return output, pool1, pool2, pool3



class ConvModule(nn.Sequential):
    """A simplified ConvModule: Conv2d + BatchNorm2d + ReLU."""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

def resize(input, size=None, scale_factor=None, mode='bilinear', align_corners=False):
    """Wrapper for F.interpolate, matching MMSeg style."""
    return F.interpolate(input, size=size, scale_factor=scale_factor, mode=mode, align_corners=align_corners)

class PPM(nn.ModuleList):
    """Pooling Pyramid Module (Simplified, without cfg)."""

    def __init__(self, pool_scales, in_channels, channels, align_corners):
        super().__init__()
        self.pool_scales = pool_scales
        self.align_corners = align_corners
        self.in_channels = in_channels
        self.channels = channels
        for pool_scale in pool_scales:
            self.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(pool_scale),
                    ConvModule(self.in_channels, self.channels, kernel_size=1)
                )
            )

    def forward(self, x):
        """Forward function."""
        ppm_outs = []
        for ppm in self:
            
            ppm_out = ppm(x)
            upsampled_ppm_out = resize(
                ppm_out,
                size=x.size()[2:],
                mode='bilinear',
                align_corners=self.align_corners)
            ppm_outs.append(upsampled_ppm_out)
        return ppm_outs
    
