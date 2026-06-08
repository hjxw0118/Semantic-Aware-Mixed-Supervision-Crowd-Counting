from Networks.uperhead import UPerHead
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import convnext_base, ConvNeXt_Base_Weights

class ConvNeXtBackbone(nn.Module):
    def __init__(self):
        super().__init__()

    
        feats =list(convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1).features.children())
        
        self.stem = nn.Sequential(*feats[0:2])
        self.stage1 = nn.Sequential(*feats[2:4])
        self.stage2 = nn.Sequential(*feats[4:6])
        self.stage3 = nn.Sequential(*feats[6:12])


        self.stage_channels = [128, 256, 512, 1024]  

    def forward(self, x):
        feats = []
        x1 = self.stem(x) 
        x2 = self.stage1(x1)
        stage1_feature = x2
        x3 = self.stage2(x2)
        stage2_feature = x3
        x4 = self.stage3(x3)
        deep_features = x4
        feats = [x1, x2, x3, x4]
        return feats,stage1_feature,stage2_feature
    
    
class SegmentationModel(nn.Module):
    def __init__(
        self,
        num_classes,
        pretrained_backbone=True,
        decode_channels=256,
        ppm_pool_scales=(1, 2, 3, 6),
        out_indices=[0, 1, 2, 3],
    ):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        super().__init__()
        
        self.backbone = ConvNeXtBackbone()
        self.decode_head = UPerHead(
            in_channels=[self.backbone.stage_channels[i] for i in out_indices],
            channels=decode_channels,
            num_classes=num_classes,
            pool_scales=ppm_pool_scales,
            align_corners=False
        )
        
        """Load the segmentation model weights here."""
        
        
        ckpt_path = '../'
        ckpt = torch.load(ckpt_path, map_location= device)
        state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt

        seg_state_dict = {
            k.replace('model_seg.', ''): v
            for k, v in state_dict.items()
            if k.startswith('model_seg.')
        }


        missing, unexpected = self.load_state_dict(seg_state_dict, strict=False)
        print(f"[SegModel] Loaded with missing keys: {missing}, unexpected keys: {unexpected}")
        all_frozen = True
        for param in self.parameters():
            param.requires_grad = False
            if param.requires_grad:
                all_frozen = False
        if all_frozen:
            print("finish")
        else:
            print("error")


    def forward(self, x):
        feats ,stage1_feature,stage2_feature= self.backbone(x)  # tuple: [c1, c2, c3, c4]
        out ,pool1, pool2, pool3 = self.decode_head(feats)  # [N, num_classes, H, W]
        # print(out.shape)
        out = F.interpolate(out, size=x.shape[2:], mode='bilinear', align_corners=False)
        return out,stage1_feature,stage2_feature,pool1, pool2, pool3

