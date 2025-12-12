import torch
import torch.nn as nn

from .swiftformer import SwiftFormer_S, SwiftFormer_L1
from ..net_utils import FeatureFusionModule as FFM
from ..net_utils import FeatureRectifyModule as FRM


class DualSwiftFormerBase(nn.Module):
    def __init__(self, variant='S', norm_fuse=nn.BatchNorm2d, fuse_cfg=None):
        super().__init__()

        if variant.lower() == 's':
            self.embed_dims = [48, 64, 168, 224]
            self.default_heads = [1, 2, 4, 8]
            self.rgb_backbone = SwiftFormer_S(fork_feat=True)
            self.x_backbone = SwiftFormer_S(fork_feat=True)
        elif variant.lower() in ['l1', 'b', 'swiftformer_l1', 'swiftformer_b']:
            self.embed_dims = [48, 96, 192, 384]
            self.default_heads = [1, 2, 4, 8]
            self.rgb_backbone = SwiftFormer_L1(fork_feat=True)
            self.x_backbone = SwiftFormer_L1(fork_feat=True)
        else:
            raise ValueError(f'Unsupported SwiftFormer variant: {variant}')

        self.fuse_cfg = fuse_cfg or {}

        r_os4 = self.fuse_cfg.get('r_os4', 1)
        r_os8 = self.fuse_cfg.get('r_os8', 1)
        r_os16 = self.fuse_cfg.get('r_os16', 1)
        r_os32 = self.fuse_cfg.get('r_os32', 1)

        h_os4 = self.fuse_cfg.get('h_os4', self.default_heads[0])
        h_os8 = self.fuse_cfg.get('h_os8', self.default_heads[1])
        h_os16 = self.fuse_cfg.get('h_os16', self.default_heads[2])
        h_os32 = self.fuse_cfg.get('h_os32', self.default_heads[3])

        r_list = [r_os4, r_os8, r_os16, r_os32]
        h_list = [h_os4, h_os8, h_os16, h_os32]

        print(f"[FuseCfg] reduction per level = {r_list}, heads per level = {h_list}")

        self.FRMs = nn.ModuleList([FRM(dim=self.embed_dims[i], reduction=r_list[i]) for i in range(4)])
        self.FFMs = nn.ModuleList(
            [
                FFM(dim=self.embed_dims[i], reduction=r_list[i], num_heads=h_list[i], norm_layer=norm_fuse)
                for i in range(4)
            ]
        )

    def init_weights(self, pretrained=None):
        if pretrained is None:
            return

        ckpt = torch.load(pretrained, map_location='cpu')
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            state_dict = ckpt['state_dict']
        elif isinstance(ckpt, dict) and 'model' in ckpt:
            state_dict = ckpt['model']
        else:
            state_dict = ckpt

        cleaned = {
            k.replace('module.', ''): v
            for k, v in state_dict.items()
            if not (k.startswith('head') or k.startswith('dist_head'))
        }

        def _load_with_report(m, tag):
            miss, unexp = m.load_state_dict(cleaned, strict=False)
            loaded = len(cleaned) - len(miss)
            print(f"[Pretrain:{tag}] loaded={loaded} / {len(cleaned)} | missing={len(miss)} | unexpected={len(unexp)}")

        _load_with_report(self.rgb_backbone, "RGB")
        _load_with_report(self.x_backbone, "X")

    def forward(self, x_rgb, x_x):
        feats_rgb = self.rgb_backbone(x_rgb)
        feats_x = self.x_backbone(x_x)
        assert len(feats_rgb) == 4 and len(feats_x) == 4, "SwiftFormer must output 4 stages with fork_feat=True"

        outs = []
        for i in range(4):
            fr, fx = self.FRMs[i](feats_rgb[i], feats_x[i])
            fused = self.FFMs[i](fr, fx)
            outs.append(fused)
        return outs


class swiftformer_s(DualSwiftFormerBase):
    def __init__(self, fuse_cfg=None, norm_fuse=nn.BatchNorm2d, **kwargs):
        super().__init__(variant='S', norm_fuse=norm_fuse, fuse_cfg=fuse_cfg)


class swiftformer_l1(DualSwiftFormerBase):
    def __init__(self, fuse_cfg=None, norm_fuse=nn.BatchNorm2d, **kwargs):
        super().__init__(variant='l1', norm_fuse=norm_fuse, fuse_cfg=fuse_cfg)
