import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        return self.proj(x)


class DecoderHead(nn.Module):
    def __init__(
        self,
        in_channels=[64, 128, 320, 512],
        num_classes=40,
        dropout_ratio=0.1,
        norm_layer=nn.BatchNorm2d,
        embed_dim=768,
        align_corners=False,
        use_ag: bool = False,
        ag_mid: int = 32,
        ag_use_dwconv: bool = True,
        ag_stages=(1, 1, 1),
    ):
        super().__init__()
        self.num_classes = num_classes
        self.align_corners = align_corners
        self.in_channels = in_channels

        self.use_ag = bool(use_ag)
        self.ag12 = bool(ag_stages[0])
        self.ag23 = bool(ag_stages[1])
        self.ag34 = bool(ag_stages[2])

        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio > 0 else None

        c1_in, c2_in, c3_in, c4_in = self.in_channels
        embedding_dim = embed_dim

        self.linear_c4 = MLP(input_dim=c4_in, embed_dim=embedding_dim)
        self.linear_c3 = MLP(input_dim=c3_in, embed_dim=embedding_dim)
        self.linear_c2 = MLP(input_dim=c2_in, embed_dim=embedding_dim)
        self.linear_c1 = MLP(input_dim=c1_in, embed_dim=embedding_dim)

        self.linear_fuse = nn.Sequential(
            nn.Conv2d(embedding_dim * 4, embedding_dim, kernel_size=1),
            norm_layer(embedding_dim),
            nn.ReLU(inplace=True),
        )
        self.linear_pred = nn.Conv2d(embedding_dim, self.num_classes, kernel_size=1)

        if self.use_ag:
            from ..modules.attention_gate import AttentionGate

            if self.ag12:
                self.AG12 = AttentionGate(
                    in_l=c1_in, in_h=c2_in, mid=ag_mid, use_dwconv=ag_use_dwconv, bn=True
                )
            if self.ag23:
                self.AG23 = AttentionGate(
                    in_l=c2_in, in_h=c3_in, mid=ag_mid, use_dwconv=ag_use_dwconv, bn=True
                )
            if self.ag34:
                self.AG34 = AttentionGate(
                    in_l=c3_in, in_h=c4_in, mid=ag_mid, use_dwconv=ag_use_dwconv, bn=True
                )

    def forward(self, inputs):
        c1, c2, c3, c4 = inputs

        if self.use_ag:
            if self.ag12:
                c1, _ = self.AG12(c1, c2)
            if self.ag23:
                c2, _ = self.AG23(c2, c3)
            if self.ag34:
                c3, _ = self.AG34(c3, c4)

        n = c4.size(0)
        _c4 = self.linear_c4(c4).permute(0, 2, 1).reshape(n, -1, c4.shape[2], c4.shape[3])
        _c3 = self.linear_c3(c3).permute(0, 2, 1).reshape(n, -1, c3.shape[2], c3.shape[3])
        _c2 = self.linear_c2(c2).permute(0, 2, 1).reshape(n, -1, c2.shape[2], c2.shape[3])
        _c1 = self.linear_c1(c1).permute(0, 2, 1).reshape(n, -1, c1.shape[2], c1.shape[3])

        _c4 = F.interpolate(
            _c4, size=c1.shape[2:], mode='bilinear', align_corners=self.align_corners
        )
        _c3 = F.interpolate(
            _c3, size=c1.shape[2:], mode='bilinear', align_corners=self.align_corners
        )
        _c2 = F.interpolate(
            _c2, size=c1.shape[2:], mode='bilinear', align_corners=self.align_corners
        )

        _c = self.linear_fuse(torch.cat([_c4, _c3, _c2, _c1], dim=1))
        if self.dropout is not None:
            _c = self.dropout(_c)
        x = self.linear_pred(_c)
        return x
