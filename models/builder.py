import torch.nn as nn
import torch.nn.functional as F

from . import net_utils as _nu
from engine.logger import get_logger
from utils.init_func import init_weight

logger = get_logger()


class EncoderDecoder(nn.Module):
    def __init__(
        self,
        cfg=None,
        criterion=nn.CrossEntropyLoss(reduction="mean", ignore_index=255),
        norm_layer=nn.BatchNorm2d,
    ):
        super(EncoderDecoder, self).__init__()
        self.channels = [64, 128, 320, 512]
        self.norm_layer = norm_layer

        # FRM+: before importing any backbone, override class-level defaults and swap the alias if enabled.
        if getattr(cfg, "use_frm_plus", False):
            p = getattr(cfg, "frm_plus", None)
            if p is not None:
                _nu.FeatureRectifyModulePlus.USE_CONF = getattr(
                    p, "use_conf", _nu.FeatureRectifyModulePlus.USE_CONF
                )
                _nu.FeatureRectifyModulePlus.USE_LEARNABLE_LAMBDA = getattr(
                    p, "use_learnable_lambda", _nu.FeatureRectifyModulePlus.USE_LEARNABLE_LAMBDA
                )
                _nu.FeatureRectifyModulePlus.LAMBDA_C_CONST = getattr(
                    p, "lambda_c_const", _nu.FeatureRectifyModulePlus.LAMBDA_C_CONST
                )
                _nu.FeatureRectifyModulePlus.LAMBDA_S_CONST = getattr(
                    p, "lambda_s_const", _nu.FeatureRectifyModulePlus.LAMBDA_S_CONST
                )
                _nu.FeatureRectifyModulePlus.LAMBDA_INIT = getattr(
                    p, "lambda_init", _nu.FeatureRectifyModulePlus.LAMBDA_INIT
                )
                _nu.FeatureRectifyModulePlus.CONF_INIT = getattr(
                    p, "conf_init", _nu.FeatureRectifyModulePlus.CONF_INIT
                )
                _nu.FeatureRectifyModulePlus.CGATE_REDUCTION = getattr(
                    p, "cgate_reduction", _nu.FeatureRectifyModulePlus.CGATE_REDUCTION
                )
                _nu.FeatureRectifyModulePlus.SGATE_REDUCTION = getattr(
                    p, "sgate_reduction", _nu.FeatureRectifyModulePlus.SGATE_REDUCTION
                )
                _nu.FeatureRectifyModulePlus.CONF_REDUCTION = getattr(
                    p, "conf_reduction", _nu.FeatureRectifyModulePlus.CONF_REDUCTION
                )

            _nu.FeatureRectifyModule = _nu.FeatureRectifyModulePlus
            logger.info("[FRM+] Enabled: FeatureRectifyModule -> FeatureRectifyModulePlus")
        else:
            logger.info("[FRM] Using baseline FeatureRectifyModule")

        if cfg.backbone == "swin_s":
            logger.info("Using backbone: Swin-Transformer-small")
            from .encoders.dual_swin import swin_s as backbone

            self.channels = [96, 192, 384, 768]
            self.backbone = backbone(norm_fuse=norm_layer)
        elif cfg.backbone == "swin_b":
            logger.info("Using backbone: Swin-Transformer-Base")
            from .encoders.dual_swin import swin_b as backbone

            self.channels = [128, 256, 512, 1024]
            self.backbone = backbone(norm_fuse=norm_layer)
        elif cfg.backbone == "mit_b5":
            logger.info("Using backbone: Segformer-B5")
            from .encoders.dual_segformer import mit_b5 as backbone

            self.backbone = backbone(norm_fuse=norm_layer)
        elif cfg.backbone == "mit_b4":
            logger.info("Using backbone: Segformer-B4")
            from .encoders.dual_segformer import mit_b4 as backbone

            self.backbone = backbone(norm_fuse=norm_layer)
        elif cfg.backbone == "mit_b2":
            logger.info("Using backbone: Segformer-B2")
            from .encoders.dual_segformer import mit_b2 as backbone

            self.backbone = backbone(norm_fuse=norm_layer)
        elif cfg.backbone == "mit_b1":
            logger.info("Using backbone: Segformer-B1")
            from .encoders.dual_segformer import mit_b0 as backbone

            self.backbone = backbone(norm_fuse=norm_layer)
        elif cfg.backbone == "mit_b0":
            logger.info("Using backbone: Segformer-B0")
            self.channels = [32, 64, 160, 256]
            from .encoders.dual_segformer import mit_b0 as backbone

            self.backbone = backbone(norm_fuse=norm_layer)
        elif cfg.backbone == "swiftformer_s":
            logger.info("Using backbone: SwiftFormer-S")
            from .encoders.dual_swiftformer import swiftformer_s as backbone

            self.channels = [48, 64, 168, 224]
            self.backbone = backbone(norm_fuse=norm_layer, fuse_cfg=getattr(cfg, "fuse_cfg", None))
        elif cfg.backbone in ["swiftformer_l1", "swiftformer_b"]:
            logger.info("Using backbone: SwiftFormer-L1")
            from .encoders.dual_swiftformer import swiftformer_l1 as backbone

            self.channels = [48, 96, 192, 384]
            self.backbone = backbone(norm_fuse=norm_layer, fuse_cfg=getattr(cfg, "fuse_cfg", None))
        else:
            logger.info("Using backbone: Segformer-B2")
            from .encoders.dual_segformer import mit_b2 as backbone

            self.backbone = backbone(norm_fuse=norm_layer)

        self.aux_head = None

        if cfg.decoder == "MLPDecoder":
            logger.info("Using MLP Decoder")
            from .decoders.MLPDecoder import DecoderHead

            self.decode_head = DecoderHead(
                in_channels=self.channels,
                num_classes=cfg.num_classes,
                norm_layer=norm_layer,
                embed_dim=cfg.decoder_embed_dim,
                use_ag=getattr(cfg, "use_ag", False),
                ag_mid=getattr(cfg, "ag_mid", 32),
                ag_use_dwconv=getattr(cfg, "ag_use_dwconv", True),
                ag_stages=getattr(cfg, "ag_stages", (1, 1, 1)),
            )
        elif cfg.decoder == "UPernet":
            logger.info("Using Upernet Decoder")
            from .decoders.UPernet import UPerHead

            self.decode_head = UPerHead(
                in_channels=self.channels,
                num_classes=cfg.num_classes,
                norm_layer=norm_layer,
                channels=512,
            )
            from .decoders.fcnhead import FCNHead

            self.aux_index = 2
            self.aux_rate = 0.4
            self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)
        elif cfg.decoder == "deeplabv3+":
            logger.info("Using Decoder: DeepLabV3+")
            from .decoders.deeplabv3plus import DeepLabV3Plus as Head

            self.decode_head = Head(in_channels=self.channels, num_classes=cfg.num_classes, norm_layer=norm_layer)
            from .decoders.fcnhead import FCNHead

            self.aux_index = 2
            self.aux_rate = 0.4
            self.aux_head = FCNHead(self.channels[2], cfg.num_classes, norm_layer=norm_layer)
        else:
            logger.info("No decoder (FCN-32s)")
            from .decoders.fcnhead import FCNHead

            self.decode_head = FCNHead(
                in_channels=self.channels[-1],
                kernel_size=3,
                num_classes=cfg.num_classes,
                norm_layer=norm_layer,
            )

        self.criterion = criterion
        if self.criterion:
            self.init_weights(cfg, pretrained=cfg.pretrained_model)

    def init_weights(self, cfg, pretrained=None):
        if pretrained:
            logger.info("Loading pretrained model: {}".format(pretrained))
            self.backbone.init_weights(pretrained=pretrained)

        logger.info("Initialising weights ...")
        init_weight(
            self.decode_head,
            nn.init.kaiming_normal_,
            self.norm_layer,
            cfg.bn_eps,
            cfg.bn_momentum,
            mode="fan_in",
            nonlinearity="relu",
        )
        if self.aux_head:
            init_weight(
                self.aux_head,
                nn.init.kaiming_normal_,
                self.norm_layer,
                cfg.bn_eps,
                cfg.bn_momentum,
                mode="fan_in",
                nonlinearity="relu",
            )

    def encode_decode(self, rgb, modal_x):
        """Encode images with the backbone and decode into a segmentation map matching the input size."""
        orisize = rgb.shape
        x = self.backbone(rgb, modal_x)
        out = self.decode_head.forward(x)
        out = F.interpolate(out, size=orisize[2:], mode="bilinear", align_corners=False)
        if self.aux_head:
            aux_fm = self.aux_head(x[self.aux_index])
            aux_fm = F.interpolate(aux_fm, size=orisize[2:], mode="bilinear", align_corners=False)
            return out, aux_fm
        return out

    def forward(self, rgb, modal_x, label=None):
        if self.aux_head:
            out, aux_fm = self.encode_decode(rgb, modal_x)
        else:
            out = self.encode_decode(rgb, modal_x)

        if label is not None:
            loss = self.criterion(out, label.long())
            if self.aux_head:
                loss += self.aux_rate * self.criterion(aux_fm, label.long())
            return loss

        return out
