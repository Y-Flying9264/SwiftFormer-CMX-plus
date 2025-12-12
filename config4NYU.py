import os
import os.path as osp
import sys
import time
import argparse
import numpy as np

from easydict import EasyDict as edict

C = edict()
config = C
cfg = C

# Global switch for FRM+
C.use_frm_plus = True

# CM-FRM confidence settings
C.frm_plus = edict()
C.frm_plus.use_conf = True                   # False: disable pixel-wise confidence
C.frm_plus.use_learnable_lambda = True       # False: use constant lambda_c/lambda_s (see below)
C.frm_plus.lambda_c_const = 0.5              # Used in only-conf / baseline cases
C.frm_plus.lambda_s_const = 0.5
C.frm_plus.lambda_init = 0.5                 # Initial target for learnable lambda (close to 0.5)
C.frm_plus.conf_init = 0.95                  # High initial confidence to avoid excessive early suppression
C.frm_plus.cgate_reduction = 8               # Channel gate MLP reduction ratio
C.frm_plus.sgate_reduction = 4               # Spatial gate reduction ratio
C.frm_plus.conf_reduction = 4                # Confidence head reduction ratio

C.seed = 12345

remoteip = os.getcwd()
C.root_dir = os.path.abspath(os.path.join(os.getcwd(), "./"))
C.abs_dir = osp.realpath(".")

# Dataset config
C.dataset_name = "NYUDepthv2"
C.dataset_path = osp.join(C.root_dir, "datasets", "NYUDepthv2")

C.rgb_root_folder = osp.join(C.dataset_path, "RGB")
C.rgb_format = ".jpg"

C.gt_root_folder = osp.join(C.dataset_path, "Labels")
C.gt_format = ".png"
C.gt_transform = True

# Set True if label 0 is invalid; alternatively update _transform_gt in dataloader.RGBXDataset.
C.x_root_folder = osp.join(C.dataset_path, "HHA")
C.x_format = ".png"
C.x_is_single_channel = False  # True for raw depth/thermal/aolp/dolp (single-channel) inputs

C.train_source = osp.join(C.dataset_path, "train.txt")
C.eval_source = osp.join(C.dataset_path, "test.txt")

C.is_test = False

# The values below will be overwritten by auto-counting from txt later in this file.
C.num_train_imgs = 795
C.num_eval_imgs = 654

C.num_classes = 40
C.class_names = [
    "wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window",
    "bookshelf", "picture", "counter", "blinds", "desk", "shelves", "curtain",
    "dresser", "pillow", "mirror", "floor mat", "clothes", "ceiling", "books",
    "refridgerator", "television", "paper", "towel", "shower curtain", "box",
    "whiteboard", "person", "night stand", "toilet", "sink", "lamp", "bathtub",
    "bag", "otherstructure", "otherfurniture", "otherprop",
]

# Image config
C.background = 255
C.image_height = 480
C.image_width = 640
C.norm_mean = np.array([0.485, 0.456, 0.406])
C.norm_std = np.array([0.229, 0.224, 0.225])

# Network config
C.backbone = "swiftformer_s"  # Remember to update the pretrained path below if needed.
C.pretrained_model = C.root_dir + "/pretrained/swiftformer/SwiftFormer_S.pth"

# C.backbone = "mit_b2"
# C.pretrained_model = C.root_dir + "/pretrained/segformer/mit_b2.pth"

# C.backbone = "swiftformer_l1"
# C.pretrained_model = C.root_dir + "/pretrained/swiftformer/SwiftFormer_L1.pth"

C.decoder = "MLPDecoder"
C.decoder_embed_dim = 512
C.optimizer = "AdamW"

# Attention Gate (AG) switch
C.use_ag = True               # True: enable AG; False: disable
C.ag_mid = 32                 # Typical range: 16~64
C.ag_use_dwconv = True        # Use depthwise conv for local modelling
C.ag_stages = (1, 1, 1)       # (C1<-C2, C2<-C3, C3<-C4)

# Training config
C.lr = 6e-5
C.lr_power = 0.9
C.momentum = 0.9
C.weight_decay = 0.01
C.batch_size = 8
C.nepochs = 400

C.num_workers = 8
C.train_scale_array = [0.5, 0.75, 1, 1.25, 1.5, 1.75]
C.warm_up_epoch = 10


def _count_lines(path: str) -> int:
    """Return the number of lines in a text file; return 0 if the file does not exist."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        return 0


C.num_train_imgs = _count_lines(C.train_source)
C.num_eval_imgs = _count_lines(C.eval_source)
C.niters_per_epoch = max(1, C.num_train_imgs // C.batch_size + 1)

C.fix_bias = True
C.bn_eps = 1e-3
C.bn_momentum = 0.1

# Evaluation config
C.eval_iter = 25
C.eval_stride_rate = 2 / 3
C.eval_scale_array = [1]      # e.g. [0.75, 1, 1.25]
C.eval_flip = False
C.eval_crop_size = [480, 640]  # [height, width]

# Checkpoint config
C.checkpoint_start_epoch = 250
C.checkpoint_step = 25


def add_path(path: str) -> None:
    """Prepend a path to sys.path if it is not already present."""
    if path not in sys.path:
        sys.path.insert(0, path)


add_path(osp.join(C.root_dir))

C.log_dir = osp.abspath("log_" + C.dataset_name + "_" + C.backbone)
C.tb_dir = osp.abspath(osp.join(C.log_dir, "tb"))
C.log_dir_link = C.log_dir
C.checkpoint_dir = osp.abspath(osp.join(C.log_dir, "checkpoint"))

exp_time = time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())
C.log_file = C.log_dir + "/log_" + exp_time + ".log"
C.link_log_file = C.log_file + "/log_last.log"
C.val_log_file = C.log_dir + "/val_" + exp_time + ".log"
C.link_val_log_file = C.log_dir + "/val_last.log"

if __name__ == "__main__":
    print(config.nepochs)
    parser = argparse.ArgumentParser()
    parser.add_argument("-tb", "--tensorboard", default=False, action="store_true")
    args = parser.parse_args()

    if args.tensorboard:
        open_tensorboard()
