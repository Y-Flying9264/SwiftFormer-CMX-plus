import os
import os.path as osp
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn

from torch.nn.parallel import DistributedDataParallel

from tqdm import tqdm
from config import config
from dataloader.dataloader import get_train_loader
from dataloader.RGBXDataset import RGBXDataset
from engine.engine import Engine
from engine.logger import get_logger
from models.builder import EncoderDecoder as segmodel
from utils.init_func import group_weight
from utils.lr_policy import WarmUpPolyLR
from utils.pyt_utils import all_reduce_tensor

from tensorboardX import SummaryWriter

parser = argparse.ArgumentParser()
logger = get_logger()


def _build_criterion_with_optional_class_weights():
    """
    Enable class-balanced weights only for NYU-Depthv2; keep the default for other datasets.
    - Weight file: tools/weights_nyu_enet.npy
    - Mild smoothing: w ** 0.6 (to avoid extreme values)
    - Normalisation: mean ~= 1 to preserve the overall LR scale
    """
    cls_weights = None
    try:
        name = str(config.dataset_name).lower()
        if "nyu" in name:
            w_path = osp.join(config.root_dir, "tools", "weights_nyu_enet.npy")
            # To switch to an alternative set (if available):
            # w_path = osp.join(config.root_dir, "tools", "weights_nyu_loginv.npy")

            if osp.isfile(w_path):
                w_np = np.load(w_path).astype(np.float32)  # Expected shape: (40,)
                if hasattr(config, "num_classes") and w_np.shape[0] != int(config.num_classes):
                    logger.warning(
                        f"[ClassWeights] num_classes={getattr(config, 'num_classes', None)} "
                        f"but weights.shape={w_np.shape}; ignoring weights."
                    )
                else:
                    w_np = np.power(w_np, 0.6)
                    w_np = w_np * (len(w_np) / max(1.0, w_np.sum()))
                    cls_weights = torch.from_numpy(w_np)
                    logger.info(
                        f"[ClassWeights] load={w_path} "
                        f"min={w_np.min():.3f} max={w_np.max():.3f} mean={w_np.mean():.3f}"
                    )
            else:
                logger.warning(f"[ClassWeights] file not found: {w_path} -> falling back to uniform")
    except Exception as e:
        logger.warning(f"[ClassWeights] disabled due to: {e}")
        cls_weights = None

    # Do not call .cuda() here. When the criterion is attached to the model as a submodule,
    # it will be moved to the same device via model.to(device)/cuda().
    if cls_weights is not None:
        return nn.CrossEntropyLoss(weight=cls_weights, reduction="mean", ignore_index=config.background)
    return nn.CrossEntropyLoss(reduction="mean", ignore_index=config.background)


def main():
    with Engine(custom_parser=parser) as engine:
        args = parser.parse_args()

        cudnn.benchmark = True
        seed = config.seed
        if engine.distributed:
            seed = engine.local_rank
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        train_loader, train_sampler = get_train_loader(engine, RGBXDataset)
        config.niters_per_epoch = len(train_loader)

        if (engine.distributed and engine.local_rank == 0) or (not engine.distributed):
            tb_dir = config.tb_dir + "/{}".format(time.strftime("%b%d_%d-%H-%M", time.localtime()))
            generate_tb_dir = config.tb_dir + "/tb"
            tb = SummaryWriter(log_dir=tb_dir)
            engine.link_tb(tb_dir, generate_tb_dir)

        criterion = _build_criterion_with_optional_class_weights()

        if engine.distributed:
            BatchNorm2d = nn.SyncBatchNorm
        else:
            BatchNorm2d = nn.BatchNorm2d

        model = segmodel(cfg=config, criterion=criterion, norm_layer=BatchNorm2d)

        base_lr = config.lr
        if engine.distributed:
            base_lr = config.lr

        params_list = []
        params_list = group_weight(params_list, model, BatchNorm2d, base_lr)

        if config.optimizer == "AdamW":
            optimizer = torch.optim.AdamW(
                params_list,
                lr=base_lr,
                betas=(0.9, 0.999),
                weight_decay=config.weight_decay,
            )
        elif config.optimizer == "SGDM":
            optimizer = torch.optim.SGD(
                params_list,
                lr=base_lr,
                momentum=config.momentum,
                weight_decay=config.weight_decay,
            )
        else:
            raise NotImplementedError

        total_iteration = config.nepochs * config.niters_per_epoch
        lr_policy = WarmUpPolyLR(
            base_lr,
            config.lr_power,
            total_iteration,
            config.niters_per_epoch * config.warm_up_epoch,
        )

        if engine.distributed:
            logger.info(".............distributed training.............")
            if torch.cuda.is_available():
                model.cuda()
                model = DistributedDataParallel(
                    model,
                    device_ids=[engine.local_rank],
                    output_device=engine.local_rank,
                    find_unused_parameters=False,
                )
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)

        engine.register_state(dataloader=train_loader, model=model, optimizer=optimizer)
        if engine.continue_state_object:
            engine.restore_checkpoint()

        optimizer.zero_grad()
        model.train()
        logger.info("begin training:")

        for epoch in range(engine.state.epoch, config.nepochs + 1):
            if engine.distributed:
                train_sampler.set_epoch(epoch)

            bar_format = "{desc}[{elapsed}<{remaining},{rate_fmt}]"
            pbar = tqdm(range(config.niters_per_epoch), file=sys.stdout, bar_format=bar_format)
            dataloader = iter(train_loader)

            sum_loss = 0.0

            for idx in pbar:
                engine.update_iteration(epoch, idx)

                try:
                    minibatch = next(dataloader)
                except StopIteration:
                    dataloader = iter(train_loader)
                    minibatch = next(dataloader)

                imgs = minibatch["data"]
                gts = minibatch["label"]
                modal_xs = minibatch["modal_x"]

                imgs = imgs.cuda(non_blocking=True)
                gts = gts.cuda(non_blocking=True)
                modal_xs = modal_xs.cuda(non_blocking=True)

                aux_rate = 0.2
                loss = model(imgs, modal_xs, gts)

                if engine.distributed:
                    reduce_loss = all_reduce_tensor(loss, world_size=engine.world_size)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                current_idx = (epoch - 1) * config.niters_per_epoch + idx
                lr = lr_policy.get_lr(current_idx)

                for i in range(len(optimizer.param_groups)):
                    optimizer.param_groups[i]["lr"] = lr

                if engine.distributed:
                    sum_loss += reduce_loss.item()
                    print_str = (
                        "Epoch {}/{}".format(epoch, config.nepochs)
                        + " Iter {}/{}:".format(idx + 1, config.niters_per_epoch)
                        + " lr=%.4e" % lr
                        + " loss=%.4f total_loss=%.4f" % (reduce_loss.item(), (sum_loss / (idx + 1)))
                    )
                else:
                    sum_loss += loss.item()
                    print_str = (
                        "Epoch {}/{}".format(epoch, config.nepochs)
                        + " Iter {}/{}:".format(idx + 1, config.niters_per_epoch)
                        + " lr=%.4e" % lr
                        + " loss=%.4f total_loss=%.4f" % (loss.item(), (sum_loss / (idx + 1)))
                    )

                del loss
                pbar.set_description(print_str, refresh=False)

            if (engine.distributed and engine.local_rank == 0) or (not engine.distributed):
                tb.add_scalar("train_loss", sum_loss / len(pbar), epoch)

            if ((epoch >= config.checkpoint_start_epoch) and (epoch % config.checkpoint_step == 0)) or (
                epoch == config.nepochs
            ):
                if engine.distributed and engine.local_rank == 0:
                    engine.save_and_link_checkpoint(config.checkpoint_dir, config.log_dir, config.log_dir_link)
                elif not engine.distributed:
                    engine.save_and_link_checkpoint(config.checkpoint_dir, config.log_dir, config.log_dir_link)


if __name__ == "__main__":
    import torch.multiprocessing as mp

    mp.set_start_method("spawn", force=True)
    main()
