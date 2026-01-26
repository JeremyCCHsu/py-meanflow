# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
from pathlib import Path

import torch
from training.distributed_mode import is_main_process

import logging


def save_on_master(*args, **kwargs):
    if is_main_process():
        torch.save(*args, **kwargs)


def save_model(
    args, epoch, model_without_ddp, optimizer, lr_schedule,
):
    output_dir = Path(args.output_dir)
    epoch_name = str(epoch)

    checkpoint_paths = [output_dir / "checkpoint-last.pth",]
    if (epoch + 1) % 1000 == 0:  # hack to save disk
        checkpoint_paths.append(output_dir / ("checkpoint-%s.pth" % epoch_name))
    for checkpoint_path in checkpoint_paths:
        to_save = {
            "model": model_without_ddp.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_schedule": lr_schedule.state_dict(),
            "epoch": epoch,
            "args": args,
        }

        save_on_master(to_save, checkpoint_path)


def load_model(args, model_without_ddp, optimizer, lr_schedule):
    if args.resume:
        if args.resume.startswith("https"):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume, map_location="cpu", check_hash=True
            )
        else:
            checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model_without_ddp.load_state_dict(checkpoint["model"], strict=False)
        logging.info("Resume checkpoint %s" % args.resume)
        if (
            "optimizer" in checkpoint
            and "epoch" in checkpoint
            and not args.eval_only
        ):
            optimizer.load_state_dict(checkpoint["optimizer"])
            lr_schedule.load_state_dict(checkpoint["lr_schedule"])
            args.start_epoch = checkpoint["epoch"] + 1
            logging.info(f"Start epoch set to {args.start_epoch}")
            logging.info("With optim & sched!")
            if "args" in checkpoint and hasattr(checkpoint["args"], "lr"):
                ckpt_lr = checkpoint["args"].lr
                if args.lr != ckpt_lr:
                    logging.info(
                        f"Overriding resumed lr from {ckpt_lr:.6g} to {args.lr:.6g}"
                    )
                    for group in optimizer.param_groups:
                        group["lr"] = args.lr
                        if "initial_lr" in group:
                            group["initial_lr"] = args.lr
                    # Keep scheduler progress but update base lr references.
                    if hasattr(lr_schedule, "base_lrs"):
                        lr_schedule.base_lrs = [args.lr for _ in optimizer.param_groups]
                    if hasattr(lr_schedule, "_last_lr"):
                        lr_schedule._last_lr = [args.lr for _ in optimizer.param_groups]
                    if hasattr(lr_schedule, "schedulers"):
                        for sched in lr_schedule.schedulers:
                            if hasattr(sched, "base_lrs"):
                                sched.base_lrs = [args.lr for _ in optimizer.param_groups]
                            if hasattr(sched, "_last_lr"):
                                sched._last_lr = [args.lr for _ in optimizer.param_groups]
