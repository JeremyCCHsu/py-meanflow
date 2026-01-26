import datetime
import logging
import os
import sys
import time
from pathlib import Path
from functools import partial

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torchvision.datasets as datasets
from torchmetrics.aggregation import MeanMetric
from torch.utils.tensorboard import SummaryWriter

from models.realnvp import RealNVP
from train_arg_parser import get_args_parser
from training import distributed_mode
from training.data_transform import get_transform_cifar
from training.eval_loop import eval_model
from training.load_and_save import load_model, save_model
from models.ema import init_ema, update_ema_net
import models.rng as rng

torch.set_float32_matmul_precision("high")

logger = logging.getLogger(__name__)


def get_data_loader(args, is_for_fid: bool):
    if args.dataset != "cifar10":
        raise NotImplementedError("RealNVP training script currently supports only CIFAR10.")
    transforms = get_transform_cifar(is_for_fid)
    dataset = datasets.CIFAR10(
        root=args.data_path,
        train=True,
        download=True,
        transform=transforms,
    )
    logger.info(dataset)

    num_tasks = distributed_mode.get_world_size()
    global_rank = distributed_mode.get_rank()
    sampler = torch.utils.data.DistributedSampler(
        dataset, num_replicas=num_tasks, rank=global_rank, shuffle=True
    )
    data_loader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        worker_init_fn=partial(rng.worker_init_fn, rank=global_rank),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=not is_for_fid,
    )
    logger.info(str(sampler))
    return data_loader


def build_model(args):
    return RealNVP(
        in_channels=3,
        image_size=32,
        n_levels=args.n_levels,
        n_checkerboard=args.n_checkerboard,
        n_channel=args.n_channel,
        hidden_channels=args.hidden_channels,
        scale=args.scale,
        alpha=args.logit_alpha,
        s_clip=args.s_clip,
    )

def print_model(model: torch.nn.Module):
    logger.info("=" * 91)
    num_params = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            num_params += param.numel()
            logger.info(f"{name:48} | {str(list(param.shape)):24} | std: {param.std().item():.6f}")
    logger.info("=" * 91)
    logger.info(f"Total params: {num_params}")


def init_ema_nets(model_without_ddp: torch.nn.Module, args):
    # Track updates inside the checkpoint.
    if not hasattr(model_without_ddp, "num_updates"):
        model_without_ddp.register_buffer("num_updates", torch.tensor(0))

    net_ema = init_ema(model_without_ddp, build_model(args), args.ema_decay)
    model_without_ddp.add_module("net_ema", net_ema)

    ema_decays = list(args.ema_decays) if args.ema_decays is not None else []
    for i, ema_decay in enumerate(ema_decays):
        model_without_ddp.add_module(
            f"net_ema{i + 1}",
            init_ema(model_without_ddp, build_model(args), ema_decay),
        )
    model_without_ddp.ema_decays = ema_decays


def update_ema(model_without_ddp: torch.nn.Module):
    model_without_ddp.num_updates += 1
    num_updates = model_without_ddp.num_updates
    update_ema_net(model_without_ddp, model_without_ddp.net_ema, num_updates)
    for i in range(len(model_without_ddp.ema_decays)):
        update_ema_net(model_without_ddp, model_without_ddp._modules[f"net_ema{i + 1}"], num_updates)


def train_one_epoch(
    model: torch.nn.Module,
    model_without_ddp: torch.nn.Module,
    data_loader,
    optimizer: torch.optim.Optimizer,
    lr_schedule: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    epoch: int,
    log_writer: SummaryWriter | None,
    args,
    meters: dict[str, MeanMetric],
):
    model.train(True)

    nll_meter = meters["nll"]
    bpd_meter = meters["bpd"]
    batch_time = meters["batch_time"]

    tic = time.time()
    for data_iter_step, (samples, _) in enumerate(data_loader, 1):
        steps = data_iter_step + len(data_loader) * epoch

        optimizer.zero_grad()
        if data_iter_step > 0 and args.test_run:
            break

        samples = samples.to(device, non_blocking=True)
        nll, bpd = model(samples)
        nll.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model_without_ddp.parameters(), args.grad_clip)
        optimizer.step()
        update_ema(model_without_ddp)
        lr_schedule.step()

        nll_meter.update(float(nll.item()))
        bpd_meter.update(float(bpd.item()))

        toc = time.time()
        batch_time.update(toc - tic)
        tic = toc

        if steps % args.log_per_step == 0:
            nll_ave = nll_meter.compute().detach().cpu().numpy()
            bpd_ave = bpd_meter.compute().detach().cpu().numpy()
            sec_per_iter = batch_time.compute()
            nll_meter.reset()
            bpd_meter.reset()
            batch_time.reset()
            lr = optimizer.param_groups[0]["lr"]
            logger.info(
                f"Epoch {epoch} [{data_iter_step}/{len(data_loader)}]: nll = {nll_ave:.6f}, bpd = {bpd_ave:.6f}, lr = {lr:.6f}, steps = {steps}, sec_per_iter = {sec_per_iter:.4f}"
            )
            epoch_1000x = int(steps / len(data_loader) * 1000)
            if log_writer is not None:
                log_writer.add_scalar("ep_nll", nll_ave, epoch_1000x)
                log_writer.add_scalar("ep_bpd", bpd_ave, epoch_1000x)
                log_writer.add_scalar("ep_lr", lr, epoch_1000x)


def main(args):
    distributed_mode.init_distributed_mode(args)

    if distributed_mode.get_rank() == 0:
        logging.basicConfig(
            level=logging.INFO,
            stream=sys.stdout,
            format="%(asctime)s %(levelname)-8s %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    else:
        logger.addHandler(logging.NullHandler())

    logger.info("job dir: {}".format(os.path.dirname(os.path.realpath(__file__))))
    logger.info("{}".format(args).replace(", ", ",\n"))

    if distributed_mode.is_main_process():
        os.makedirs(args.output_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.output_dir)
        logger.info(f"Tensorboard writer created at {args.output_dir}")
    else:
        log_writer = None

    device = torch.device(args.device)

    seed = args.seed + distributed_mode.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    data_loader_train = get_data_loader(args, is_for_fid=False)
    data_loader_fid = get_data_loader(args, is_for_fid=True)

    model = build_model(args)
    model.to(device)
    model_without_ddp = model

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], broadcast_buffers=False
        )
        model_without_ddp = model.module

    init_ema_nets(model_without_ddp, args)
    model_without_ddp.net_ema.to(device)
    for i in range(len(model_without_ddp.ema_decays)):
        model_without_ddp._modules[f"net_ema{i + 1}"].to(device)
    print_model(model_without_ddp)

    optimizer = torch.optim.Adam(
        model_without_ddp.parameters(),
        lr=args.lr,
        betas=args.optimizer_betas,
        weight_decay=0.0,
        eps=1e-10,
    )

    warmup_iters = args.warmup_epochs * len(data_loader_train)
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1e-8 / args.lr, end_factor=1.0, total_iters=warmup_iters
    )
    main_scheduler = torch.optim.lr_scheduler.ConstantLR(
        optimizer, total_iters=args.epochs * len(data_loader_train), factor=1.0
    )
    lr_schedule = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[warmup_iters]
    )

    load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, lr_schedule=lr_schedule)

    meters = {
        "nll": MeanMetric().to(device, non_blocking=True),
        "bpd": MeanMetric().to(device, non_blocking=True),
        "batch_time": MeanMetric().to(device, non_blocking=True),
    }

    logger.info(f"Start from {args.start_epoch} to {args.epochs} epochs")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)

        if not args.eval_only:
            train_one_epoch(
                model=model,
                model_without_ddp=model_without_ddp,
                data_loader=data_loader_train,
                optimizer=optimizer,
                lr_schedule=lr_schedule,
                device=device,
                epoch=epoch,
                log_writer=log_writer,
                args=args,
                meters=meters,
            )

        if args.output_dir and (
            (args.eval_frequency > 0 and (epoch + 1) % args.eval_frequency == 0)
            or args.eval_only
            or args.test_run
        ):
            if not args.eval_only:
                save_model(
                    args=args,
                    model_without_ddp=model_without_ddp,
                    optimizer=optimizer,
                    lr_schedule=lr_schedule,
                    epoch=epoch,
                )
                logging.info(f"Saved checkpoint to {args.output_dir}")

            net_eval = model_without_ddp.net_ema
            ema_decay = net_eval.ema_decay
            eval_stats = eval_model(
                model=model,
                net_ema=net_eval,
                data_loader=data_loader_fid,
                device=device,
                epoch=epoch,
                args=args,
                suffix=f"_ema{ema_decay}",
            )
            if log_writer is not None and "fid" in eval_stats:
                logging.info(f"Eval {epoch + 1} epochs finished: FID_ema{ema_decay}: {eval_stats['fid']}")
                log_writer.add_scalar(f"FID_ema{ema_decay}", eval_stats["fid"], epoch + 1)

            for i in range(len(model_without_ddp.ema_decays)):
                net_eval = model_without_ddp._modules[f"net_ema{i + 1}"]
                ema_decay = net_eval.ema_decay
                eval_stats = eval_model(
                    model=model,
                    net_ema=net_eval,
                    data_loader=data_loader_fid,
                    device=device,
                    epoch=epoch,
                    args=args,
                    suffix=f"_ema{ema_decay}",
                )
                if log_writer is not None and "fid" in eval_stats:
                    logging.info(f"Eval {epoch + 1} epochs finished: FID_ema{ema_decay}: {eval_stats['fid']}")
                    log_writer.add_scalar(f"FID_ema{ema_decay}", eval_stats["fid"], epoch + 1)

            net_eval = model_without_ddp
            eval_stats = eval_model(
                model=model,
                net_ema=net_eval,
                data_loader=data_loader_fid,
                device=device,
                epoch=epoch,
                args=args,
                suffix="_noema",
            )
            if log_writer is not None and "fid" in eval_stats:
                logging.info(f"Eval {epoch + 1} epochs finished: FID w/o ema: {eval_stats['fid']}")
                log_writer.add_scalar("FID", eval_stats["fid"], epoch + 1)

        if args.test_run or args.eval_only:
            break

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    logger.info(f"Training time {total_time_str}")


if __name__ == "__main__":
    parser = get_args_parser()
    parser.add_argument("--n_levels", default=3, type=int, help="Number of multi-scale levels.")
    parser.add_argument("--n_checkerboard", default=4, type=int, help="Checkerboard coupling layers per level.")
    parser.add_argument("--n_channel", default=4, type=int, help="Channel-wise coupling layers per level.")
    parser.add_argument("--hidden_channels", default=64, type=int, help="Hidden channels in s/t nets.")
    parser.add_argument("--scale", default=2.0, type=float, help="Scale for tanh outputs in coupling layers.")
    parser.add_argument("--logit_alpha", default=1e-5, type=float, help="Alpha for logit transform.")
    parser.add_argument("--s_clip", default=5.0, type=float, help="Clamp on s outputs for stability.")
    parser.add_argument("--grad_clip", default=1.0, type=float, help="Global grad norm clip (0 to disable).")
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
