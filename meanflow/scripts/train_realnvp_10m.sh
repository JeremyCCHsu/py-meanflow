#!/usr/bin/env bash
set -euo pipefail

source .venv/bin/activate
# export CUDA_VISIBLE_DEVICES=0

ckpt_dir=ckpts
bz=128
warmup=200

# ~10.02M params: n_levels=4, n_checkerboard=4, n_channel=4, hidden_channels=296
logdir=$ckpt_dir/realnvp_10m-bz$bz-wu$warmup

mkdir -p $logdir
idx=0
log=$logdir/$idx.log
while [ -e "$log" ]; do
    idx=$((idx + 1))
    log=$logdir/$idx.log
done

# python \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
torchrun  \
  --standalone \
  --nproc_per_node=8  \
  --master_port=12545 \
meanflow/train_realnvp.py \
  --output_dir "$logdir" \
  --dataset cifar10 \
  --batch_size "$bz" \
  --epochs 16000 \
  --warmup_epochs "$warmup" \
  --compute_fid \
  --eval_frequency 50 \
  --log_per_step 100 \
  --n_levels 4 \
  --n_checkerboard 4 \
  --n_channel 4 \
  --hidden_channels 296 \
  --scale 2.0 \
  --logit_alpha 1e-5 \
  > $log 2>&1
