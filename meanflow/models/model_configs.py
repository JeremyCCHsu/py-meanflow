# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import torch.nn as nn
from models.meanflow import MeanFlow
from models.improved_meanflow import ImprovedMeanFlow


from models.unet import SongUNet
from models.dit_imf import DiT_iMF

MODEL_ARCHS = {
    "unet": SongUNet,
    "unet_10m": SongUNet,
    "dit_imf": DiT_iMF,
    "dit_imf_55m": DiT_iMF,
}

MODEL_CONFIGS = {
    "unet": {
        "img_resolution": 32,
        "in_channels": 3,
        "out_channels": 3,
        "channel_mult_noise": 2,
        "resample_filter": [1, 3, 3, 1],
        "channel_mult": [2, 2, 2],
        "encoder_type": "standard",
        "decoder_type": "standard",
    },
    "unet_10m": {
        "img_resolution": 32,
        "in_channels": 3,
        "out_channels": 3,
        "channel_mult_noise": 2,
        "resample_filter": [1, 3, 3, 1],
        "channel_mult": [1, 2, 2],
        "model_channels": 64,
        "num_blocks": 3,
        "attn_resolutions": [16],
        "encoder_type": "standard",
        "decoder_type": "standard",
    },
    "dit_imf": {
        "input_size": 32,
        "patch_size": 2,
        "in_channels": 3,
        "hidden_size": 384,
        "depth": 12,
        "num_heads": 6,
        "mlp_ratio": 4.0,
        "num_classes": 10,
    },
    # ~54M params (estimated) for CIFAR10-sized inputs.
    "dit_imf_55m": {
        "input_size": 32,
        "patch_size": 2,
        "in_channels": 3,
        "hidden_size": 416,
        "depth": 16,
        "num_heads": 8,
        "mlp_ratio": 4.0,
        "num_classes": 10,
    },
}
# iMF Configs for ImageNet 256x256 (Tab. 2 in iMF paper)
# iMF/MF
# config | depth    | width     | #params (M)
# B      |   12     |  768      |  89/131
# M      |   24/16  |  768/1024 | 174/308
# L      |   32/24  | 1024      | 409/459
# XL     |   48/28  | 1024/1152 | 610/676
# *number of params of MF are all larger.
# *their MF config for CIFAR10 seems to be different (~55M in App. A); width=128.

def instantiate_model(args) -> nn.Module:
    architechture = args.arch
    assert (
        architechture in MODEL_CONFIGS
    ), f"Model architecture {architechture} is missing its config."

    configs = MODEL_CONFIGS[architechture]
    configs['dropout'] = args.dropout
    arch = MODEL_ARCHS[architechture]
    if args.use_edm_aug:
        configs['augment_dim'] = 6
    
    if architechture in {"dit_imf", "dit_imf_55m"}:
        # Remove unet specific configs if present or ensure they are compatible
        # configs are strictly from MODEL_CONFIGS, so we are safe.
        # But instantiating DiT_iMF doesn't need augment_dim in this specific implementation 
        # unless we pass it to constructor. My DiT_iMF doesn't take augment_dim in __init__.
        # It handles aug_cond in forward.
        if 'augment_dim' in configs:
            del configs['augment_dim']
        if 'dropout' in configs:
            # DiT_iMF uses class_dropout_prob, not dropout
            configs['class_dropout_prob'] = configs.pop('dropout')
        model = ImprovedMeanFlow(arch=arch, net_configs=configs, args=args)
    else:
        model = MeanFlow(arch=arch, net_configs=configs, args=args)

    return model
