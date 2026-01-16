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
    "dit_imf": DiT_iMF,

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

}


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
    
    if architechture == "dit_imf":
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
