"""
logdir=
python meanflow/scripts/infer.py  \
   --output_dir $logdir
    --arch dit_imf   \
    --tr_sampler  v1 \
    --P_mean_t -0.6 \
    --P_std_t   1.6 \
    --P_mean_r -4.0 \
    --P_std_r 1.6 \
    --norm_p 0.75 \
    --ratio 0.75     
"""
import torch
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
from pathlib import Path

from train_arg_parser import get_args_parser
from models.model_configs import instantiate_model
from training.eval_loop import eval_model
from train import get_data_loader


args = get_args_parser().parse_args()
args.use_edm_aug = True
args.distributed = False
device = "cuda" if torch.cuda.is_available() else "cpu"


assert Path(args.resume).exists(), f"Model checkpoint must be specified using `--resume [fpath]"
checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)

model = instantiate_model(args)
model.load_state_dict(checkpoint["model"])
model.to(device)

nrow = 10
num_samples = nrow**2
torch.manual_seed(0)
with torch.no_grad():
    imgs = model.sample(
        samples_shape=(num_samples, 3, 32, 32), 
        net=model.net_ema, 
        device=device
    )

imgs = torch.clamp(imgs * 0.5 + 0.5, min=0.0, max=1.0)
imgs = torch.floor(imgs * 255)
imgs = imgs.to(torch.uint8)

grid = make_grid(imgs, nrow=nrow).permute(1, 2, 0).cpu().numpy()

epoch = checkpoint["epoch"] + 1
figname = f"test-ep{epoch}.png"
plt.figure(figsize=(nrow / 2, nrow / 2))
plt.imshow(grid, interpolation='none')
plt.axis('off')
plt.savefig(figname)
print(f"Saved sample images to {figname}")


# # ---- FID eval ----
# args.batch_size = 128
# args.compute_fid = True
# args.seed = 0

# data_loader_fid = get_data_loader(args, is_for_fid=True)
# net_eval = model.net_ema1
# eval_stats = eval_model(
#     model,
#     net_eval,
#     data_loader_fid,
#     device,
#     epoch=epoch,
#     args=args,
#     suffix=f'_ema{model.net_ema.ema_decay}',
# )
# print(f"FID_ema{net_eval.ema_decay}: {eval_stats['fid']}")
