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

from train_arg_parser import get_args_parser
from models.model_configs import instantiate_model

args = get_args_parser().parse_args()
args.use_edm_aug = True
args.distributed = False

checkpoint = torch.load(args.output_dir, map_location="cpu", weights_only=False)

model = instantiate_model(args)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

model.load_state_dict(checkpoint["model"])
epoch = checkpoint["epoch"] + 1

nrow = 5
num_samples = nrow**2
torch.manual_seed(0)
with torch.no_grad():
    imgs = model.sample(samples_shape=(num_samples, 3, 32, 32), net=model.net_ema1, device=device)

imgs = torch.clamp(imgs * 0.5 + 0.5, min=0.0, max=1.0)
imgs = torch.floor(imgs * 255)
imgs = imgs.to(torch.uint8)

grid = make_grid(imgs, nrow=nrow).permute(1, 2, 0).cpu().numpy()

plt.figure(figsize=(nrow / 2, nrow / 2))
plt.imshow(grid, interpolation='none')
plt.axis('off')
plt.savefig(f"test-ep{epoch // 1000}k.png")
