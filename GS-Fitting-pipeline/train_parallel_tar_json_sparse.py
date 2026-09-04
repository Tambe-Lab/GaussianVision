"""Fit a WebDataset .tar shard of images into 2D Gaussian splats.

Streams each shard with webdataset, fits a batch of images at a time, and writes
one output .tar per input shard containing:
  * batch_XXXXX.pth   -- splat tensor for the batch, float16
  * batch_XXXXX.json  -- the batch's captions, JSON list (order matches the splats)

Usage:
    python3 train_parallel_tar_json_sparse.py \
        --tars example_tar/00000000.tar \
        --output_dir fitted/ \
        --num_points 1600 \
        --iterations 1000 \
        --batch_size 2048

Brace expansion is supported for multiple shards:
    python3 train_parallel_tar_json_sparse.py --tars "shards/{00000000..00000008}.tar" --output_dir fitted/
"""

import argparse
import io
import json
import tarfile
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
from pytorch_msssim import ms_ssim
from tqdm import tqdm
import braceexpand
import webdataset as wds
from init_utils import *
from utils.utils import *






def rgb_to_ycbcr_batch(batch_rgb):
    """
    Convert RGB images to YCbCr.
    Args:
        batch_rgb: Tensor of shape [B, 3, H, W], values in [0, 1]
    Returns:
        Tensor of shape [B, 3, H, W] in YCbCr color space
    """
    # Define conversion matrix [3, 3]
    print("input image before conversion: ", batch_rgb.shape)
    matrix = torch.tensor([
        [ 0.299,  0.587,  0.114],   # Y
        [-0.169, -0.331,  0.500],   # Cb
        [ 0.500, -0.419, -0.081],   # Cr
    ], dtype=batch_rgb.dtype, device=batch_rgb.device)

    bias = torch.tensor([0.0, 0.5, 0.5], dtype=batch_rgb.dtype, device=batch_rgb.device).view(1, 3, 1, 1)

    # [B, 3, H, W] → [B, H, W, 3]
    batch_rgb = batch_rgb.permute(0, 2, 3, 1)  # [B, H, W, 3]
    
    # Apply linear transformation: (B * H * W, 3) @ (3, 3)^T
    B, H, W, _ = batch_rgb.shape
    # rgb_flat = batch_rgb.view(-1, 3)
    rgb_flat = batch_rgb.reshape(-1, 3)  # <- FIXED: reshape not view

    ycbcr_flat = rgb_flat @ matrix.T + bias.view(3)  # [B*H*W, 3]
    batch_ycbcr = ycbcr_flat.view(B, H, W, 3).permute(0, 3, 1, 2)  # back to [B, 3, H, W]

    return batch_ycbcr

def ycbcr_to_rgb_batch(batch_ycbcr):
    """
    Convert YCbCr images back to RGB.
    
    Args:
        batch_ycbcr: Tensor of shape [B, 3, H, W], values in [0, 1]
    Returns:
        Tensor of shape [B, 3, H, W] in RGB color space
    """
    # Define inverse conversion matrix [3, 3]
    # Inverse of:
    # Y  = 0.299 R + 0.587 G + 0.114 B
    # Cb = -0.169 R - 0.331 G + 0.500 B + 0.5
    # Cr =  0.500 R - 0.419 G - 0.081 B + 0.5
    matrix = torch.tensor([
        [1.0,       0.0,       1.402],     # R
        [1.0, -0.344136, -0.714136],       # G
        [1.0,   1.772,       0.0],         # B
    ], dtype=batch_ycbcr.dtype, device=batch_ycbcr.device)

    bias = torch.tensor([0.0, 0.5, 0.5], dtype=batch_ycbcr.dtype, device=batch_ycbcr.device).view(1, 3, 1, 1)

    # Subtract bias
    batch_ycbcr = batch_ycbcr - bias

    # [B, 3, H, W] → [B, H, W, 3]
    batch_ycbcr = batch_ycbcr.permute(0, 2, 3, 1)
    B, H, W, _ = batch_ycbcr.shape
    ycbcr_flat = batch_ycbcr.reshape(-1, 3)

    # Apply inverse transformation
    rgb_flat = ycbcr_flat @ matrix.T
    batch_rgb = rgb_flat.view(B, H, W, 3).permute(0, 3, 1, 2)

    # Clamp to [0, 1]
    return batch_rgb.clamp(0.0, 1.0).contiguous()


class SimpleTrainer2d:
    """Trains random 2d gaussians to fit a batch of images."""
    def __init__(
        self,
        images: torch.Tensor,  #image_paths: list[Path],  # now a list of image paths for batch loading
        log_path: str,
        num_points: int = 2000,
        model_name:str = "LIG",
        iterations:int = 30000,
        model_path = None,
        args = None,
    ):
        # print("trainer init!")
        #self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.device = torch.device("cuda:0")

        # Load batch of images as tensor: [B, C, H, W]

        
        #images = [image_path_to_tensor(p) for p in image_paths] TODO check why that extra dim?
        self.gt_image = images.to(self.device)
        self.gt_image_rgb = self.gt_image 
        # Convert img to YCbCr if flag is on
        if args.ycrcb:
            # from skimage import color
            self.gt_image = rgb_to_ycbcr_batch(self.gt_image)
            print("converted to ycbcr, shape: ", self.gt_image.shape)


        self.batch_size = self.gt_image.shape[0]
        self.image_names = [f"img_{i}" for i in range(self.batch_size)]
        self.num_points = num_points


        BLOCK_H, BLOCK_W = 16, 16
        self.H, self.W = self.gt_image.shape[2], self.gt_image.shape[3]
        self.iterations = iterations
        self.save_imgs = args.save_imgs
        self.log_dir = Path(log_path)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        if model_name == "LIG":
            from gaussianlig_sparse import LIG
            
            # structured initialization
            means, cov2d, rgbs = init_gaussians_from_batch(
                images=self.gt_image,
                num_points=self.num_points,
                device=self.device,
            )

            init_dict = {
                "_xyz": means,
                "_cholesky": cov2d,
                "_features_dc": rgbs,
            }

            #print("init dict", init_dict)
            
            self.gaussian_model = LIG(
                loss_type="L2",
                opt_type="adam",
                num_points=self.num_points,
                n_scales=args.n_scales,
                allo_ratio=args.allo_ratio,
                H=self.H,
                W=self.W,
                BLOCK_H=BLOCK_H,
                BLOCK_W=BLOCK_W,
                device=self.device,
                lr=args.lr,
                batch_size=self.batch_size,  # pass batch size if model supports it
                init_dict = init_dict
            ).to(self.device)
            
            #try cuda compile
            #self.gaussian_model = torch.compile(self.gaussian_model, mode="max-autotune", fullgraph=True)


        self.logwriter = LogWriter(self.log_dir)

        if model_path is not None:
            print(f"loading model path:{model_path}")
            if not hasattr(self.gaussian_model, 'n_scales'):
                checkpoint = torch.load(model_path, map_location=self.device)
                model_dict = self.gaussian_model.state_dict()
                pretrained_dict = {k: v for k, v in checkpoint.items() if k in model_dict}
                model_dict.update(pretrained_dict)
                self.gaussian_model.load_state_dict(model_dict)
            else:
                checkpoint = torch.load(model_path, map_location=self.device)
                for level in range(self.gaussian_model.n_scales):
                    model_dict = self.gaussian_model.level_models[level].state_dict()
                    pretrained_dict = {k: v for k, v in checkpoint['state_dict'][level].items() if k in model_dict}
                    model_dict.update(pretrained_dict)
                    self.gaussian_model.level_models[level].load_state_dict(model_dict)
                self.gaussian_model.store_max = checkpoint['store_max']
                self.gaussian_model.store_min = checkpoint['store_min']

    def train(self, args):

        psnr_list, iter_list = [], []

        if not hasattr(self.gaussian_model, 'n_scales'):
            print("WAIT THIS RUNS ??!")
            progress_bar = tqdm(range(1, self.iterations+1), desc="Training progress")
            # print("gets to here")
            self.gaussian_model.train()
            start_time = time.time()
            for iter in range(1, self.iterations+1):
                # print("iter", iter, flush=True)
                # print("gt_image", gt_image.shape, flush=True)
                loss, psnr_batch = self.gaussian_model.train_iter(self.gt_image)  # assume returns per-batch PSNR list
                
                
                # Aggregate PSNR across batch (mean)
                psnr = psnr_batch.mean().item() if torch.is_tensor(psnr_batch) else psnr_batch
                psnr_list.append(psnr)
                iter_list.append(iter)
                with torch.no_grad():
                    if iter % 10 == 0:
                        progress_bar.set_postfix({
                            "Loss": f"{loss:.7f}", #.item()
                            "PSNR": f"{psnr:.4f}"
                        })
                        progress_bar.update(10)
            end_time = time.time() - start_time
            progress_bar.close()

            psnr_value, ms_ssim_value = self.test(args)

            with torch.no_grad():
                self.gaussian_model.eval()
                test_start_time = time.time()
                for _ in range(100):
                    _ = self.gaussian_model()
                test_end_time = (time.time() - test_start_time) / 100

        else:
            start_time = time.time()
            for scale_idx in range(self.gaussian_model.n_scales):
                if scale_idx != self.gaussian_model.n_scales - 1 and self.gaussian_model.n_scales > 1:
                    img_target = torch.nn.functional.interpolate(
                        self.gt_image,
                        scale_factor=pow(2.0, -self.gaussian_model.n_scales+scale_idx+1),
                        mode='area'
                    )
                else:
                    img_target = self.gt_image
                
                if scale_idx != 0:
                    im_estim_prev = torch.nn.functional.interpolate(
                        im_estim,
                        size=(img_target.shape[2], img_target.shape[3]),
                        mode='bilinear'
                    )
                    del im_estim
                    if self.save_imgs:
                        transform = transforms.ToPILImage()
                        for b in range(self.batch_size):
                            im_img = transform(torch.clamp(im_estim_prev[b], 0, 1))
                            name = self.image_names[b] + f"_fitting_{scale_idx-1}.png"
                            im_img.save(str(self.log_dir / name))

                    img_target = img_target - im_estim_prev
                    im_estim_prev_cpu = im_estim_prev.cpu()
                    img_target += 0.5

                    if self.save_imgs:
                        transform = transforms.ToPILImage()
                        for b in range(self.batch_size):
                            img_img = transform(torch.clamp(img_target[b], 0, 1))
                            name = self.image_names[b] + f"_residual_{scale_idx-1}.png"
                            img_img.save(str(self.log_dir / name))

                    # store_min = torch.min(img_target.view(self.batch_size, -1), dim=1, keepdim=True)[0].view(self.batch_size,1,1,1)
                    # store_max = torch.max(img_target.view(self.batch_size, -1), dim=1, keepdim=True)[0].view(self.batch_size,1,1,1)
                    # img_target = (img_target - store_min) / (store_max - store_min + 1e-8)

                    store_min = torch.amin(img_target, dim=(2, 3))  # shape: [B, 1, 1]
                    store_max = torch.amax(img_target, dim=(2, 3))  # shape: [B, 1, 1]
                    img_target = (img_target - store_min) / (store_max - store_min + 1e-8)  # shape: [B, C, H, W]

                    if self.save_imgs:
                        transform = transforms.ToPILImage()
                        for b in range(self.batch_size):
                            img_img = transform(torch.clamp(img_target[b], 0, 1))
                            name = self.image_names[b] + f"_residual_scale_{scale_idx-1}.png"
                            img_img.save(str(self.log_dir / name))

                    self.gaussian_model.store_min.append(store_min)
                    self.gaussian_model.store_max.append(store_max)

                progress_bar = tqdm(range(1, self.iterations+1), desc=f"Training progress scale {scale_idx}")
                self.gaussian_model.level_models[scale_idx].train()
                for iter in range(1, self.iterations+1):
                    # for print
                    print_out = False
                    if (iter == self.iterations):
                        print_out = True

                    torch.cuda.empty_cache() #why??
                    # print("gaussian model") #THIS RUNS
                    # print("img target", img_target.shape)
                    loss, psnr_batch = self.gaussian_model.level_models[scale_idx].train_iter(img_target, print_out)
                    psnr = psnr_batch.mean().item() if torch.is_tensor(psnr_batch) else psnr_batch
                    psnr_list.append(psnr)
                    iter_list.append(iter)
                    with torch.no_grad():
                        if iter % 10 == 0:
                            # print("iter %10") #TODO fix
                            # progress_bar.set_postfix({
                            #     "Loss": f"{loss:.7f}", #.item()
                            #     "PSNR": f"{psnr:.4f}"
                            # })
                            
                            progress_bar.set_postfix({
                                "Batch Mean Loss": f"{loss.mean().item():.7f}",
                                "Batch Mean PSNR": f"{psnr_batch.mean().item():.4f}"
                            })
                            progress_bar.update(10)

                with torch.no_grad():
                    if scale_idx == 0:
                        im_estim = self.gaussian_model.level_models[scale_idx]()["render"].float()
                    else:
                        # scale and add residual, per batch
                        # store_min_b = self.gaussian_model.store_min[scale_idx-1].to(self.device)
                        # store_max_b = self.gaussian_model.store_max[scale_idx-1].to(self.device)
                        # next_render = self.gaussian_model.level_models[scale_idx]()["render"].float()
                        # im_estim = next_render * (store_max_b - store_min_b) + \
                        #            torch.nn.functional.interpolate(im_estim_prev_cpu.to(self.device),
                        #                                            size=(next_render.shape[2], next_render.shape[3]),
                        #                                            mode='bilinear') - 0.5 + store_min_b
                        store_min = self.gaussian_model.store_min[scale_idx-1]  # shape: [B, 1, 1]
                        store_max = self.gaussian_model.store_max[scale_idx-1]  # shape: [B, 1, 1]
                        range_ = store_max - store_min + 1e-8  # shape: [B, 1, 1]

                        im_estim = self.gaussian_model.level_models[scale_idx]()["render"].float()  # shape: [B, C, H, W]
                        im_estim = im_estim * range_ + im_estim_prev.to(self.device) - 0.5 + store_min  # broadcast-safe


                    im_estim = im_estim.detach()
                    self.gaussian_model.level_models[scale_idx] = self.gaussian_model.level_models[scale_idx].to("cpu")

            end_time = time.time() - start_time
            progress_bar.close()

            psnr_value, ms_ssim_value = self.test(args)

            with torch.no_grad():
                self.gaussian_model.eval()
                test_start_time = time.time()
                for _ in range(100):
                    for scale_idx in range(self.gaussian_model.n_scales):
                        _ = self.gaussian_model.level_models[scale_idx]()
                test_end_time = (time.time() - test_start_time) / 100

        self.logwriter.write(
            "Training Complete in {:.4f}s, Eval time:{:.8f}s, FPS:{:.4f}".format(
                end_time, test_end_time, 1 / test_end_time
            )
        )


        return psnr_value, ms_ssim_value, end_time, test_end_time, 1 / test_end_time

    def test(self, args):
        if not hasattr(self.gaussian_model, 'n_scales'):
            self.gaussian_model.eval()
            with torch.no_grad():
                out = self.gaussian_model()["render"].float()  # Expect batch B,C,H,W
        else:
            for scale_idx in range(self.gaussian_model.n_scales):
                self.gaussian_model.level_models[scale_idx].to(self.device)
                self.gaussian_model.level_models[scale_idx].eval()
                with torch.no_grad():
                    if scale_idx == 0:
                        out = self.gaussian_model.level_models[scale_idx]()["render"].float()
                        print("scale idx 0 runs")
                    else:
                        # next_estim = self.gaussian_model.level_models[scale_idx]()["render"].float() * \
                        #     (self.gaussian_model.store_max[scale_idx-1] - self.gaussian_model.store_min[scale_idx-1]) - 0.5 + \
                        #     self.gaussian_model.store_min[scale_idx-1]

                        # out = torch.nn.functional.interpolate(
                        #     out,
                        #     size=(next_estim.shape[2], next_estim.shape[3]),
                        #     mode='bilinear'
                        # )
                        # out = out + next_estim

                        print("this runs")
                        
                        next_estim = self.gaussian_model.level_models[scale_idx]()["render"].float()
                        store_min = self.gaussian_model.store_min[scale_idx - 1].to(self.device)  # [B, 1, 1]
                        store_max = self.gaussian_model.store_max[scale_idx - 1].to(self.device)  # [B, 1, 1]
                        range_ = store_max - store_min + 1e-8

                        next_estim = next_estim * range_ + out - 0.5 + store_min
                        out = F.interpolate(out, size=next_estim.shape[-2:], mode='bilinear') + next_estim


        if args.ycrcb: # then convert back to rgb
            print("before rgb", out.shape)
            out = ycbcr_to_rgb_batch(out)
            print("after rgb", out.shape)
            
        out = torch.clamp(out, 0, 1)

        # Compute batch MSE and PSNR (mean across batch)
        mse_loss = F.mse_loss(out, self.gt_image_rgb.float(), reduction='none') #replace by rgb so it's compatible for both rgb and ycrcb
        mse_per_image = mse_loss.view(self.batch_size, -1).mean(dim=1)
        psnr_per_image = 10 * torch.log10(1.0 / mse_per_image)

        #TODO remove
        # Clamp tiny MSE to avoid inf PSNR
        #---

        psnr = psnr_per_image.mean().item()

        # Compute MS-SSIM per image and mean
        ms_ssim_values = []

        # print("shape of ycrcb input: ", self.gt_image.shape)
        # print("shape of ycrcb output: ", out.shape)
        # print("values of ycrcb output: ", out)
        
        for b in range(self.batch_size):
            ms_ssim_val = ms_ssim(out[b:b+1], self.gt_image_rgb[b:b+1].float(), data_range=1, size_average=True).item()
            ms_ssim_values.append(ms_ssim_val)
        ms_ssim_value = np.mean(ms_ssim_values)

        self.logwriter.write(f"Test PSNR:{psnr:.4f}, MS_SSIM:{ms_ssim_value:.6f}")
        
        if self.save_imgs:
            transform = transforms.ToPILImage()
            for b in range(self.batch_size):
                img = transform(out[b].cpu())
                name = self.image_names[b] + "_fitting.png"
                img.save(str(self.log_dir / name))
        
        


        return psnr, ms_ssim_value

def parse_args():
    parser = argparse.ArgumentParser(description="Train 2D Gaussian splats on image batches.")
    
    parser.add_argument("--tars", type=str, default="")
    parser.add_argument("--log_path", type=str, default="logs")
    parser.add_argument("--num_points", type=int, default=196)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--save_imgs", action="store_true")
    parser.add_argument("--lr", type=float, default=0.018) # ORIG: 0.018, instead of 0.01
    parser.add_argument("--n_scales", type=int, default=1)
    parser.add_argument("--allo_ratio", type=float, default=0.5)

    parser.add_argument('--batch_size', type=int, default=4096, help='Batch size for DataLoader')
    parser.add_argument('--output_dir', type=str, required=True, help='Directory to save output tar files')
    parser.add_argument("--ycrcb", type=bool, default=False) # if True then use YCrCb color space for fitting. If False, then stick to RGB

    return parser.parse_args()


#from your_module import SimpleTrainer2d, parse_args  # replace with actual module

# RESIZE = transforms.Compose([
#     transforms.Resize((224, 224)),
#     transforms.ToTensor(),
# ])

#UPDATE
RESIZE = transforms.Compose([
    transforms.Resize(224, interpolation=InterpolationMode.BICUBIC, antialias=True),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])


#--sparsity

def sparsify_splats(state, threshold=1e-3, use_luminance=False, min_keep_ratio=0.05):
    """
    Args:
        state: dict with
            - 'means': [B, N, 2]
            - 'cov2d': [B, N, 3]
            - 'rgbs': [B, N, 3]
        threshold: float, cutoff for pruning
        use_luminance: if True, prune by luminance instead of L1 rgb
        min_keep_ratio: float, fraction of splats to keep at minimum (e.g. 0.05 = 5%)

    Returns:
        out: [B, N+1, 8]
            - out[:,0,0] = number of valid splats for that sample
            - out[:,1:n_valid+1] = valid splats (contiguous)
            - out[:,n_valid+1:] = 0
    """
    B, N, _ = state['means'].shape
    splats = torch.cat([state['means'], state['cov2d'], state['rgbs']], dim=-1)  # [B, N, 8]

    # --- pruning criterion ---
    if use_luminance:
        weights = torch.tensor([0.2126, 0.7152, 0.0722],
                               device=state['rgbs'].device, dtype=state['rgbs'].dtype)
        score = (state['rgbs'].abs() * weights).sum(dim=-1)  # [B, N]
    else:
        score = state['rgbs'].abs().sum(dim=-1)  # [B, N] (L1 norm of RGB)

    mask = (score >= threshold).float()  # [B, N], 1=keep, 0=prune

    # --- sort so valids come first ---
    sort_idx = torch.argsort(mask, dim=1, descending=True)         # [B, N]
    sorted_splats = torch.gather(splats, 1,
                                 sort_idx.unsqueeze(-1).expand(-1, -1, splats.size(-1)))
    sorted_mask = torch.gather(mask, 1, sort_idx)                  # [B, N]

    # --- count valids ---
    counts = sorted_mask.sum(dim=1).long()  # [B]

    # --- enforce min_keep ---
    min_keep = int(N * min_keep_ratio)
    counts = torch.clamp(counts, min=min_keep)  # ensure at least min_keep survive

    # --- allocate output [B, N+1, 8] ---
    out = torch.zeros((B, N+1, 8), dtype=splats.dtype, device=splats.device)

    # Write counts in slot [0,0]
    out[:, 0, 0] = counts

    # Copy valid splats into slots [1 : n_valid+1]
    # Always copy at least min_keep splats
    for b in range(B):
        k = counts[b].item()
        out[b, 1:k+1, :] = sorted_splats[b, :k, :]

    return out


def compute_pruned_stats(sparse_splats, N):
    # sparse_splats: [B, N+1, 8]
    counts = sparse_splats[:, 0, 0]  # [B], number of valid splats
    percents = (N - counts) / N * 100.0

    avg = percents.mean().item()
    mn = percents.min().item()
    md = percents.median().item()
    mx = percents.max().item()

    print(f"Pruned % (batch of {len(counts)}): "
          f"avg={avg:.2f}, min={mn:.2f}, median={md:.2f}, max={mx:.2f}")
    return avg, mn, md, mx


#--
def main():
    args = parse_args()
    tar_paths = list(braceexpand.braceexpand(args.tars))

    batch_size = args.batch_size
    num_points = args.num_points
    iterations = args.iterations

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("output dir: ", output_dir)
    for tar_path_str in tar_paths:
        tar_path = Path(tar_path_str)
        print(f"Processing tar: {tar_path.name}")
        output_tar_path = output_dir / tar_path.name
        if output_tar_path.exists():
            print(f"Skipping existing: {output_tar_path}")
            continue

        dataset = (wds.WebDataset(str(tar_path))
                   .decode("pil")
                   .to_tuple("jpg", "txt")
                   .map_tuple(RESIZE, lambda x: x))

        loader = DataLoader(dataset, batch_size=batch_size, num_workers=4)

        with tarfile.open(output_tar_path, 'w') as tar_out:
            idx = 0
            for images, texts in tqdm(loader):

                
                trainer = SimpleTrainer2d(
                    images=images,
                    log_path=args.log_path,
                    num_points=num_points,
                    model_name="LIG",
                    iterations=iterations,
                    model_path=None,
                    args=args,
                )
                trainer.train(args)

                state = trainer.gaussian_model.level_models[-1].state_dict()
                

                sparse_splats = sparsify_splats(state, threshold=0.05, use_luminance=True)
                compute_pruned_stats(sparse_splats, state['rgbs'].shape[1])  # pass N = num_points
                splats = sparse_splats

                # Bulk save for each batch
                batch_key = f"batch_{idx:05d}"

                # Save the batch as one .pth: [B, N, 8] = means(2) + cov2d(3) + rgbs(3)
                splat_bytes = io.BytesIO()
                torch.save(splats.half(), splat_bytes)  # saves in float16
                info = tarfile.TarInfo(name=f"{batch_key}.pth")
                info.size = splat_bytes.getbuffer().nbytes
                splat_bytes.seek(0)
                tar_out.addfile(info, splat_bytes)

                # Captions as JSON, not .txt: a caption containing a newline would
                # otherwise split into two entries and desync from the splats.
                caption_bytes = json.dumps(texts, ensure_ascii=False).encode("utf-8")
                caption_buf = io.BytesIO(caption_bytes)
                info = tarfile.TarInfo(name=f"{batch_key}.json")
                info.size = len(caption_bytes)
                tar_out.addfile(info, caption_buf)

                idx += 1

        print(f"Saved: {output_tar_path}")
    print("Finished all ", args.tars)

if __name__ == "__main__":
    main()
