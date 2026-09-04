''' USAGE

python3 train_parallel_image.py -d data/imagenet-mini-samples --num_points 1600 --iterations 2000 --save_imgs --batch_size 5
'''

import argparse
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
from PIL import Image
from pytorch_msssim import ms_ssim
from tqdm import tqdm
from init_utils import *
from utils.utils import *




class ImageDataset(Dataset):
    def __init__(self, image_paths):
        self.image_paths = image_paths
        self.transform = transforms.Compose([
            transforms.Resize(224, interpolation=InterpolationMode.BICUBIC, antialias=True),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img)



def image_path_to_tensor(image_path):
    """Loads an image and converts it to a normalized PyTorch tensor [3, H, W]."""
    image = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.ToTensor(),  # Converts to [0, 1] and [C, H, W]
    ])
    return transform(image).unsqueeze(0)  # Add batch dim for later cat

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

class GaussianImageDataset(Dataset):
    def __init__(self, image_paths):
        self.image_paths = image_paths
        self.transform = transforms.Compose([
            transforms.ToTensor(),  # converts HWC PIL image in [0,255] to CHW float [0,1]
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        img = Image.open(path).convert("RGB")  # force 3 channels
        return self.transform(img)


class SimpleTrainer2d:
    """Trains random 2d gaussians to fit a batch of images."""
    def __init__(
        self,
        images: torch.Tensor,  #image_paths
        log_path: str,
        num_points: int = 2000,
        model_name:str = "LIG",
        iterations:int = 30000,
        model_path = None,
        args = None,
    ):
        # print("trainer init!")
        self.device = torch.device("cuda:0")

        # Load batch of images as tensor: [B, C, H, W]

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
            #from parallel_GS.gaussianlig_old import LIG
            from gaussianlig import LIG
            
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

    def train(self):

        psnr_list, iter_list = [], []

        if not hasattr(self.gaussian_model, 'n_scales'):

            progress_bar = tqdm(range(1, self.iterations+1), desc="Training progress")

            self.gaussian_model.train()
            start_time = time.time()
            for iter in range(1, self.iterations+1):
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

                    torch.cuda.empty_cache() 

                    loss, psnr_batch = self.gaussian_model.level_models[scale_idx].train_iter(img_target, print_out)
                    psnr = psnr_batch.mean().item() if torch.is_tensor(psnr_batch) else psnr_batch
                    psnr_list.append(psnr)
                    iter_list.append(iter)
                    with torch.no_grad():
                        if iter % 10 == 0:
                            
                            progress_bar.set_postfix({
                                "Batch Mean Loss": f"{loss.mean().item():.7f}",
                                "Batch Mean PSNR": f"{psnr_batch.mean().item():.4f}"
                            })
                            progress_bar.update(10)

                with torch.no_grad():
                    if scale_idx == 0:
                        im_estim = self.gaussian_model.level_models[scale_idx]()["render"].float()
                    else:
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
        if not hasattr(self.gaussian_model, 'n_scales'):
            torch.save(self.gaussian_model.state_dict(), self.log_dir / "gaussian_model.pth.tar")
        else:
            # print("saves here") #true
            torch.save(
                {
                    'state_dict': [self.gaussian_model.level_models[scale_idx].state_dict() for scale_idx in range(self.gaussian_model.n_scales)],
                    'store_max': self.gaussian_model.store_max,
                    'store_min': self.gaussian_model.store_min
                },
                self.log_dir / "gaussian_model.pth.tar"
            )

        np.save(self.log_dir / "training.npy", {
            "iterations": iter_list,
            "training_psnr": psnr_list,
            "training_time": end_time,
            "psnr": psnr_value,
            "ms-ssim": ms_ssim_value,
            "rendering_time": test_end_time,
            "rendering_fps": 1 / test_end_time
        })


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
        psnr = psnr_per_image.mean().item()

        # Compute MS-SSIM per image and mean
        ms_ssim_values = []

        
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
    parser.add_argument("-d", "--dataset", type=str, required=True)
    parser.add_argument("--data_name", type=str, required=False)
    parser.add_argument("--log_path", type=str, default="logs")
    parser.add_argument("--num_points", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--save_imgs", action="store_true")
    parser.add_argument("--lr", type=float, default=0.018) # ORIG: 0.018, instead of 0.01
    parser.add_argument("--n_scales", type=int, default=1)
    parser.add_argument("--allo_ratio", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--ycrcb", type=bool, default=False) # if True then use YCrCb color space for fitting. If False, then stick to RGB
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path {dataset_path} not found!")

    # looks at all subdirectories
    image_paths = sorted(
        list(dataset_path.rglob("*.png"))
        + list(dataset_path.rglob("*.jpg"))
        + list(dataset_path.rglob("*.jpeg"))
        + list(dataset_path.rglob("*.JPEG"))
    )

    if len(image_paths) == 0:
        raise ValueError(f"No image files found in {dataset_path}.")

    print(f"Found {len(image_paths)} image(s).")

    # Instead of DataLoader, select a batch of image paths to pass
    batch_size = args.batch_size
    if batch_size > len(image_paths):
        batch_size = len(image_paths)
        print(f"Warning: batch size reduced to {batch_size} due to fewer images.")

    # to use DataLoader
    # Step 1: Create dataset and dataloader
    dataset = ImageDataset(image_paths)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=4, shuffle=False)

    # Step 2: Load one batch
    images = next(iter(loader))  # images: [B, 3, 224, 224]

    # Step 3: Pass batch to trainer
    trainer = SimpleTrainer2d(
        images=images,  # pass actual image tensors
        log_path=args.log_path,
        num_points=args.num_points,
        model_name="LIG",
        iterations=args.iterations,
        model_path=None,
        args=args,
    )
    trainer.train()

