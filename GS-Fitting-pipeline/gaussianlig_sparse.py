'''
batching support added

CUDA_VISIBLE_DEVICES=1 python3 train_parallel.py -d /data/multimodal/gaussian/dataset/kodak --data_name kodak --iterations 2000 --num_points 100 --save_imgs --batch_size 2 > test.txt 2>&1
'''
from gsplat2d.project_gaussians import project_gaussians
from gsplat2d.rasterize import rasterize_gaussians
from utils.utils import *
import torch
import torch.nn as nn
import math
from utils.optimizer import Adan



# Set reproducibility
# torch.manual_seed(42)
# torch.backends.cudnn.deterministic = True
# torch.backends.cudnn.benchmark = False


class LIG(nn.Module):
    def __init__(self, loss_type="L2", **kwargs):
        super().__init__()
        self.loss_type = loss_type
        self.init_num_points = kwargs["num_points"]
        self.H, self.W = kwargs["H"], kwargs["W"]
        self.n_scales = kwargs["n_scales"]
        self.allo_ratio = kwargs["allo_ratio"]
        self.level_models = []

        self.store_min = []
        self.store_max = []


        for s in range(self.n_scales):
            H = int(self.H * pow(2.0, -self.n_scales + s + 1))
            W = int(self.W * pow(2.0, -self.n_scales + s + 1))

            if s != self.n_scales - 1:
                num_points = int(kwargs["num_points"] * pow(2.0, (-self.n_scales + s + 1) * 2) * self.allo_ratio)
            else:
                num_points = kwargs["num_points"]
                for i in range(s):
                    num_points -= int(kwargs["num_points"] * pow(2.0, (-self.n_scales + i + 1) * 2) * self.allo_ratio)

            self.level_models.append(
                Gaussian2D(
                    loss_type="L2",
                    opt_type=kwargs['opt_type'],
                    num_points=num_points,
                    H=H,
                    W=W,
                    BLOCK_H=kwargs['BLOCK_H'],
                    BLOCK_W=kwargs['BLOCK_W'],
                    device=kwargs['device'],
                    lr=kwargs['lr'],
                    batch_size=kwargs['batch_size'],  # <<< ADD THIS
                    init_dict=kwargs['init_dict']
                )
            )

class Gaussian2D(nn.Module):
    def __init__(self, loss_type="L2", **kwargs):
        super().__init__()
        self.loss_type = loss_type
        self.init_num_points = kwargs["num_points"]
        self.H, self.W = kwargs["H"], kwargs["W"]
        self.device = kwargs["device"]
        self.B_SIZE = 16  # tile size, not batch size

        self.batch_size = kwargs["batch_size"]

        self.last_size = (self.H, self.W)

        # [B, N, 2]
        init_dict = kwargs["init_dict"]
        if init_dict is not None:
        #if False:
            #print("STRUCTURED INIT")
            self.means = nn.Parameter(init_dict["_xyz"])
            self.cov2d = nn.Parameter(init_dict["_cholesky"])
            self.rgbs = nn.Parameter(init_dict["_features_dc"])

        
            # print(self.means.shape)
            # print(self.cov2d.shape)
            # print(self.rgbs.shape)


        else: #original
            w_init = torch.rand(self.batch_size, self.init_num_points, 1, device=self.device) * self.W
            h_init = torch.rand(self.batch_size, self.init_num_points, 1, device=self.device) * self.H
            self.means = nn.Parameter(torch.cat((w_init, h_init), dim=2))  # [B, N, 2]

            self.cov2d = nn.Parameter(torch.rand(self.batch_size, self.init_num_points, 3, device=self.device))
            
            self.rgbs = nn.Parameter(torch.zeros(self.batch_size, self.init_num_points, 3, device=self.device))

            # print("typical values")
            # print(self.means)
            # print(self.cov2d)
            # print(self.rgbs)
            
        
        
        
        
        #self.rgbs = nn.Parameter(torch.rand(self.batch_size, self.init_num_points, 3, device=self.device))
        

        # for verif purposes:
        # Set reproducibility (can also go at top of file)
        '''
        SEED = 42
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


        # [N, 1] then broadcast to [B, N, 1]
        w_single = torch.rand(self.init_num_points, 1, device=self.device) * self.W
        h_single = torch.rand(self.init_num_points, 1, device=self.device) * self.H
        means_single = torch.cat((w_single, h_single), dim=1)  # [N, 2]
        self.means = nn.Parameter(means_single.unsqueeze(0).expand(self.batch_size, -1, -1).clone())

        # [N, 3] then broadcast
        cov2d_single = torch.rand(self.init_num_points, 3, device=self.device)
        self.cov2d = nn.Parameter(cov2d_single.unsqueeze(0).expand(self.batch_size, -1, -1).clone())

        # [N, 3] then broadcast
        rgbs_single = torch.rand(self.init_num_points, 3, device=self.device)
        self.rgbs = nn.Parameter(rgbs_single.unsqueeze(0).expand(self.batch_size, -1, -1).clone())
        '''


        #---remove for verif
        self.means.requires_grad = True
        self.cov2d.requires_grad = True
        self.rgbs.requires_grad = True

        if kwargs["opt_type"] == "adam":
            self.optimizer = torch.optim.Adam([self.rgbs, self.means, self.cov2d], lr=kwargs["lr"])
        else:
            #self.optimizer = Adan([self.rgbs, self.means, self.cov2d], lr=kwargs["lr"])


            #best
            # self.optimizer = torch.optim.Adam([
            #     {"params": self.rgbs, "lr": 0.018},      # e.g., 0.01
            #     {"params": self.means, "lr": 0.001},   # e.g., 0.001
            #     {"params": self.cov2d, "lr": 0.018},      # e.g., 0.005
            # ])
            
            
            self.optimizer = torch.optim.Adam([
                {"params": self.rgbs, "lr": 0.03},      # e.g., 0.01
                {"params": self.means, "lr": 0.001},   # e.g., 0.001
                {"params": self.cov2d, "lr": 0.02},      # e.g., 0.005
            ])
            

            # Full version with optional hyperparameters
            '''
            self.optimizer = torch.optim.RMSprop([
                {"params": self.rgbs, "lr": 0.03},
                {"params": self.means, "lr": 0.001},
                {"params": self.cov2d, "lr": 0.02},
            ], alpha=0.99, eps=1e-08, momentum=0.0, centered=False)
            
            self.optimizer = torch.optim.RMSprop([
                    {"params": self.rgbs, "lr": 0.01},     # reduce from 0.03 → 0.01
                    {"params": self.means, "lr": 0.0005},  # reduce from 0.001 → 0.0005
                    {"params": self.cov2d, "lr": 0.005},   # reduce from 0.02 → 0.005
            ], alpha=0.99, eps=1e-08, momentum=0.0, centered=False)
            '''

        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=5000, gamma=0.7) #step_size=70000, gamma=0.7
        #self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=30000)

    def forward(self, print_out=False):


        #print("pre project: cov2d, means, H, W, B_SIZE", self.cov2d.shape, self.means.shape, self.H, self.W, self.B_SIZE)
        (
            xys,
            radii,
            conics,
            num_tiles_hit,
        ) = project_gaussians(
            self.cov2d,     # [B, N, 3]
            self.means,     # [B, N, 2]
            self.H,
            self.W,
            self.B_SIZE,
        )

        # if print_out:
        #     print("after project: ")
        #     print("xys, ", xys.shape, xys)
        #     print("radii,", radii.shape, radii)
        #     print("conics", conics.shape, conics)
        #     print("num_tiles_hit", num_tiles_hit)
        #     print("min/max radii", radii.min(), radii.max())

        # print("shape of project xys, radii result", xys.shape, radii.shape)

        out_img = rasterize_gaussians(
            xys,
            radii,
            conics,
            num_tiles_hit,
            self.rgbs,      # [B, N, 3]
            self.H,
            self.W,
            self.B_SIZE,
        )[..., :3]  # [B, H, W, 3]

        # print("rgbs in forward:", self.rgbs.requires_grad, self.rgbs.is_leaf)
        #print("rgbs in forward", self.rgbs.shape, self.rgbs)
        
        # if print_out:
        #     print("forward pass done!")
        #     print("self.means before grad", self.means.shape, self.means)
        #     print("self.cov2d before grad", self.cov2d.shape, self.cov2d)
        #     print("self.rgbs before grad", self.rgbs.shape, self.rgbs)


        # print("shape of out_img ", out_img.shape, out_img)
        
        # if print_out:
        #     torch.set_printoptions(threshold=float('inf'))
        #     print("out_img", out_img)
        #     torch.set_printoptions(profile='default')

        out_img = torch.clamp(out_img, 0, 1)
        return {"render": out_img.permute(0, 3, 1, 2).contiguous()}  # [B, 3, H, W]


        #print("project outputs: ", xys.shape, radii.shape, conics.shape, num_tiles_hit.shape)

            # batch level
    def l1_color_regularization(self, scale=1e-5):
            # assume get_features: [B, ..., C]
            #feats = self.get_features

            feats = self.rgbs
            # sum over all but batch dimension
            #l1_per_sample = torch.sum(torch.abs(feats).view(feats.size(0), -1), dim=1)
            #l1_per_sample = feats.abs().view(feats.size(0), -1).sum(dim=1)  # [B]
            l1_per_sample = feats.abs().reshape(feats.size(0), -1).sum(dim=1)
            return scale * l1_per_sample   # shape [B]

    def train_iter(self, gt_image, print_out):# gt_image: [B, H, W, 3]
        # THIS FORWARD STEP HAS BEEN UPDATED TO SUPPORT BATCH PROCESSING!
        # All CUDA kernels + their CUDA bindings and Python wrappers can 
        # now take a batch of images and render them per the below and return a batch 
        # of images. This is done through the project and rasterize kernels which invoke 
        # other kernels
        # TLDR; forward takes a batch [B, H, W, 3] and returns [B, H, W, 3]
        render_pkg = self.forward(print_out)
        image = render_pkg["render"]  # [B, H, W, 3]

        # THIS BACKWARD STEP IS THE ISSUE.
        # ---the code below has not been updated for batch, this is the original code (just like single image case)
        # We want the losses, gradient computations, and gradient updates to remain separate per image
        # and also happen in parallel.
        # This seems tricky to do in Pytorch because ".backward()" in pytorch only takes a scalar loss.
        # But unlike other ML models where it makes sense to have one average loss per batch and then just update the weights
        # accodingly, here it wouldn't make sense because the gaussians are fully separate per image so the loss
        # of one image should not be affecting gaussians of other images.
        # --> We want a way of performing .backward() using a batch of losses.
        # --> How can we make this happen in Pytorch + CUDA side?

        # perform L2_batch loss
        #print("shape before loss: image, gt_image:", image.shape, gt_image.shape)

        loss = loss_fn(image, gt_image, "L2_batch", lambda_value=0.7) + self.l1_color_regularization()

        #print("loss: ", loss)
        #loss.backward()
        grads = torch.autograd.grad(
            outputs=loss,
            inputs=[self.means, self.cov2d, self.rgbs],
            grad_outputs=torch.ones_like(loss),
            retain_graph=True  # only if you'll call this again
        )

        #print("v_out_img", v_out_img)

        #print("rgbs after grad", self.rgbs.shape, self.rgbs)
        #print("rgbs grad:", self.rgbs.grad.norm(), self.rgbs.grad.abs().max())

        #print("rgbs grad:", self.rgbs.grad.norm(), self.rgbs.grad.abs().max())

        # B = 1  # batch size
        # N = 100  # num points per image

        # print("grad 0", grads[0].shape)
        # print("grad 1", grads[1].shape)
        # print("grad 2", grads[2].shape)
        
        self.means.grad = grads[0] #.view(B, N, -1).contiguous()
        self.cov2d.grad = grads[1] #.view(B, N, -1).contiguous()
        self.rgbs.grad = grads[2] #.view(B, N, -1).contiguous()
        
        # if print_out:
        # print("backward pass done!")
        # print("self.means after grad", self.means.shape, self.means)
        # print("self.cov2d after grad", self.cov2d.shape, self.cov2d)
        # print("self.rgbs after grad", self.rgbs.shape, self.rgbs)


        with torch.no_grad():
            # mse_loss = F.mse_loss(image, gt_image)
            # psnr = 10 * math.log10(1.0 / mse_loss.item())

            mse_loss = F.mse_loss(image, gt_image, reduction='none')  # [B, H, W, 3]
            mse_loss = mse_loss.mean(dim=(1, 2, 3))  # [B]

            #psnrs = 10 * math.log10(1.0 / loss)
            psnrs = 10 * torch.log10(1.0 / mse_loss)     # [B]
            # print("psnrs: ", psnrs)



        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none = True)

        self.scheduler.step()

        #print("loss, psnrs:", loss.item(), psnrs.item())
        #print("loss, psnrs:", loss.mean().item(), psnrs.mean().item())
        return loss, psnrs

