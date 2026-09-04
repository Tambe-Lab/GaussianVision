import torch
import numpy as np

def generate_grid_centers(h, w, num_cells_h, num_cells_w):
    y = np.linspace(0, h, num_cells_h + 1)[:-1] + h / (2 * num_cells_h)
    x = np.linspace(0, w, num_cells_w + 1)[:-1] + w / (2 * num_cells_w)
    xx, yy = np.meshgrid(x, y)
    centers = np.stack([xx.ravel(), yy.ravel()], axis=-1)  # [N, 2]
    return centers

def get_cholesky_diag(std):
    return np.array([std*std, 0.0, std*std])  # [3] #TODO updated


import torch.nn.functional as F

def extract_rgb_at_means(images, means):
    """
    Extract RGB at Gaussian means using bilinear sampling (no loops, low memory).
    
    Args:
        images: [B, C, H, W] (float, 0-1)
        means:  [B, N, 2] (in pixel coordinates: x, y)
    
    Returns:
        rgbs:   [B, N, 3] (sampled RGBs at Gaussian mean locations)
    """
    B, C, H, W = images.shape
    _, N, _ = means.shape

    # Convert pixel coords (x, y) → normalized coords [-1, 1]
    x = means[..., 0] / (W - 1) * 2 - 1
    y = means[..., 1] / (H - 1) * 2 - 1
    grid = torch.stack([x, y], dim=-1)  # [B, N, 2]

    # Reshape for grid_sample: [B, N, 2] → [B, 1, N, 2]
    grid = grid.unsqueeze(1)

    # grid_sample expects [B, C, H, W] and [B, 1, N, 2], returns [B, C, 1, N]
    sampled = F.grid_sample(images, grid, mode='bilinear', align_corners=True)  # [B, C, 1, N]
    rgbs = sampled.squeeze(2).permute(0, 2, 1)  # [B, N, C]

    return rgbs


def init_gaussians_from_batch(images: torch.Tensor, num_points: int, device: torch.device):
    """
    images: [B, C, H, W]
    returns: means [B, N, 2], cov2d [B, N, 3], rgbs [B, N, 3]
    """
    B, C, H, W = images.shape
    num_cells = int(num_points ** 0.5)
    patch_size = H // num_cells
    std = patch_size / 2

    # === Shared means and cov2d ===
    centers = generate_grid_centers(H, W, num_cells, num_cells)  # [N, 2]
    pos_norm = np.empty_like(centers)
    '''
    pos_norm[:, 0] = (centers[:, 0] / W) * 2 - 1
    pos_norm[:, 1] = (centers[:, 1] / H) * 2 - 1
    
    pos_norm[:, 0] = centers[:, 0] / W  # → x in [0, 1]
    pos_norm[:, 1] = centers[:, 1] / H  # → y in [0, 1]
    '''

    pos_norm[:, 0] = centers[:, 0]   
    pos_norm[:, 1] = centers[:, 1]   


    #means = torch.tensor(np.arctanh(pos_norm), dtype=torch.float32, device=device)  # [N, 2]
    means = torch.tensor(pos_norm, dtype=torch.float32, device=device)  # [N, 2]
    
    means = means.unsqueeze(0).expand(B, -1, -1).clone()  # [B, N, 2]

    cov = torch.tensor(get_cholesky_diag(std), dtype=torch.float32, device=device).unsqueeze(0).expand(num_points, -1)  # [N, 3]
    cov = cov.unsqueeze(0).expand(B, -1, -1).clone()  # [B, N, 3]

    # === Efficient color averaging using unfold ===
    # Convert [B, C, H, W] → [B, C, N] where N = num_points
    '''
    unfold = torch.nn.Unfold(kernel_size=patch_size, stride=patch_size)
    patches = unfold(images)  # [B, C * patch_size^2, N]
    patches = patches.view(B, C, patch_size * patch_size, -1)  # [B, C, P, N]
    rgbs = patches.mean(dim=2).permute(0, 2, 1)  # [B, N, C]

    rgbs = rgbs[:, :num_points, :] # for cases where img_size / patch size not an int
    '''
    rgbs = extract_rgb_at_means(images, means)

    return means, cov, rgbs

