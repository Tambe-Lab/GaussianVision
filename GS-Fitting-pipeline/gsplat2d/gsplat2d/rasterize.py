"""Python bindings for custom Cuda functions"""

import torch
from jaxtyping import Float, Int
from torch import Tensor
from torch.autograd import Function

import gsplat2d.cuda as _C

from .utils import bin_and_sort_gaussians_batched, compute_cumulative_intersects_batched

def rasterize_gaussians(
    xys: Float[Tensor, "B N 2"],
    radii: Float[Tensor, "B N 1"],
    conics: Float[Tensor, "B N 3"],
    num_tiles_hit: Int[Tensor, "B N 1"],
    colors: Float[Tensor, "B N C"],
    img_height: int,
    img_width: int,
    block_width: int,
) -> Tensor:

    assert block_width > 1 and block_width <= 16, "block_width must be between 2 and 16"
    if colors.dtype == torch.uint8:
        colors = colors.float() / 255

    if xys.ndimension() != 3 or xys.size(-1) != 2:
        raise ValueError("xys must have dimensions (B, N, 2)")

    if colors.ndimension() != 3:
        raise ValueError("colors must have dimensions (B, N, C)")

    return _RasterizeGaussians.apply(
        xys.contiguous(),
        radii.contiguous(),
        conics.contiguous(),
        num_tiles_hit.contiguous(),
        colors.contiguous(),
        img_height,
        img_width,
        block_width,
    )


class _RasterizeGaussians(Function):
    """Rasterizes 2D gaussians with batch support"""

    @staticmethod
    def forward(
        ctx,
        xys: Float[Tensor, "B N 2"],
        radii: Float[Tensor, "B N 1"],
        conics: Float[Tensor, "B N 3"],
        num_tiles_hit: Int[Tensor, "B N 1"],
        colors: Float[Tensor, "B N C"],
        img_height: int,
        img_width: int,
        block_width: int,
    ) -> Tensor:
        B, N, _ = xys.shape
        C = colors.shape[-1]

        tile_bounds = (
            (img_width + block_width - 1) // block_width,
            (img_height + block_width - 1) // block_width,
            B,
        )
        block = (block_width, block_width, 1)
        img_size = (img_width, img_height, 1)

        depths = torch.zeros_like(xys[..., 0], device=xys.device)

        num_intersects, cum_tiles_hit = compute_cumulative_intersects_batched(num_tiles_hit)

        if (3 == 5): # TODO num_intersects < 1:
            out_img = torch.ones(B, img_height, img_width, C, device=xys.device)
            gaussian_ids_sorted = torch.zeros(0, 1, device=xys.device)
            tile_bins = torch.zeros(0, 2, device=xys.device)
            final_idx = torch.zeros(B, img_height, img_width, device=xys.device)
        else:
            (
                isect_ids_unsorted,
                gaussian_ids_unsorted,
                isect_ids_sorted,
                gaussian_ids_sorted,
                tile_bins,
            ) = bin_and_sort_gaussians_batched(
                N,
                num_intersects,
                xys,
                depths,
                radii,
                cum_tiles_hit,
                tile_bounds,
                block_width,
            )

            rasterize_fn = _C.rasterize_forward_batched
            
            out_img, final_idx = rasterize_fn(
                tile_bounds,
                block,
                img_size,
                gaussian_ids_sorted,
                tile_bins,
                xys,
                conics,
                colors,
            )


        ctx.img_width = img_width
        ctx.img_height = img_height
        ctx.num_intersects = num_intersects
        ctx.block_width = block_width
        ctx.save_for_backward(
            gaussian_ids_sorted,
            tile_bins,
            xys,
            conics,
            colors,
            final_idx,
        )

        return out_img

    
    @staticmethod #TODO add the num_intersects stuff + 
    def backward(ctx, v_out_img):
        img_height = ctx.img_height
        img_width = ctx.img_width

        (
            gaussian_ids_sorted,
            tile_bins,
            xys,
            conics,
            colors,
            final_idx,
        ) = ctx.saved_tensors

        # Batch-aware rasterize backward
        rasterize_fn = _C.rasterize_backward_batched

        v_xy, v_xy_abs, v_conic, v_colors = rasterize_fn(
            img_height,
            img_width,
            ctx.block_width,
            gaussian_ids_sorted,  # [B * T * G]
            tile_bins,            # [B * T]
            xys,                  # [B, N, 2]
            conics,               # [B, N, 3]
            colors,               # [B, N, 3]
            final_idx,            # [B, H, W]
            v_out_img             # [B, H, W, 3]
        )


        # Save absolute gradient for inspection if needed
        xys.absgrad = v_xy_abs

        return (
            v_xy,      # ∂L/∂xy
            None,      # radii (unused)
            v_conic,   # ∂L/∂conic
            None,      # num_tiles_hit
            v_colors,  # ∂L/∂colors
            None,      # img_height
            None,      # img_width
            None,      # block_width
        )

