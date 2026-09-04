"""Python bindings for 2D gaussian projection"""

from typing import Tuple

from jaxtyping import Float
from torch import Tensor
from torch.autograd import Function

import gsplat2d.cuda as _C

def project_gaussians(
    cov2d: Float[Tensor, "B N 3"],
    means2d: Float[Tensor, "B N 2"],
    img_height: int,
    img_width: int,
    block_width: int,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    assert block_width > 1 and block_width <= 16, "block_width must be between 2 and 16"

    B, N = cov2d.shape[0], cov2d.shape[1]

    xys, radii, conics, num_tiles_hit = _ProjectGaussians.apply(
        cov2d.contiguous(),
        means2d.contiguous(),
        img_height,
        img_width,
        block_width,
    )

    return (
        xys.view(B, N, 2),
        radii.view(B, N),
        conics.view(B, N, 3),
        num_tiles_hit.view(B, N),
    )


class _ProjectGaussians(Function):
    @staticmethod
    def forward(
        ctx,
        cov2d: Float[Tensor, "B N 3"],
        means2d: Float[Tensor, "B N 2"],
        img_height: int,
        img_width: int,
        block_width: int,
    ):
        B, N = cov2d.shape[:2]
        cov2d_flat = cov2d.view(B * N, 3)
        means2d_flat = means2d.view(B * N, 2)

        xys, radii, conics, num_tiles_hit = _C.project_gaussians_forward(
            B * N,
            cov2d_flat,
            means2d_flat,
            img_height,
            img_width,
            block_width,
        )

        ctx.B = B
        ctx.N = N
        ctx.save_for_backward(radii, conics)

        return (
            xys.view(B, N, 2),
            radii.view(B, N),
            conics.view(B, N, 3),
            num_tiles_hit.view(B, N),
        )

    @staticmethod
    def backward(ctx, v_xys, v_radii, v_conics, v_num_tiles_hit):
        radii, conics = ctx.saved_tensors
        B, N = ctx.B, ctx.N

        v_xys_flat = v_xys.contiguous().view(B * N, 2)
        v_conics_flat = v_conics.contiguous().view(B * N, 3)

        v_cov2d, v_mean2d = _C.project_gaussians_backward(
            B * N,
            radii.view(B * N),
            conics.view(B * N, 3),
            v_xys_flat,
            v_conics_flat,
        )

        return (
            v_cov2d.view(B, N, 3),
            v_mean2d.view(B, N, 2),
            None, None, None
        )
