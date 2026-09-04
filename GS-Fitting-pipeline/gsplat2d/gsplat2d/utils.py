"""Python bindings for binning and sorting gaussians"""

from typing import Tuple

import torch
from jaxtyping import Float, Int
from torch import Tensor

import gsplat2d.cuda as _C


def map_gaussian_to_intersects(
    num_points: int,
    num_intersects: int,
    xys: Float[Tensor, "batch 2"],
    depths: Float[Tensor, "batch 1"],
    radii: Float[Tensor, "batch 1"],
    cum_tiles_hit: Float[Tensor, "batch 1"],
    tile_bounds: Tuple[int, int, int],
    block_size: int,
) -> Tuple[Float[Tensor, "cum_tiles_hit 1"], Float[Tensor, "cum_tiles_hit 1"]]:
    
    isect_ids, gaussian_ids = _C.map_gaussian_to_intersects(
        num_points,
        num_intersects,
        xys.contiguous(),
        depths.contiguous(),
        radii.contiguous(),
        cum_tiles_hit.contiguous(),
        tile_bounds,
        block_size,
    )
    return (isect_ids, gaussian_ids)

def map_gaussian_to_intersects_batched(
    num_points: int,
    total_intersects: int,
    xys: Float[Tensor, "batch num_points 2"],
    depths: Float[Tensor, "batch num_points"],
    radii: Float[Tensor, "batch num_points"],
    cum_tiles_hit: Float[Tensor, "batch * num_points"],
    tile_bounds: Tuple[int, int, int],
    block_size: int,
) -> Tuple[Float[Tensor, "total_intersects 1"], Float[Tensor, "total_intersects 1"]]:

    B, N = xys.shape[:2]
    total_points = B * N


    #total_intersects = cum_tiles_hit[-1].item()  # from last cumulative hit
    # Each batch element has its own num_intersects, so we sum to get the total
    #total_intersects = num_intersects.sum().item()

    isect_ids, gaussian_ids = _C.map_gaussian_to_intersects_batched(
        B,
        N,
        total_points,
        total_intersects,
        xys.contiguous().view(-1, 2),
        depths.contiguous().view(-1),
        radii.contiguous().view(-1),
        cum_tiles_hit.reshape(-1).contiguous(),
        tile_bounds,
        block_size,
    )
    return isect_ids, gaussian_ids


def get_tile_bin_edges(
    num_intersects: int,
    isect_ids_sorted: Int[Tensor, "num_intersects 1"],
    tile_bounds: Tuple[int, int, int],
) -> Int[Tensor, "num_intersects 2"]:

    return _C.get_tile_bin_edges(
        num_intersects, isect_ids_sorted.contiguous(), tile_bounds
    )

def get_tile_bin_edges_batched(
    num_intersects: int,
    isect_ids_sorted: Int[Tensor, "num_intersects 1"],
    tile_bounds: Tuple[int, int, int],
) -> Int[Tensor, "num_intersects 2"]:

    return _C.get_tile_bin_edges_batched(
        num_intersects, isect_ids_sorted.contiguous(), tile_bounds
    )


def compute_cov2d_bounds(
    cov2d: Float[Tensor, "batch 3"]
) -> Tuple[Float[Tensor, "batch_conics 3"], Float[Tensor, "batch_radii 1"]]:

    assert (
        cov2d.shape[-1] == 3
    ), f"Expected input cov2d to be of shape (*batch, 3) (upper triangular values), but got {tuple(cov2d.shape)}"
    num_pts = cov2d.shape[0]
    assert num_pts > 0
    return _C.compute_cov2d_bounds(num_pts, cov2d.contiguous())


def compute_cumulative_intersects(
    num_tiles_hit: Float[Tensor, "batch 1"]
) -> Tuple[int, Float[Tensor, "batch 1"]]:

    cum_tiles_hit = torch.cumsum(num_tiles_hit, dim=0, dtype=torch.int32)
    num_intersects = cum_tiles_hit[-1].item()
    return num_intersects, cum_tiles_hit


def compute_cumulative_intersects_batched(
    num_tiles_hit: Tensor,  # shape: [B, N]
)  -> Tuple[int, Float[Tensor, "batch 1"]]: #-> Tuple[Tensor, Tensor]:
    """
    Compute cumulative tile hits and total number of intersects per image in batch.
    
    Args:
        num_tiles_hit: Tensor of shape [B, N]
    
    Returns:
        num_intersects: Tensor of shape [B], total per-image intersects
        cum_tiles_hit: Tensor of shape [B, N], cumulative tile hits per image
    """
    cum_tiles_hit = torch.cumsum(num_tiles_hit, dim=1, dtype=torch.int32)  # [B, N]
    num_intersects = cum_tiles_hit[:, -1]  # last element per batch
    total_intersects = num_intersects.sum().item()

    B, N = num_tiles_hit.shape
    assert total_intersects == cum_tiles_hit.view(B, N)[:, -1].sum().item()
    
    return total_intersects, cum_tiles_hit



def bin_and_sort_gaussians(
    num_points: int,
    num_intersects: int,
    xys: Float[Tensor, "batch 2"],
    depths: Float[Tensor, "batch 1"],
    radii: Float[Tensor, "batch 1"],
    cum_tiles_hit: Float[Tensor, "batch 1"],
    tile_bounds: Tuple[int, int, int],
    block_size: int,
) -> Tuple[
    Float[Tensor, "num_intersects 1"],
    Float[Tensor, "num_intersects 1"],
    Float[Tensor, "num_intersects 1"],
    Float[Tensor, "num_intersects 1"],
    Float[Tensor, "num_intersects 2"],
]:

    isect_ids, gaussian_ids = map_gaussian_to_intersects(
        num_points,
        num_intersects,
        xys,
        depths,
        radii,
        cum_tiles_hit,
        tile_bounds,
        block_size,
    )
    isect_ids_sorted, sorted_indices = torch.sort(isect_ids)
    gaussian_ids_sorted = torch.gather(gaussian_ids, 0, sorted_indices)
    tile_bins = get_tile_bin_edges(num_intersects, isect_ids_sorted, tile_bounds)
    return isect_ids, gaussian_ids, isect_ids_sorted, gaussian_ids_sorted, tile_bins


def bin_and_sort_gaussians_batched(
    num_points: int,
    total_intersects: int,
    xys: Float[Tensor, "batch 2"],
    depths: Float[Tensor, "batch 1"],
    radii: Float[Tensor, "batch 1"],
    cum_tiles_hit: Float[Tensor, "batch 1"],
    tile_bounds: Tuple[int, int, int],  # (tile_width, tile_height, B)
    block_size: int,
) -> Tuple[
    Int[Tensor, "num_intersects 1"],
    Int[Tensor, "num_intersects 1"],
    Int[Tensor, "num_intersects 1"],
    Int[Tensor, "num_intersects 1"],
    Int[Tensor, "B*T 2"],  # tile_bins: (tiles_per_image * batch, 2)
]:



    isect_ids, gaussian_ids = map_gaussian_to_intersects_batched(
        num_points,
        total_intersects,
        xys,
        depths,
        radii,
        cum_tiles_hit,
        tile_bounds,
        block_size,
    )

    


    # 2. Sort intersections by tile ID
    isect_ids_sorted, sorted_indices = torch.sort(isect_ids)


    # 3. Reorder gaussian_ids to match sorted intersections
    gaussian_ids_sorted = torch.gather(gaussian_ids, 0, sorted_indices)

    # 4. Build tile_bins (start and end indices into the sorted list)
    #total_intersects = num_intersects.sum().item()

    tile_bins = get_tile_bin_edges_batched (total_intersects, isect_ids_sorted, tile_bounds)

    return isect_ids, gaussian_ids, isect_ids_sorted, gaussian_ids_sorted, tile_bins
