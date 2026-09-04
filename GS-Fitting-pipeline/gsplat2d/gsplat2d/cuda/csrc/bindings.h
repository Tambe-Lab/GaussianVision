#include "cuda_runtime.h"
#include "forward.cuh"
#include <cstdio>
#include <iostream>
#include <math.h>
#include <torch/extension.h>
#include <tuple>
#include <c10/cuda/CUDAGuard.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x)                                                    \
    TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x)                                                         \
    CHECK_CUDA(x);                                                             \
    CHECK_CONTIGUOUS(x)
#define DEVICE_GUARD(_ten) \
    const at::cuda::OptionalCUDAGuard device_guard(device_of(_ten));

std::tuple<
    torch::Tensor, // output conics
    torch::Tensor> // output radii
compute_cov2d_bounds_tensor(const int num_pts, torch::Tensor &A);

std::tuple<
    torch::Tensor,
    torch::Tensor,
    torch::Tensor,
    torch::Tensor>
project_gaussians_forward_tensor(
    const int num_points,
    torch::Tensor &cov2d,
    torch::Tensor &means2d,
    const unsigned img_height,
    const unsigned img_width,
    const unsigned block_width
);

std::tuple<
    torch::Tensor,
    torch::Tensor>
project_gaussians_backward_tensor(
    const int num_points,
    torch::Tensor &radii,
    torch::Tensor &conics,
    torch::Tensor &v_xy,
    torch::Tensor &v_conic
);


std::tuple<torch::Tensor, torch::Tensor> map_gaussian_to_intersects_tensor(
    const int num_points,
    const int num_intersects,
    const torch::Tensor &xys,
    const torch::Tensor &depths,
    const torch::Tensor &radii,
    const torch::Tensor &cum_tiles_hit,
    const std::tuple<int, int, int> tile_bounds,
    const unsigned block_width
);

std::tuple<torch::Tensor, torch::Tensor> map_gaussian_to_intersects_tensor_batched(
    const int B,
    const int N,
    const int total_points,
    const int total_intersects,
    const torch::Tensor &xys,            // [B, N, 2]
    const torch::Tensor &depths,         // [B, N]
    const torch::Tensor &radii,          // [B, N]
    const torch::Tensor &cum_tiles_hit,  // [B * N]
    const std::tuple<int, int, int> tile_bounds,
    const unsigned block_width
); 

torch::Tensor get_tile_bin_edges_tensor(
    int num_intersects,
    const torch::Tensor &isect_ids_sorted,
    const std::tuple<int, int, int> tile_bounds
);

torch::Tensor get_tile_bin_edges_tensor_batched(
    int num_intersects,
    const torch::Tensor &isect_ids_sorted, 
    const std::tuple<int, int, int> tile_bounds  // (tile_width, tile_height, B)
);



std::tuple<torch::Tensor, torch::Tensor>
rasterize_forward_tensor(
    const std::tuple<int, int, int>& tile_bounds,
    const std::tuple<int, int, int>& block,
    const std::tuple<int, int, int>& img_size,
    const torch::Tensor& gaussian_ids_sorted,  // (B, N)
    const torch::Tensor& tile_bins,            // (B, N, 2)
    const torch::Tensor& xys,                  // (B, N, 2)
    const torch::Tensor& conics,               // (B, N, 3)
    const torch::Tensor& colors                // (B, N, 3)
);

std::tuple<torch::Tensor, torch::Tensor>
rasterize_forward_tensor_batched(
    const std::tuple<int, int, int> tile_bounds,  // tiles_x, tiles_y, tiles_z (should be 1)
    const std::tuple<int, int, int> block,        // block_x, block_y, block_z (should be 1)
    const std::tuple<int, int, int> img_size,     // img_width, img_height, _ (z ignored)
    const torch::Tensor &gaussian_ids_sorted,     // [B, M]
    const torch::Tensor &tile_bins,               // [B, num_tiles] of int2
    const torch::Tensor &xys,                     // [B, N, 2]
    const torch::Tensor &conics,                  // [B, N, 3]
    const torch::Tensor &colors                   // [B, N, 3]
);




std::
    tuple<
        torch::Tensor, // dL_dxy
        torch::Tensor, // dL_dxy_abs
        torch::Tensor, // dL_dconic
        torch::Tensor // dL_dcolors
        >
    rasterize_backward_tensor(
        const unsigned img_height,
        const unsigned img_width,
        const unsigned block_width,
        const torch::Tensor &gaussians_ids_sorted,
        const torch::Tensor &tile_bins,
        const torch::Tensor &xys,
        const torch::Tensor &conics,
        const torch::Tensor &colors,
        const torch::Tensor &final_idx,
        const torch::Tensor &v_output
    );

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
rasterize_backward_tensor_batched(
    const unsigned img_height,
    const unsigned img_width,
    const unsigned block_width,
    const torch::Tensor &gaussian_ids_sorted,
    const torch::Tensor &tile_bins,
    const torch::Tensor &xys,
    const torch::Tensor &conics,
    const torch::Tensor &colors,
    const torch::Tensor &final_idx,
    const torch::Tensor &v_output);
