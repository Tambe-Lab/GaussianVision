#include "backward.cuh"
#include "bindings.h"
#include "forward.cuh"
#include "helpers.cuh"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cstdio>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <iostream>
#include <math.h>
#include <torch/extension.h>
#include <tuple>

namespace cg = cooperative_groups;

__global__ void compute_cov2d_bounds_kernel(
    const unsigned num_pts, const float* __restrict__ covs2d, float* __restrict__ conics, float* __restrict__ radii
) {
    unsigned row = cg::this_grid().thread_rank();
    if (row >= num_pts) {
        return;
    }
    int index = row * 3;
    float3 conic;
    float radius;
    float3 cov2d{
        (float)covs2d[index], (float)covs2d[index + 1], (float)covs2d[index + 2]
    };
    compute_cov2d_bounds(cov2d, conic, radius);
    conics[index] = conic.x;
    conics[index + 1] = conic.y;
    conics[index + 2] = conic.z;
    radii[row] = radius;
}

std::tuple<
    torch::Tensor, // output conics
    torch::Tensor> // output radii
compute_cov2d_bounds_tensor(const int num_pts, torch::Tensor &covs2d) {
    DEVICE_GUARD(covs2d);
    CHECK_INPUT(covs2d);
    torch::Tensor conics = torch::zeros(
        {num_pts, covs2d.size(1)}, covs2d.options().dtype(torch::kFloat32)
    );
    torch::Tensor radii =
        torch::zeros({num_pts, 1}, covs2d.options().dtype(torch::kFloat32));

    int blocks = (num_pts + N_THREADS - 1) / N_THREADS;

    compute_cov2d_bounds_kernel<<<blocks, N_THREADS>>>(
        num_pts,
        covs2d.contiguous().data_ptr<float>(),
        conics.contiguous().data_ptr<float>(),
        radii.contiguous().data_ptr<float>()
    );
    return std::make_tuple(conics, radii);
}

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
) {
    DEVICE_GUARD(cov2d);

    dim3 tile_bounds_dim3;
    tile_bounds_dim3.x = int((img_width + block_width - 1) / block_width);
    tile_bounds_dim3.y = int((img_height + block_width - 1) / block_width);
    tile_bounds_dim3.z = 1;

    torch::Tensor xys_d =
        torch::zeros({num_points, 2}, cov2d.options().dtype(torch::kFloat32));

    torch::Tensor radii_d =
        torch::zeros({num_points}, cov2d.options().dtype(torch::kInt32));
    torch::Tensor conics_d =
        torch::zeros({num_points, 3}, cov2d.options().dtype(torch::kFloat32));
    torch::Tensor num_tiles_hit_d =
        torch::zeros({num_points}, cov2d.options().dtype(torch::kInt32));

    project_gaussians_forward_kernel<<<
        (num_points + N_THREADS - 1) / N_THREADS,
        N_THREADS>>>(
        num_points,
        (float3 *)cov2d.contiguous().data_ptr<float>(),
        (float2 *)means2d.contiguous().data_ptr<float>(),
        tile_bounds_dim3,
        block_width,
        (float2 *)xys_d.contiguous().data_ptr<float>(),
        radii_d.contiguous().data_ptr<int>(),
        (float3 *)conics_d.contiguous().data_ptr<float>(),
        num_tiles_hit_d.contiguous().data_ptr<int32_t>()
    );

    return std::make_tuple(
        xys_d, radii_d, conics_d, num_tiles_hit_d
    );
}

std::tuple<
    torch::Tensor,
    torch::Tensor>
project_gaussians_backward_tensor(
    const int num_points,
    torch::Tensor &radii,
    torch::Tensor &conics,
    torch::Tensor &v_xy,
    torch::Tensor &v_conic
){
    DEVICE_GUARD(conics);
    // Triangular covariance.
    torch::Tensor v_cov2d =
        torch::zeros({num_points, 3}, conics.options().dtype(torch::kFloat32));

    torch::Tensor v_mean2d =
        torch::zeros({num_points, 2}, conics.options().dtype(torch::kFloat32));

    project_gaussians_backward_kernel<<<
        (num_points + N_THREADS - 1) / N_THREADS,
        N_THREADS>>>(
        num_points,
        radii.contiguous().data_ptr<int32_t>(),
        (float3 *)conics.contiguous().data_ptr<float>(),
        (float2 *)v_xy.contiguous().data_ptr<float>(),
        (float3 *)v_conic.contiguous().data_ptr<float>(),
        // Outputs.
        (float3 *)v_cov2d.contiguous().data_ptr<float>(),
        (float2 *)v_mean2d.contiguous().data_ptr<float>()
    );

    return std::make_tuple(v_cov2d, v_mean2d);
}

std::tuple<torch::Tensor, torch::Tensor> map_gaussian_to_intersects_tensor(
    const int num_points,
    const int num_intersects,
    const torch::Tensor &xys,
    const torch::Tensor &depths,
    const torch::Tensor &radii,
    const torch::Tensor &cum_tiles_hit,
    const std::tuple<int, int, int> tile_bounds,
    const unsigned block_width
) {
    DEVICE_GUARD(xys);
    CHECK_INPUT(xys);
    CHECK_INPUT(depths);
    CHECK_INPUT(radii);
    CHECK_INPUT(cum_tiles_hit);

    dim3 tile_bounds_dim3;
    tile_bounds_dim3.x = std::get<0>(tile_bounds);
    tile_bounds_dim3.y = std::get<1>(tile_bounds);
    tile_bounds_dim3.z = std::get<2>(tile_bounds);

    torch::Tensor gaussian_ids_unsorted =
        torch::zeros({num_intersects}, xys.options().dtype(torch::kInt32));
    torch::Tensor isect_ids_unsorted =
        torch::zeros({num_intersects}, xys.options().dtype(torch::kInt64));

    map_gaussian_to_intersects<<<
        (num_points + N_THREADS - 1) / N_THREADS,
        N_THREADS>>>(
        num_points, // B * N
        (float2 *)xys.contiguous().data_ptr<float>(),
        depths.contiguous().data_ptr<float>(),
        radii.contiguous().data_ptr<int32_t>(),
        cum_tiles_hit.contiguous().data_ptr<int32_t>(),
        tile_bounds_dim3,
        block_width,
        isect_ids_unsorted.contiguous().data_ptr<int64_t>(),
        gaussian_ids_unsorted.contiguous().data_ptr<int32_t>()
    );

    return std::make_tuple(isect_ids_unsorted, gaussian_ids_unsorted);
}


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
) {
    DEVICE_GUARD(xys);
    CHECK_INPUT(xys);
    CHECK_INPUT(depths);
    CHECK_INPUT(radii);
    CHECK_INPUT(cum_tiles_hit);

    // Convert tile_bounds to dim3 type
    dim3 tile_bounds_dim3(std::get<0>(tile_bounds), std::get<1>(tile_bounds), std::get<2>(tile_bounds));

    auto options_int = xys.options().dtype(torch::kInt32);
    auto options_long = xys.options().dtype(torch::kInt64);

    // Create tensors to store results
    auto gaussian_ids = torch::zeros({total_intersects}, options_int).contiguous();
    auto isect_ids = torch::zeros({total_intersects}, options_long).contiguous();

    //batch > 2
    auto cum_tiles_hit_cpu = cum_tiles_hit.cpu();  // [B * N] on CPU
    auto cum_tiles_hit_ptr = cum_tiles_hit_cpu.data_ptr<int32_t>();
    auto batch_offsets_cpu = torch::empty({B}, options_int.device(torch::kCPU));
    auto batch_offsets_ptr = batch_offsets_cpu.data_ptr<int32_t>();

    batch_offsets_ptr[0] = 0;
    for (int i = 1; i < B; ++i) {
        batch_offsets_ptr[i] = batch_offsets_ptr[i - 1] + cum_tiles_hit_ptr[i * N - 1];
    }

    // Now move to GPU
    auto batch_offsets = batch_offsets_cpu.to(xys.device(), /*non_blocking=*/true);

    // Reinterpret data pointers and cast types where necessary
    map_gaussian_to_intersects_batched<<<(total_points + N_THREADS - 1) / N_THREADS, N_THREADS>>>(
        total_points,
        //B,
        //N,
        reinterpret_cast<float2*>(xys.contiguous().data_ptr<float>()),  // Reinterpret as float2*
        depths.contiguous().data_ptr<float>(),                          // Should be fine as float*
        radii.contiguous().data_ptr<int32_t>(),                         // Should be fine as int32_t*
        cum_tiles_hit.contiguous().data_ptr<int32_t>(),                 // Should be fine as int32_t*
        tile_bounds_dim3,                                               // Use dim3
        static_cast<unsigned int>(block_width),                         // Cast block_width to unsigned int
        isect_ids.contiguous().data_ptr<int64_t>(),                                   // Should be fine as int64_t*
        gaussian_ids.contiguous().data_ptr<int32_t>(),
        batch_offsets.contiguous().data_ptr<int32_t>()                                 // Should be fine as int32_t*
    );

    return {isect_ids, gaussian_ids};
}



torch::Tensor get_tile_bin_edges_tensor(
    int num_intersects, const torch::Tensor &isect_ids_sorted, 
    const std::tuple<int, int, int> tile_bounds
) {
    DEVICE_GUARD(isect_ids_sorted);
    CHECK_INPUT(isect_ids_sorted);
    int num_tiles = std::get<0>(tile_bounds) * std::get<1>(tile_bounds);
    torch::Tensor tile_bins = torch::zeros(
        {num_tiles, 2}, isect_ids_sorted.options().dtype(torch::kInt32)
    );
    get_tile_bin_edges<<<
        (num_intersects + N_THREADS - 1) / N_THREADS,
        N_THREADS>>>(
        num_intersects,
        isect_ids_sorted.contiguous().data_ptr<int64_t>(),
        (int2 *)tile_bins.contiguous().data_ptr<int>()
    );
    return tile_bins;
}

torch::Tensor get_tile_bin_edges_tensor_batched(
    int num_intersects,
    const torch::Tensor &isect_ids_sorted, 
    const std::tuple<int, int, int> tile_bounds  // (tile_width, tile_height, B)
) {
    DEVICE_GUARD(isect_ids_sorted);
    CHECK_INPUT(isect_ids_sorted);

    const int B = std::get<2>(tile_bounds);
    const int tiles_per_image = std::get<0>(tile_bounds) * std::get<1>(tile_bounds);
    const int total_tiles = B * tiles_per_image;

    torch::Tensor tile_bins = torch::zeros(
        {total_tiles, 2}, isect_ids_sorted.options().dtype(torch::kInt32)
    );

    get_tile_bin_edges_batched<<<
        (num_intersects + N_THREADS - 1) / N_THREADS,
        N_THREADS>>>(
        num_intersects,
        isect_ids_sorted.contiguous().data_ptr<int64_t>(),
        reinterpret_cast<int2 *>(tile_bins.contiguous().data_ptr<int>())
    );

    return tile_bins;
}


//TODO below is batched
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
) {
    DEVICE_GUARD(xys);
    const int B = xys.size(0);  // Batch size
    const int N = xys.size(1);  // Number of Gaussians per image
    const int channels = colors.size(-1);
    const int H = std::get<1>(img_size);
    const int W = std::get<0>(img_size);

    CHECK_INPUT(gaussian_ids_sorted);
    CHECK_INPUT(tile_bins);
    CHECK_INPUT(xys);
    CHECK_INPUT(conics);
    CHECK_INPUT(colors);

    // Output tensors
    auto options_f32 = xys.options().dtype(torch::kFloat32);
    auto options_i32 = xys.options().dtype(torch::kInt32);
    torch::Tensor out_imgs = torch::zeros({B, H, W, channels}, options_f32);
    torch::Tensor final_idxs = torch::zeros({B, H, W}, options_i32);

    const dim3 grid(std::get<0>(tile_bounds), std::get<1>(tile_bounds), B);
    const dim3 block_dim(std::get<0>(block), std::get<1>(block), std::get<2>(block));
    const dim3 image_dim(W, H, channels);

    rasterize_forward<<<grid, block_dim>>>(
        grid,
        image_dim,
        B,
        N,
        gaussian_ids_sorted.contiguous().data_ptr<int32_t>(),
        (int2 *)tile_bins.contiguous().data_ptr<int>(),
        (float2 *)xys.contiguous().data_ptr<float>(),
        (float3 *)conics.contiguous().data_ptr<float>(),
        (float3 *)colors.contiguous().data_ptr<float>(),
        final_idxs.contiguous().data_ptr<int>(),
        (float3 *)out_imgs.contiguous().data_ptr<float>()
    );

    return std::make_tuple(out_imgs, final_idxs);
}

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
) {
    DEVICE_GUARD(xys);
    CHECK_INPUT(gaussian_ids_sorted);
    CHECK_INPUT(tile_bins);
    CHECK_INPUT(xys);
    CHECK_INPUT(conics);
    CHECK_INPUT(colors);

    // Extract dimensions
    const int B = xys.size(0);
    const int N = xys.size(1);  // gaussians_per_image
    const int img_width  = std::get<0>(img_size);
    const int img_height = std::get<1>(img_size);
    const int channels   = colors.size(2);  // should be 3

    // Flatten inputs as required by CUDA kernel (1D pointers)
    auto xys_flat = xys.contiguous().view({B * N, 2});
    auto conics_flat = conics.contiguous().view({B * N, 3});
    auto colors_flat = colors.contiguous().view({B * N, 3});
    auto gaussian_ids_sorted_flat = gaussian_ids_sorted.contiguous().view({-1});
    auto tile_bins_flat = tile_bins.contiguous().view({-1, 2});  // int2 layout

    // Output tensors: [B, H, W, 3] and [B, H, W]
    torch::Tensor out_img = torch::zeros({B, img_height, img_width, channels}, xys.options().dtype(torch::kFloat32));
    torch::Tensor final_idx = torch::zeros({B, img_height, img_width}, xys.options().dtype(torch::kInt32));

    // Prepare launch configuration
    dim3 tile_bounds_dim3;
    tile_bounds_dim3.x = std::get<0>(tile_bounds);
    tile_bounds_dim3.y = std::get<1>(tile_bounds);
    tile_bounds_dim3.z = B;  // third dimension = batch

    dim3 block_dim3;
    block_dim3.x = std::get<0>(block);
    block_dim3.y = std::get<1>(block);
    block_dim3.z = 1;

    dim3 img_size_dim3;
    img_size_dim3.x = img_width;
    img_size_dim3.y = img_height;
    img_size_dim3.z = 1;

    // Launch CUDA kernel
    rasterize_forward_batched<<<tile_bounds_dim3, block_dim3>>>(
        tile_bounds_dim3,
        img_size_dim3,
        gaussian_ids_sorted_flat.data_ptr<int32_t>(),
        reinterpret_cast<const int2 *>(tile_bins_flat.data_ptr<int>()),
        reinterpret_cast<const float2 *>(xys_flat.data_ptr<float>()),
        reinterpret_cast<const float3 *>(conics_flat.data_ptr<float>()),
        reinterpret_cast<const float3 *>(colors_flat.data_ptr<float>()),
        final_idx.data_ptr<int>(),
        reinterpret_cast<float3 *>(out_img.data_ptr<float>()),
        N  // gaussians_per_image
    );

    return std::make_tuple(out_img, final_idx);
}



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
        const torch::Tensor &v_output //, // dL_dout_color
    ) {
    DEVICE_GUARD(xys);
    CHECK_INPUT(xys);
    CHECK_INPUT(colors);

    if (xys.ndimension() != 2 || xys.size(1) != 2) {
        AT_ERROR("xys must have dimensions (num_points, 2)");
    }

    if (colors.ndimension() != 2 || colors.size(1) != 3) {
        AT_ERROR("colors must have 2 dimensions");
    }

    const int num_points = xys.size(0);
    const dim3 tile_bounds = {
        (img_width + block_width - 1) / block_width,
        (img_height + block_width - 1) / block_width,
        1
    };
    const dim3 block(block_width, block_width, 1);
    const dim3 img_size = {img_width, img_height, 1};
    const int channels = colors.size(1);

    torch::Tensor v_xy = torch::zeros({num_points, 2}, xys.options());
    torch::Tensor v_xy_abs = torch::zeros({num_points, 2}, xys.options());
    torch::Tensor v_conic = torch::zeros({num_points, 3}, xys.options());
    torch::Tensor v_colors =
        torch::zeros({num_points, channels}, xys.options());

    rasterize_backward_kernel<<<tile_bounds, block>>>(
        tile_bounds,
        img_size,
        gaussians_ids_sorted.contiguous().data_ptr<int>(),
        (int2 *)tile_bins.contiguous().data_ptr<int>(),
        (float2 *)xys.contiguous().data_ptr<float>(),
        (float3 *)conics.contiguous().data_ptr<float>(),
        (float3 *)colors.contiguous().data_ptr<float>(),
        final_idx.contiguous().data_ptr<int>(),
        (float3 *)v_output.contiguous().data_ptr<float>(),
        (float2 *)v_xy.contiguous().data_ptr<float>(),
        (float2 *)v_xy_abs.contiguous().data_ptr<float>(),
        (float3 *)v_conic.contiguous().data_ptr<float>(),
        (float3 *)v_colors.contiguous().data_ptr<float>()
    );

    return std::make_tuple(v_xy, v_xy_abs, v_conic, v_colors);
}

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
    const torch::Tensor &v_output)
{
    DEVICE_GUARD(xys);
    CHECK_INPUT(xys);
    CHECK_INPUT(colors);

    TORCH_CHECK(xys.ndimension() == 3 && xys.size(2) == 2, "xys must have shape [B, N, 2]");
    TORCH_CHECK(colors.ndimension() == 3 && colors.size(2) == 3, "colors must have shape [B, N, 3]");

    const int B = xys.size(0);
    const int N = xys.size(1);

    const dim3 tile_bounds = {
        (img_width + block_width - 1) / block_width,
        (img_height + block_width - 1) / block_width,
        B
    };

    const dim3 block(block_width, block_width, 1);
    const dim3 img_size = {img_width, img_height, 1};

    auto xys_flat = xys.contiguous().view({B * N, 2});
    auto conics_flat = conics.contiguous().view({B * N, 3});
    auto rgbs_flat = colors.contiguous().view({B * N, 3});
    auto final_idx_flat = final_idx.contiguous().view({B * img_height * img_width});
    auto v_output_flat = v_output.contiguous().view({B * img_height * img_width, 3});

    auto v_xy = torch::zeros({B, N, 2}, xys.options());
    auto v_xy_abs = torch::zeros({B, N, 2}, xys.options());
    auto v_conic = torch::zeros({B, N, 3}, xys.options());
    auto v_colors = torch::zeros({B, N, 3}, xys.options());

    auto v_xy_flat = v_xy.view({B * N, 2});
    auto v_xy_abs_flat = v_xy_abs.view({B * N, 2});
    auto v_conic_flat = v_conic.view({B * N, 3});
    auto v_colors_flat = v_colors.view({B * N, 3});

    rasterize_backward_kernel_batched<<<tile_bounds, block>>>(
        tile_bounds,
        img_size,
        gaussian_ids_sorted.contiguous().data_ptr<int>(),
        reinterpret_cast<const int2 *>(tile_bins.contiguous().data_ptr<int>()),
        reinterpret_cast<const float2 *>(xys_flat.data_ptr<float>()),
        reinterpret_cast<const float3 *>(conics_flat.data_ptr<float>()),
        reinterpret_cast<const float3 *>(rgbs_flat.data_ptr<float>()),
        final_idx_flat.data_ptr<int>(),
        reinterpret_cast<const float3 *>(v_output_flat.data_ptr<float>()),
        reinterpret_cast<float2 *>(v_xy_flat.data_ptr<float>()),
        reinterpret_cast<float2 *>(v_xy_abs_flat.data_ptr<float>()),
        reinterpret_cast<float3 *>(v_conic_flat.data_ptr<float>()),
        reinterpret_cast<float3 *>(v_colors_flat.data_ptr<float>()),
        N,
        img_height,
        img_width);

    return std::make_tuple(v_xy, v_xy_abs, v_conic, v_colors);
}
