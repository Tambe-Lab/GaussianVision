#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

// compute the 2d gaussian parameters from 3d gaussian parameters
__global__ void project_gaussians_forward_kernel(
    const int num_points,
    const float3* __restrict__ cov2d,
    const float2* __restrict__ means2d,
    const dim3 tile_bounds,
    const unsigned block_width,
    float2* __restrict__ xys,
    int* __restrict__ radii,
    float3* __restrict__ conics,
    int32_t* __restrict__ num_tiles_hit
);

__global__ void rasterize_forward_batched(
    const dim3 tile_bounds,           // tile layout: how many tiles in x, y
    const dim3 img_size,              // image size: img_width, img_height
    const int32_t* __restrict__ gaussian_ids_sorted, // [B * tiles * gaussians_per_tile]
    const int2* __restrict__ tile_bins,              // [B * tiles]
    const float2* __restrict__ xys,                  // [B * N]
    const float3* __restrict__ conics,               // [B * N]
    const float3* __restrict__ colors,               // [B * N]
    int* __restrict__ final_index,                   // [B * H * W]
    float3* __restrict__ out_img,                    // [B * H * W]
    const int gaussians_per_image                    // N
);

__global__ void rasterize_forward(
    const dim3 tile_bounds,      // (num_tiles_x, num_tiles_y, 1)
    const dim3 img_size,         // (W, H, 1)
    const int batch_size,
    const int num_gaussians,     // Number of gaussians per image (batch)
    const int32_t* __restrict__ gaussian_ids_sorted,  // [batch_size * total_gaussians]
    const int2* __restrict__ tile_bins,               // [batch_size * total_tiles]
    const float2* __restrict__ xys,                    // [batch_size * num_gaussians]
    const float3* __restrict__ conics,                 // [batch_size * num_gaussians]
    const float3* __restrict__ colors,                 // [batch_size * num_gaussians]
    int* __restrict__ final_index,                      // [batch_size * (W*H)]
    float3* __restrict__ out_img                         // [batch_size * (W*H)]
);


__global__ void map_gaussian_to_intersects(
    const int num_points,
    const float2* __restrict__ xys,
    const float* __restrict__ depths,
    const int* __restrict__ radii,
    const int32_t* __restrict__ cum_tiles_hit,
    const dim3 tile_bounds,
    const unsigned block_width,
    int64_t* __restrict__ isect_ids,
    int32_t* __restrict__ gaussian_ids
);

__global__ void map_gaussian_to_intersects_batched(
    const int total_num_points,                  // B * N
    const float2* __restrict__ xys,              // [B * N], as float2* (packed 2D points)
    const float* __restrict__ depths,            // [B * N], as float*
    const int32_t* __restrict__ radii,           // [B * N], as int32_t*
    const int32_t* __restrict__ cum_tiles_hit,   // [B * N], as int32_t*
    const dim3 tile_bounds,                      // (W, H, D), as dim3
    const unsigned block_width,
    int64_t* __restrict__ isect_ids,             // [sum_all_intersects], as int64_t*
    int32_t* __restrict__ gaussian_ids,           // [sum_all_intersects], as int32_t*
    const int32_t* __restrict__ batch_offsets 
);

__global__ void get_tile_bin_edges(
    const int num_intersects, const int64_t* __restrict__ isect_ids_sorted, int2* __restrict__ tile_bins
);

__global__ void get_tile_bin_edges_batched(
    const int num_intersects,
    const int64_t* __restrict__ isect_ids_sorted, // [sum_all_intersects]
    int2* __restrict__ tile_bins                  // [B * tiles_per_image]
);

__global__ void rasterize_forward(
    const dim3 tile_bounds,
    const dim3 img_size,
    const int32_t* __restrict__ gaussian_ids_sorted,
    const int2* __restrict__ tile_bins,
    const float2* __restrict__ xys,
    const float3* __restrict__ conics,
    const float3* __restrict__ colors,
    int* __restrict__ final_index,
    float3* __restrict__ out_img
);
