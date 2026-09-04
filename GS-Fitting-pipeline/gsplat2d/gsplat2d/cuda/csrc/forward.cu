#include "forward.cuh"
#include "helpers.cuh"
#include <algorithm>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <iostream>
#include <cuda_fp16.h>

namespace cg = cooperative_groups;

// kernel function for projecting each gaussian on device
// each thread processes one gaussian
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
) {
    unsigned idx = cg::this_grid().thread_rank(); // idx of thread within grid
    if (idx >= num_points) {
        return;
    }
    radii[idx] = 0;
    num_tiles_hit[idx] = 0;

    float3 conic;
    float radius;
    float3 cov2d_f = cov2d[idx];
    bool ok = compute_cov2d_bounds(cov2d_f, conic, radius);
    if (!ok)
        return; // zero determinant

    conics[idx] = conic;

    float2 center = means2d[idx];
    uint2 tile_min, tile_max;
    get_tile_bbox(center, radius, tile_bounds, tile_min, tile_max, block_width);
    int32_t tile_area = (tile_max.x - tile_min.x) * (tile_max.y - tile_min.y);
    if (tile_area <= 0) {
        return;
    }

    num_tiles_hit[idx] = tile_area;
    radii[idx] = (int)radius;
    xys[idx] = center;
}

// kernel to map each intersection from tile ID and depth to a gaussian
// writes output to isect_ids and gaussian_ids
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
) {
    unsigned idx = cg::this_grid().thread_rank();
    if (idx >= num_points)
        return;
    if (radii[idx] <= 0)
        return;
    // get the tile bbox for gaussian
    uint2 tile_min, tile_max;
    float2 center = xys[idx];
    get_tile_bbox(center, radii[idx], tile_bounds, tile_min, tile_max, block_width);

    // update the intersection info for all tiles this gaussian hits
    int32_t cur_idx = (idx == 0) ? 0 : cum_tiles_hit[idx - 1];
    int64_t depth_id = (int64_t) * (int32_t *)&(depths[idx]);
    for (int i = tile_min.y; i < tile_max.y; ++i) {
        for (int j = tile_min.x; j < tile_max.x; ++j) {
            // isect_id is tile ID and depth as int32
            int64_t tile_id = i * tile_bounds.x + j; // tile within image
            isect_ids[cur_idx] = (tile_id << 32) | depth_id; // tile | depth id
            gaussian_ids[cur_idx] = idx;                     // 3D gaussian id
            ++cur_idx; // handles gaussians that hit more than one tile
        }
    }
}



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
    const int32_t* __restrict__ batch_offsets    // [B] <--- new
) {
    unsigned idx = cg::this_grid().thread_rank();
    if (idx >= total_num_points)
        return;
    if (radii[idx] <= 0)
        return;

    const int tiles_per_image = tile_bounds.x * tile_bounds.y;
    const int B = tile_bounds.z;
    const int N = total_num_points / B;
    const int batch_idx = idx / N;
    const int local_idx = idx % N;

    float2 center = xys[idx];

    uint2 tile_min, tile_max;
    get_tile_bbox(center, radii[idx], tile_bounds, tile_min, tile_max, block_width);

    int64_t depth_id = (int64_t) *((int32_t*)&(depths[idx]));

    int flat_idx = batch_idx * N + local_idx;
    int offset = (local_idx == 0) ? 0 : cum_tiles_hit[flat_idx - 1]; //inside this batch
    //int cur_idx = batch_idx * N + offset;
    //int base = (batch_idx == 0) ? 0 : cum_tiles_hit[batch_idx * (N - 1)]; //to get to the start of this batch
    
    int base = batch_offsets[batch_idx];
    int cur_idx = base + offset; 


    for (int i = tile_min.y; i < tile_max.y; ++i) {
        for (int j = tile_min.x; j < tile_max.x; ++j) {
            int64_t tile_id_in_image = i * tile_bounds.x + j;
            int64_t tile_id_global = batch_idx * tiles_per_image + tile_id_in_image;

            isect_ids[cur_idx] = (tile_id_global << 32) | depth_id;
            gaussian_ids[cur_idx] = idx;


            ++cur_idx;
        }
    }
}





// kernel to map sorted intersection IDs to tile bins
// expect that intersection IDs are sorted by increasing tile ID
// i.e. intersections of a tile are in contiguous chunks
__global__ void get_tile_bin_edges(
    const int num_intersects, const int64_t* __restrict__ isect_ids_sorted, int2* __restrict__ tile_bins
) {
    unsigned idx = cg::this_grid().thread_rank();
    if (idx >= num_intersects)
        return;
    // save the indices where the tile_id changes
    int32_t cur_tile_idx = (int32_t)(isect_ids_sorted[idx] >> 32);
    if (idx == 0 || idx == num_intersects - 1) {
        if (idx == 0)
            tile_bins[cur_tile_idx].x = 0;
        if (idx == num_intersects - 1)
            tile_bins[cur_tile_idx].y = num_intersects;
    }
    if (idx == 0)
        return;
    int32_t prev_tile_idx = (int32_t)(isect_ids_sorted[idx - 1] >> 32);
    if (prev_tile_idx != cur_tile_idx) {
        tile_bins[prev_tile_idx].y = idx;
        tile_bins[cur_tile_idx].x = idx;
        return;
    }
}

__global__ void get_tile_bin_edges_batched(
    const int num_intersects,
    const int64_t* __restrict__ isect_ids_sorted, // [sum_all_intersects]
    int2* __restrict__ tile_bins                  // [B * tiles_per_image]
) {
    unsigned idx = cg::this_grid().thread_rank();


    if (idx >= num_intersects)
        return;

    // Decode tile ID from isect ID
    int32_t cur_tile_id = (int32_t)(isect_ids_sorted[idx] >> 32);

    if (idx == num_intersects - 1) { //moved it here
        tile_bins[cur_tile_id].y = num_intersects;
    }

    if (idx == 0) {
        tile_bins[cur_tile_id].x = 0;
        return;
    }

    int32_t prev_tile_id = (int32_t)(isect_ids_sorted[idx - 1] >> 32);

    if (prev_tile_id != cur_tile_id) {
        tile_bins[prev_tile_id].y = idx;
        tile_bins[cur_tile_id].x = idx;
    }

}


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
) {
    auto block = cg::this_thread_block();


    // Compute tile indices
    int tile_x = block.group_index().x;
    int tile_y = block.group_index().y;
    int b      = block.group_index().z;  // batch index

    int tile_id = tile_y * tile_bounds.x + tile_x;
    int global_tile_id = b * (tile_bounds.x * tile_bounds.y) + tile_id;

    // Compute pixel coordinates in image
    //TODO changed from int
    unsigned i = tile_y * block.group_dim().y + block.thread_index().y;  // row
    unsigned j = tile_x * block.group_dim().x + block.thread_index().x;  // column
    
    float px = static_cast<float>(j) + 0.5f;
    float py = static_cast<float>(i) + 0.5f;
    int pix_id = b * (img_size.x * img_size.y) + i * img_size.x + j; //TODO global?
    
    bool inside = (i < img_size.y && j < img_size.x);
    bool done = !inside;


    // Gaussian index range this tile should consider
    int2 range = tile_bins[global_tile_id]; //TODO global_tile_id was computed differently no?
    const int block_size = block.size();
    int num_batches = (range.y - range.x + block_size - 1) / block_size;
    __shared__ int32_t id_batch[MAX_BLOCK_SIZE];
    __shared__ float2 xy_batch[MAX_BLOCK_SIZE];
    __shared__ float3 conic_batch[MAX_BLOCK_SIZE];

    int tr = block.thread_rank();
    float3 pix_out = {0.f, 0.f, 0.f};
    int cur_idx = -1;

    

    for (int b_idx = 0; b_idx < num_batches; ++b_idx) {



        if (__syncthreads_count(done) >= block_size) {
            break;
        }

        int batch_start = range.x + block_size * b_idx;
        int idx = batch_start + tr;

        if (idx < range.y) {
            int32_t g_id = gaussian_ids_sorted[idx];
            //int base = b * gaussians_per_image;

            id_batch[tr] = g_id;
            xy_batch[tr] = xys[g_id];
            conic_batch[tr] = conics[g_id];

        }

        block.sync();

        int batch_size = min(block_size, range.y - batch_start);
        for (int t = 0; (t < batch_size) && !done; ++t) {

       
            const float3 conic = conic_batch[t];
            const float2 xy = xy_batch[t];
            const float2 delta = {xy.x - px, xy.y - py};
            const float sigma = 0.5f * (conic.x * delta.x * delta.x +
                                        conic.z * delta.y * delta.y) +
                                conic.y * delta.x * delta.y;
            const float alpha = min(0.999f, __expf(-sigma));
            if (sigma < 0.f || alpha < 1.f / 255.f) {
                continue;
            }

            int32_t g = id_batch[t];
            const float vis = alpha; //const to this and below
            const float3 c = colors[g];
            


            pix_out.x += c.x * vis;
            pix_out.y += c.y * vis;
            pix_out.z += c.z * vis;
            cur_idx = batch_start + t;

            
        }
    }
    if (inside) {
        final_index[pix_id] = cur_idx;
        out_img[pix_id] = pix_out;
    }
    
    
    
}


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
) {
    // batch index from z dimension of block grid
    int batch_idx = blockIdx.z;
    if (batch_idx >= batch_size) return;

    // Compute tile id and pixel indices for this block/thread
    int tile_id_x = blockIdx.x;
    int tile_id_y = blockIdx.y;
    int tile_id = tile_id_y * tile_bounds.x + tile_id_x;

    unsigned i = tile_id_y * blockDim.y + threadIdx.y;  // pixel y
    unsigned j = tile_id_x * blockDim.x + threadIdx.x;  // pixel x

    float px = (float)j + 0.5f;
    float py = (float)i + 0.5f;
    int img_width = img_size.x;
    int img_height = img_size.y;
    int32_t pix_id = i * img_width + j;

    // Bounds check for pixel inside image
    bool inside = (i < img_height && j < img_width);
    bool done = !inside;

    int total_tiles = tile_bounds.x * tile_bounds.y;

    // Offsets for this batch in the concatenated arrays:
    int tile_bin_offset = batch_idx * total_tiles;
    int gaussian_offset = batch_idx * num_gaussians;
    int img_pixel_offset = batch_idx * img_width * img_height;

    int2 range = tile_bins[tile_bin_offset + tile_id];  // tile's gaussian range [start, end)

    const int block_size = blockDim.x * blockDim.y;

    int num_batches = (range.y - range.x + block_size - 1) / block_size;

    __shared__ int32_t id_batch[MAX_BLOCK_SIZE];
    __shared__ float2 xy_batch[MAX_BLOCK_SIZE];
    __shared__ float3 conic_batch[MAX_BLOCK_SIZE];

    int cur_idx = -1;  // initialize to -1 meaning no gaussian contributed yet

    int tr = threadIdx.y * blockDim.x + threadIdx.x;
    float3 pix_out = make_float3(0.f, 0.f, 0.f);

    for (int b = 0; b < num_batches; ++b) {
        if (__syncthreads_count(done) >= block_size) break;

        int batch_start = range.x + block_size * b;
        int idx = batch_start + tr;
        if (idx < range.y) {
            int32_t g_id = gaussian_ids_sorted[gaussian_offset + idx];
            id_batch[tr] = g_id;
            xy_batch[tr] = xys[gaussian_offset + g_id];
            conic_batch[tr] = conics[gaussian_offset + g_id];
        }

        __syncthreads();

        int batch_size_local = min(block_size, range.y - batch_start);
        for (int t = 0; (t < batch_size_local) && !done; ++t) {
            const float3 conic = conic_batch[t];
            const float2 xy = xy_batch[t];
            const float2 delta = make_float2(xy.x - px, xy.y - py);
            const float sigma = 0.5f * (conic.x * delta.x * delta.x +
                                        conic.z * delta.y * delta.y) +
                                conic.y * delta.x * delta.y;
            const float alpha = fminf(0.999f, expf(-sigma));
            if (sigma < 0.f || alpha < 1.f / 255.f) {
                continue;
            }

            int32_t g = id_batch[t];
            const float vis = alpha;
            const float3 c = colors[gaussian_offset + g];
            pix_out.x += c.x * vis;
            pix_out.y += c.y * vis;
            pix_out.z += c.z * vis;
            cur_idx = batch_start + t;
        }
    }

    if (inside) {
        int pix_idx = img_pixel_offset + pix_id;
        final_index[pix_idx] = cur_idx;
        out_img[pix_idx] = pix_out;
    }
}

