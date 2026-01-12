#include "common.cuh"

// ============================================================================
// BONUS - Typed hotspot detection (region-specific alpha)
// ============================================================================

__global__ void region_hotspot_stats_kernel_typed(
    int *danger_steps,
    int H, int W,
    int R, int C,
    float *region_means,
    float *region_stds,
    unsigned char *is_hotspot,
    unsigned char *region_type
) {
    int region_row = blockIdx.y;
    int region_col = blockIdx.x;
    int regions_w = W / C;
    int region_id = region_row * regions_w + region_col;

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int block_size = blockDim.x * blockDim.y;

    int global_i = region_row * R + threadIdx.y;
    int global_j = region_col * C + threadIdx.x;

    extern __shared__ char shared_mem[];
    int *shared_danger = (int*)shared_mem;
    float *shared_temp = (float*)(shared_mem + R * C * sizeof(int));

    unsigned char type = region_type[region_id];
    float alpha_local = d_region_profiles[type].alpha;

    int value = 0;
    if (global_i < H && global_j < W) {
        value = danger_steps[global_i * W + global_j];
    }
    shared_danger[tid] = value;
    __syncthreads();

    // mean
    shared_temp[tid] = (float)shared_danger[tid];
    reduce_sum_shared(shared_temp, tid, block_size);

    float mean = 0.0f;
    if (tid == 0) {
        mean = shared_temp[0] / (float)block_size;
        region_means[region_id] = mean;
        shared_temp[0] = mean;
    }
    __syncthreads();
    mean = shared_temp[0];

    // std
    float diff = (float)shared_danger[tid] - mean;
    shared_temp[tid] = diff * diff;
    reduce_sum_shared(shared_temp, tid, block_size);

    float std_dev = 0.0f;
    if (tid == 0) {
        float variance = shared_temp[0] / (float)block_size;
        std_dev = sqrtf(variance);
        region_stds[region_id] = std_dev;
        shared_temp[0] = std_dev;
    }
    __syncthreads();
    std_dev = shared_temp[0];

    float threshold = mean + alpha_local * std_dev;

    if (global_i < H && global_j < W) {
        int global_idx = global_i * W + global_j;
        is_hotspot[global_idx] = (shared_danger[tid] > threshold) ? 1 : 0;
    }
}
