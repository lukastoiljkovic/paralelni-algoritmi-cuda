#include "common.cuh"

// ============================================================================
// BONUS - Typed risk counting (region-specific threshold)
// ============================================================================

__global__ void count_danger_kernel_typed(
    float *conc,
    int *danger_count,
    int H, int W,
    int R, int C,
    unsigned char *region_type
) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= H || j >= W) return;

    int idx = i * W + j;

    int region_row = i / R;
    int region_col = j / C;
    int region_id = region_row * (W / C) + region_col;

    unsigned char type = region_type[region_id];
    float threshold = d_region_profiles[type].danger_threshold;

    if (conc[idx] >= threshold) {
        danger_count[idx]++;
    }
}
