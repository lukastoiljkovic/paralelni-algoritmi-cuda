// ============================================================================
// ZADATAK 2 - Praćenje rizika kroz vreme
// ============================================================================

__global__ void count_danger_kernel(
    float *conc,
    int *danger_count,
    int H,
    int W,
    float danger_threshold
) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= H || j >= W) return;

    int idx = i * W + j;

    if (conc[idx] >= danger_threshold) {
        danger_count[idx]++;
    }
}
