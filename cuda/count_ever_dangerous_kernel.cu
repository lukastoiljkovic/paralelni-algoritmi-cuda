// ============================================================================
// ZADATAK 2 - Brojanje ćelija koje su ikad bile opasne
// ============================================================================

__global__ void count_ever_dangerous_kernel(
    int *danger_count,
    int H,
    int W,
    int *danger_counter
) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= H || j >= W) return;

    int idx = i * W + j;

    if (danger_count[idx] > 0) {
        atomicAdd(danger_counter, 1);
    }
}
