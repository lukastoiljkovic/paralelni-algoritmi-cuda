#include <math.h>

// ============================================================================
// ZADATAK 1 - Izvori i čistači
// ============================================================================

__global__ void apply_sources_kernel(
    float *conc,
    unsigned char *cell_type,
    int H,
    int W,
    float source_value,
    float absorb_value
) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= H || j >= W) return;

    int idx = i * W + j;
    unsigned char type = cell_type[idx];

    if (type == 1) {
        conc[idx] = source_value;
    } else if (type == 2) {
        conc[idx] = fmaxf(0.0f, conc[idx] - absorb_value);
    }
}
