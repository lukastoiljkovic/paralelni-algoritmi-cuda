// ============================================================================
// ZADATAK 1 - Simulacija difuzije na GPU
// ============================================================================

__global__ void diffusion_step_kernel(
    float *conc_in,
    float *conc_out,
    int H,
    int W,
    float decay
) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= H || j >= W) return;

    int idx = i * W + j;

    float center = conc_in[idx];

    // granice su 0
    float up    = (i > 0)     ? conc_in[(i-1) * W + j] : 0.0f;
    float down  = (i < H - 1) ? conc_in[(i+1) * W + j] : 0.0f;
    float left  = (j > 0)     ? conc_in[i * W + (j-1)] : 0.0f;
    float right = (j < W - 1) ? conc_in[i * W + (j+1)] : 0.0f;

    // prosjek sebe + 4 susjeda => uvijek /5
    float new_conc = (center + up + down + left + right) * 0.2f;

    // raspadanje
    new_conc = new_conc * (1.0f - decay);

    conc_out[idx] = new_conc;
}
