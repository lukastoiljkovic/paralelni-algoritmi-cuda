#pragma once
#include <math.h>

// Redukcija koja radi i kad block_size nije stepen dvojke
__device__ void reduce_sum_shared(float *shared_data, int tid, int block_size) {
    __syncthreads();

    int active = block_size;
    while (active > 1) {
        int half = (active + 1) >> 1; // ceil(active/2)

        if (tid < half) {
            int other = tid + half;
            if (other < active) {
                shared_data[tid] += shared_data[other];
            }
        }
        __syncthreads();
        active = half;
    }
}

struct RegionProfile {
    float danger_threshold;
    float alpha;
};

#define MAX_TYPES 10
__constant__ RegionProfile d_region_profiles[MAX_TYPES];
