#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256
#endif

#ifndef UNROLL
#define UNROLL 1
#endif

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__,         \
                         __LINE__, cudaGetErrorString(err));                 \
            return 1;                                                        \
        }                                                                    \
    } while (0)

__global__ void vector_add_kernel(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  float* __restrict__ c,
                                  int n) {
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * UNROLL;

#pragma unroll
    for (int offset = 0; offset < UNROLL; ++offset) {
        int idx = base + offset;
        if (idx < n) {
            c[idx] = a[idx] + b[idx];
        }
    }
}

static double checksum(const std::vector<float>& values) {
    double total = 0.0;
    for (float value : values) {
        total += value;
    }
    return total;
}

int main() {
    const int n = 1 << 24;
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);

    std::vector<float> h_a(n);
    std::vector<float> h_b(n);
    std::vector<float> h_c(n);

    for (int i = 0; i < n; ++i) {
        h_a[i] = static_cast<float>((i % 251) * 0.5f);
        h_b[i] = static_cast<float>((i % 127) * 0.25f);
    }

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    dim3 block(BLOCK_SIZE);
    dim3 grid((n + (BLOCK_SIZE * UNROLL) - 1) / (BLOCK_SIZE * UNROLL));

    vector_add_kernel<<<grid, block>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int iter = 0; iter < 100; ++iter) {
        vector_add_kernel<<<grid, block>>>(d_a, d_b, d_c, n);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    elapsed_ms /= 100.0f;

    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    bool valid = true;
    for (int i = 0; i < n; ++i) {
        float expected = h_a[i] + h_b[i];
        if (std::fabs(h_c[i] - expected) > 1e-5f) {
            valid = false;
            break;
        }
    }

    double sum = checksum(h_c);
    std::printf("validation=%s elapsed_ms=%.6f checksum=%.6f\n",
                valid ? "PASS" : "FAIL", elapsed_ms, sum);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return valid ? 0 : 2;
}
