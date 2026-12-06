#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <vector>
#include "vector_add.cuh"

TEST(VectorAdd, OddSize){
    int n = 1000;
    std::vector<float> a(n);
    std::vector<float> b(n);
    std::vector<float> c(n);
    for(int i = 0; i < n; i++){
        a[i] = i;
        b[i] = 2*i;
    }
    
    float* d_a = nullptr;
    cudaMalloc(&d_a, n*sizeof(float));
    float* d_b = nullptr;
    cudaMalloc(&d_b, n*sizeof(float));
    float* d_c = nullptr;
    cudaMalloc(&d_c, n*sizeof(float));

    cudaMemcpy(d_a, a.data(), n*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b.data(), n*sizeof(float), cudaMemcpyHostToDevice);
    vector_add(d_a, d_b, d_c, n);
    cudaMemcpy(c.data(), d_c, n*sizeof(float), cudaMemcpyDeviceToHost);
    for(int i = 0; i < n; i++){
        EXPECT_EQ(c[i], 3.0f * i);
    }
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
}