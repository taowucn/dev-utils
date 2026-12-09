#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

constexpr std::size_t kMiB = 1024 * 1024;
constexpr std::size_t kBufferBytes = 512 * kMiB;
constexpr std::size_t kElementCount = kBufferBytes / sizeof(std::uint32_t);
constexpr int kCopies = 64;
constexpr int kThreads = 256;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(cudaGetErrorName(status)) + ": " +
                                 cudaGetErrorString(status));
    }
}

struct Resources {
    std::uint32_t* source = nullptr;
    std::uint32_t* destination = nullptr;
    unsigned int* mismatch = nullptr;
    cudaEvent_t begin = nullptr;
    cudaEvent_t end = nullptr;

    ~Resources() {
        if (end) cudaEventDestroy(end);
        if (begin) cudaEventDestroy(begin);
        if (mismatch) cudaFree(mismatch);
        if (destination) cudaFree(destination);
        if (source) cudaFree(source);
    }
};

__global__ void fillSource(std::uint32_t* source) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < kElementCount; index += stride) {
        source[index] = static_cast<std::uint32_t>(index) ^ 0x9e3779b9U;
    }
}

__global__ void compareBuffers(const std::uint32_t* source, const std::uint32_t* destination,
                               unsigned int* mismatch) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < kElementCount; index += stride) {
        if (source[index] != destination[index]) {
            atomicExch(mismatch, 1U);
            return;
        }
    }
}

}

int main() {
    try {
        cudaDeviceProp properties{};
        check(cudaSetDevice(0));
        check(cudaGetDeviceProperties(&properties, 0));
        const int blocks = properties.multiProcessorCount * 8;

        Resources resources;
        check(cudaMalloc(&resources.source, kBufferBytes));
        check(cudaMalloc(&resources.destination, kBufferBytes));
        check(cudaMalloc(&resources.mismatch, sizeof(unsigned int)));
        check(cudaEventCreate(&resources.begin));
        check(cudaEventCreate(&resources.end));

        fillSource<<<blocks, kThreads>>>(resources.source);
        check(cudaGetLastError());
        check(cudaMemcpy(resources.destination, resources.source, kBufferBytes,
                         cudaMemcpyDeviceToDevice));
        check(cudaMemset(resources.destination, 0, kBufferBytes));
        check(cudaDeviceSynchronize());

        check(cudaEventRecord(resources.begin));
        for (int iteration = 0; iteration < kCopies; ++iteration) {
            check(cudaMemcpy(resources.destination, resources.source, kBufferBytes,
                             cudaMemcpyDeviceToDevice));
        }
        check(cudaEventRecord(resources.end));
        check(cudaEventSynchronize(resources.end));
        float milliseconds = 0;
        check(cudaEventElapsedTime(&milliseconds, resources.begin, resources.end));
        if (milliseconds <= 0) throw std::runtime_error("Invalid CUDA event duration");

        check(cudaMemset(resources.mismatch, 0, sizeof(unsigned int)));
        compareBuffers<<<blocks, kThreads>>>(resources.source, resources.destination,
                                             resources.mismatch);
        check(cudaGetLastError());
        unsigned int mismatch = 0;
        check(cudaMemcpy(&mismatch, resources.mismatch, sizeof(mismatch), cudaMemcpyDeviceToHost));
        if (mismatch) throw std::runtime_error("Device-to-device copy validation failed");

        const double payloadGBs = static_cast<double>(kBufferBytes) * kCopies /
                                  (milliseconds * 1e6);
        std::cout << std::fixed << std::setprecision(2)
                  << "GPU: " << properties.name << '\n'
                  << "cudaMemcpyDeviceToDevice: " << kCopies << " copies of "
                  << kBufferBytes / kMiB << " MiB\n"
                  << "Average time: " << milliseconds / kCopies << " ms/copy\n"
                  << "Copy payload bandwidth: " << payloadGBs << " GB/s\n"
                  << "Effective bandwidth (read + write): " << 2 * payloadGBs << " GB/s\n"
                  << "Logical bandwidth, not hardware DRAM byte counters.\n"
                  << "Data validation: PASS\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}