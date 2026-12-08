// Standalone PCIe transfer measurements for the per-layer KV layout on one GPU.
// Each restored block goes into a different physical page. No serving code uses this probe.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

static void run(int layers, int kv_heads, int blocks, bool scattered) {
    const size_t page_bytes = size_t(kv_heads) * 16 * 128 * sizeof(uint16_t);
    const size_t total = 2 * size_t(layers) * blocks * page_bytes;
    unsigned char *pool, *backup, *expected;
    check(cudaMalloc(&pool, 2 * total));
    check(cudaMallocHost(&backup, total));
    check(cudaMallocHost(&expected, total));
    for (size_t i = 0; i < total; ++i) {
        expected[i] = static_cast<unsigned char>((i ^ (i >> 7) ^ (i >> 17) ^ (i >> 25)) * 131);
    }
    cudaStream_t stream;
    cudaEvent_t start, end;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    // Physical pages use [kind, layer, block, kv_head, token, head_dim].
    auto copy = [&](unsigned char* host, bool other_pages, cudaMemcpyKind direction) {
        for (int plane = 0; plane < layers * 2; ++plane) {
            const int width = scattered ? 1 : blocks;
            for (int i = 0; i < blocks; i += width) {
                const int page = scattered ? (2 * i + int(other_pages)) : (i + int(other_pages) * blocks);
                auto* device = pool + (size_t(plane) * blocks * 2 + page) * page_bytes;
                auto* flat = host + (size_t(plane) * blocks + i) * page_bytes;
                if (direction == cudaMemcpyHostToDevice) {
                    check(cudaMemcpyAsync(device, flat, width * page_bytes, direction, stream));
                } else {
                    check(cudaMemcpyAsync(flat, device, width * page_bytes, direction, stream));
                }
            }
        }
    };
    copy(expected, false, cudaMemcpyHostToDevice);
    check(cudaStreamSynchronize(stream));
    std::vector<float> save, restore;
    auto timed = [&](bool other, cudaMemcpyKind direction) {
        check(cudaEventRecord(start, stream));
        copy(backup, other, direction);
        check(cudaEventRecord(end, stream));
        check(cudaEventSynchronize(end));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start, end));
        return ms;
    };
    for (int rep = 0; rep < 4; ++rep) {
        const float read_ms = timed(false, cudaMemcpyDeviceToHost);
        const float write_ms = timed(true, cudaMemcpyHostToDevice);
        if (rep) {
            save.push_back(read_ms);
            restore.push_back(write_ms);
        }
    }
    std::memset(backup, 0, total);
    copy(backup, true, cudaMemcpyDeviceToHost);
    check(cudaStreamSynchronize(stream));
    if (std::memcmp(backup, expected, total) != 0) std::exit(2);
    std::sort(save.begin(), save.end());
    std::sort(restore.begin(), restore.end());
    std::printf("%d,%d,%d,%s,%zu,%.3f,%.3f,yes\n", layers, kv_heads, blocks,
                scattered ? "scattered" : "contiguous", total, save[1], restore[1]);
    check(cudaEventDestroy(end));
    check(cudaEventDestroy(start));
    check(cudaStreamDestroy(stream));
    check(cudaFreeHost(expected));
    check(cudaFreeHost(backup));
    check(cudaFree(pool));
}

int main() {
    std::puts("layers,kv_heads,blocks,layout,bytes,save_median_ms,restore_median_ms,equal");
    for (int blocks : {16, 128}) {
        for (bool scatter : {false, true}) {
            run(28, 4, blocks, scatter);
            run(48, 8, blocks, scatter);
        }
    }
}
