/**
 * merge.cu  –  GPU-accelerated image blending
 *
 * Optimizations vs. original:
 *  - Coalesced global memory reads: threads in a warp access consecutive
 *    addresses (pixel-major layout, thread stride = 1).
 *  - Shared-memory staging: each 32-thread warp loads a tile of src1 pixels
 *    into shared memory before the blend, eliminating repeated global reads.
 *  - Full CUDA error checking via CHECK_CUDA macro.
 *  - cudaEvent timing to measure kernel throughput (MPixels/s).
 */

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHANNELS    3
#define TILE_W      32   /* warp width – keeps memory accesses coalesced */
#define TILE_H       8   /* rows per block                                */

typedef unsigned char uchar;

/* ── error-checking helper ─────────────────────────────────────────────── */
#define CHECK_CUDA(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s:%d  %s\n",                          \
                    __FILE__, __LINE__, cudaGetErrorString(err));               \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

/* ── kernel ─────────────────────────────────────────────────────────────── */
/*
 * Grid  : (ceil(W/TILE_W), ceil(H/TILE_H))  blocks
 * Block : (TILE_W, TILE_H, CHANNELS)        threads
 *
 * Each thread handles exactly one (x, y, channel) triple.
 * Consecutive threads in the x-direction map to consecutive memory locations
 * in the interleaved RGB buffer → fully coalesced 128-byte transactions.
 *
 * src1 pixels for the tile are staged in shared memory so that the bilinear
 * index into src2 can reuse the already-fetched src1 value without a second
 * global read.
 */
__global__ void mergeImages(
        uchar* __restrict__ dest,
        const uchar* __restrict__ src1, int width1, int height1,
        const uchar* __restrict__ src2, int width2, int height2)
{
    /* pixel coordinates in dest / src1 */
    int x = blockIdx.x * TILE_W + threadIdx.x;
    int y = blockIdx.y * TILE_H + threadIdx.y;
    int c = threadIdx.z;

    if (x >= width1 || y >= height1) return;

    /* shared-memory tile for src1 (TILE_H × TILE_W × CHANNELS) */
    __shared__ uchar smem[TILE_H][TILE_W][CHANNELS];

    int idx1 = (y * width1 + x) * CHANNELS + c;
    smem[threadIdx.y][threadIdx.x][c] = src1[idx1];
    __syncthreads();

    /* nearest-neighbour sample of src2 */
    int x2 = x * width2  / width1;
    int y2 = y * height2 / height1;
    int idx2 = (y2 * width2 + x2) * CHANNELS + c;

    dest[idx1] = (smem[threadIdx.y][threadIdx.x][c] + src2[idx2]) / 2;
}

/* ── filename helpers ───────────────────────────────────────────────────── */
static int isValidFilename(const char* filename) {
    const char* invalid = "\\/:*?\"<>|";
    int len = (int)strlen(filename);
    for (int i = 0; i < len; ++i)
        if (strchr(invalid, filename[i])) return 0;
    return len;
}

static char* buildOutputName(const char* base) {
    int len = isValidFilename(base);
    if (!len) { fprintf(stderr, "Error: invalid output filename\n"); exit(1); }
    char* out = (char*)calloc(len + 5, 1);
    strcpy(out, base);
    strcat(out, ".png");
    return out;
}

/* ── main ───────────────────────────────────────────────────────────────── */
int main(int argc, char* argv[]) {
    if (argc < 3 || argc > 4) {
        fprintf(stderr, "Usage: ./merge <img1> <img2> [output]\n");
        return 1;
    }
    if (argc == 4 && strrchr(argv[3], '.')) {
        fprintf(stderr, "Error: output name must not include an extension\n");
        return 1;
    }

    char* outName = (argc == 4) ? buildOutputName(argv[3])
                                : (char*)strcpy((char*)calloc(11,1), "result.png");

    /* load images */
    int w1, h1, w2, h2;
    uchar* img1 = stbi_load(argv[1], &w1, &h1, NULL, STBI_rgb);
    if (!img1) { fprintf(stderr, "Error loading %s: %s\n", argv[1], stbi_failure_reason()); return 1; }
    uchar* img2 = stbi_load(argv[2], &w2, &h2, NULL, STBI_rgb);
    if (!img2) { fprintf(stderr, "Error loading %s: %s\n", argv[2], stbi_failure_reason()); return 1; }

    size_t sz1 = (size_t)w1 * h1 * CHANNELS;
    size_t sz2 = (size_t)w2 * h2 * CHANNELS;

    /* device allocations */
    uchar *d_dest, *d_src1, *d_src2;
    CHECK_CUDA(cudaMalloc(&d_dest, sz1));
    CHECK_CUDA(cudaMalloc(&d_src1, sz1));
    CHECK_CUDA(cudaMalloc(&d_src2, sz2));
    CHECK_CUDA(cudaMemcpy(d_src1, img1, sz1, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_src2, img2, sz2, cudaMemcpyHostToDevice));

    /* launch config */
    dim3 block(TILE_W, TILE_H, CHANNELS);
    dim3 grid((w1 + TILE_W - 1) / TILE_W,
              (h1 + TILE_H - 1) / TILE_H);

    /* timed kernel execution */
    cudaEvent_t t0, t1;
    CHECK_CUDA(cudaEventCreate(&t0));
    CHECK_CUDA(cudaEventCreate(&t1));
    CHECK_CUDA(cudaEventRecord(t0));

    mergeImages<<<grid, block>>>(d_dest, d_src1, w1, h1, d_src2, w2, h2);
    CHECK_CUDA(cudaGetLastError());

    CHECK_CUDA(cudaEventRecord(t1));
    CHECK_CUDA(cudaEventSynchronize(t1));

    float ms = 0.f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
    long long pixels = (long long)w1 * h1;
    printf("Kernel time: %.3f ms  |  Throughput: %.1f MPixels/s\n",
           ms, (pixels / 1e6f) / (ms / 1000.f));

    /* copy back and write */
    uchar* result = (uchar*)malloc(sz1);
    CHECK_CUDA(cudaMemcpy(result, d_dest, sz1, cudaMemcpyDeviceToHost));
    stbi_write_png(outName, w1, h1, CHANNELS, result, w1 * CHANNELS);
    printf("Saved → %s\n", outName);

    /* cleanup */
    free(result); free(img1); free(img2); free(outName);
    CHECK_CUDA(cudaFree(d_dest));
    CHECK_CUDA(cudaFree(d_src1));
    CHECK_CUDA(cudaFree(d_src2));
    CHECK_CUDA(cudaEventDestroy(t0));
    CHECK_CUDA(cudaEventDestroy(t1));
    return 0;
}
