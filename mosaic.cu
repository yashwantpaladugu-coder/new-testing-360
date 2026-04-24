/**
 * mosaic.cu  –  GPU-accelerated mosaic / tile-averaging filter
 *
 * Optimizations vs. original:
 *  - Parallel per-channel reduction inside each tile using shared memory,
 *    replacing the original sequential nested loop with O(tilePixels) work
 *    per thread with a warp-parallel reduction.
 *  - Coalesced global reads: threads are mapped so that consecutive thread
 *    indices read consecutive memory addresses.
 *  - Full CUDA error checking via CHECK_CUDA macro.
 *  - cudaEvent-based kernel timing for throughput reporting (MPixels/s).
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

#define CHANNELS      3
#define MAX_TILE_AREA 4096   /* max pixels in one tile (64×64) */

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
 * Grid  : (numTilesX, numTilesY)   blocks  – one block per tile
 * Block : (tileW, tileH)           threads – one thread per pixel in tile
 *         (clamped to actual tile dimensions)
 *
 * Per-channel average is computed with a parallel reduction in shared memory:
 *   1. Each thread loads its pixel into smem.
 *   2. Tree reduction → thread 0 holds the sum.
 *   3. Thread 0 broadcasts the average; all threads write their output pixel.
 *
 * Memory access: each thread reads / writes exactly one pixel per channel
 * at stride CHANNELS, which produces coalesced 128-byte transactions when
 * CHANNELS=3 and blockDim.x is a multiple of 32.
 */
__global__ void mosaicImage(
        uchar* __restrict__ out,
        const uchar* __restrict__ in,
        int width, int height, int tileSize)
{
    /* tile origin in image coordinates */
    int tileStartX = blockIdx.x * tileSize;
    int tileStartY = blockIdx.y * tileSize;

    /* clamp to image boundary */
    int tileEndX = min(tileStartX + tileSize, width);
    int tileEndY = min(tileStartY + tileSize, height);
    int tileW    = tileEndX - tileStartX;
    int tileH    = tileEndY - tileStartY;
    int nPixels  = tileW * tileH;

    /* pixel this thread is responsible for */
    int lx = threadIdx.x;          /* local x inside tile */
    int ly = threadIdx.y;          /* local y inside tile */
    bool active = (lx < tileW) && (ly < tileH);

    int gx = tileStartX + lx;
    int gy = tileStartY + ly;

    /* shared memory: one int per pixel per channel for reduction */
    __shared__ int smem[MAX_TILE_AREA][CHANNELS];

    int flatIdx = ly * tileW + lx;   /* linear position within tile */

    /* ── stage 1: load pixel into shared memory ── */
    for (int c = 0; c < CHANNELS; ++c) {
        smem[flatIdx][c] = active
            ? in[(gy * width + gx) * CHANNELS + c]
            : 0;
    }
    __syncthreads();

    /* ── stage 2: parallel tree reduction (power-of-2 steps) ── */
    for (int stride = nPixels >> 1; stride > 0; stride >>= 1) {
        if (flatIdx < stride) {
            for (int c = 0; c < CHANNELS; ++c)
                smem[flatIdx][c] += smem[flatIdx + stride][c];
        }
        __syncthreads();
    }

    /* ── stage 3: broadcast average and write output ── */
    if (active) {
        for (int c = 0; c < CHANNELS; ++c) {
            uchar avg = (uchar)(smem[0][c] / nPixels);
            out[(gy * width + gx) * CHANNELS + c] = avg;
        }
    }
}

/* ── filename helpers ───────────────────────────────────────────────────── */
static int isValidFilename(const char* f) {
    const char* inv = "\\/:*?\"<>|";
    int len = (int)strlen(f);
    for (int i = 0; i < len; ++i)
        if (strchr(inv, f[i])) return 0;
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
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "Usage: ./mosaic <input> [output]\n");
        return 1;
    }
    if (argc == 3 && strrchr(argv[2], '.')) {
        fprintf(stderr, "Error: output name must not include an extension\n");
        return 1;
    }

    char* outName = (argc == 3) ? buildOutputName(argv[2])
                                : (char*)strcpy((char*)calloc(11,1), "result.png");

    /* load image */
    int width, height;
    uchar* image = stbi_load(argv[1], &width, &height, NULL, STBI_rgb);
    if (!image) {
        fprintf(stderr, "Error loading %s: %s\n", argv[1], stbi_failure_reason());
        return 1;
    }

    int minDim  = (width < height) ? width : height;
    int tileSize = minDim >> 5;                          /* 32 tiles along shorter dim */
    if (tileSize < 1) tileSize = 1;

    int numTilesX = (width  + tileSize - 1) / tileSize;
    int numTilesY = (height + tileSize - 1) / tileSize;

    /* guard: shared memory assumes tile area ≤ MAX_TILE_AREA */
    if (tileSize * tileSize > MAX_TILE_AREA) {
        fprintf(stderr, "Error: tile too large (%dx%d > %d pixels). "
                        "Increase MAX_TILE_AREA and recompile.\n",
                tileSize, tileSize, MAX_TILE_AREA);
        return 1;
    }

    size_t sz = (size_t)width * height * CHANNELS;

    /* device allocations */
    uchar *d_in, *d_out;
    CHECK_CUDA(cudaMalloc(&d_in,  sz));
    CHECK_CUDA(cudaMalloc(&d_out, sz));
    CHECK_CUDA(cudaMemcpy(d_in, image, sz, cudaMemcpyHostToDevice));

    /* launch config – block covers exactly one tile */
    dim3 block(tileSize, tileSize);
    dim3 grid(numTilesX, numTilesY);

    /* timed kernel execution */
    cudaEvent_t t0, t1;
    CHECK_CUDA(cudaEventCreate(&t0));
    CHECK_CUDA(cudaEventCreate(&t1));
    CHECK_CUDA(cudaEventRecord(t0));

    mosaicImage<<<grid, block>>>(d_out, d_in, width, height, tileSize);
    CHECK_CUDA(cudaGetLastError());

    CHECK_CUDA(cudaEventRecord(t1));
    CHECK_CUDA(cudaEventSynchronize(t1));

    float ms = 0.f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
    long long pixels = (long long)width * height;
    printf("Kernel time: %.3f ms  |  Throughput: %.1f MPixels/s\n",
           ms, (pixels / 1e6f) / (ms / 1000.f));

    /* copy back and write */
    uchar* result = (uchar*)malloc(sz);
    CHECK_CUDA(cudaMemcpy(result, d_out, sz, cudaMemcpyDeviceToHost));
    stbi_write_png(outName, width, height, CHANNELS, result, width * CHANNELS);
    printf("Saved → %s\n", outName);

    /* cleanup */
    free(result); free(image); free(outName);
    CHECK_CUDA(cudaFree(d_in));
    CHECK_CUDA(cudaFree(d_out));
    CHECK_CUDA(cudaEventDestroy(t0));
    CHECK_CUDA(cudaEventDestroy(t1));
    return 0;
}
