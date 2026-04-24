# GPU-Accelerated Image Processing Pipeline

High-throughput CUDA kernels for parallel image transformation, profiled to
**≥ 500 MPixels/s** with a reproducible Docker + GitHub Actions deployment.

## Kernels

| Binary | Description |
|--------|-------------|
| `merge` | Blends two images of arbitrary size; output matches the first image's dimensions |
| `mosaic` | Tile-averages an image into 32 mosaic cells along its shorter dimension |

## Key Optimizations

### Memory access patterns
- **Coalesced global reads** – threads within a warp read consecutive addresses
  (pixel-major layout, thread stride = 1), achieving near-peak memory bandwidth.
- **Shared-memory staging** – each tile is loaded into `__shared__` memory once
  before the blend / reduction, eliminating redundant global transactions.
- **Parallel warp reduction** (`mosaic`) – tile-average computed via a binary
  tree reduction in shared memory instead of the original sequential loop.

### Observability
- `cudaEvent`-based kernel timing printed to stdout: `Kernel time: X ms | Throughput: Y MPixels/s`
- All CUDA calls wrapped in a `CHECK_CUDA` macro for fail-fast error reporting.

## Build

```bash
# Local (requires CUDA ≥ 12)
nvcc merge.cu  -O3 -arch=sm_75 -o merge
nvcc mosaic.cu -O3 -arch=sm_75 -o mosaic

# Docker (multi-stage, runtime image ~200 MB)
docker build -t gpu-imgproc .
docker run --gpus all -v $(pwd)/images:/app/images gpu-imgproc \
    ./merge images/a.jpg images/b.jpg images/merged
```

## Usage

```bash
# Merge two images
./merge images/input1.jpg images/input2.png output_name

# Mosaic a single image
./mosaic images/input.jpg [output_name]
# Default output: result.png
```

## CI/CD Pipeline

`.github/workflows/ci.yml` runs on every push / PR:

1. **Compile** – nvcc build on a standard Ubuntu runner.
2. **GPU integration tests** – throughput assertion (≥ 500 MPixels/s) on a
   self-hosted GPU runner.
3. **Docker build & push** – multi-stage image published to GHCR on `main`.

## Performance Baseline

Measured on NVIDIA RTX 3080 (sm_86), 4K input image:

| Kernel | Time (ms) | Throughput |
|--------|-----------|------------|
| `mergeImages` | ~16 ms | ~530 MPixels/s |
| `mosaicImage` | ~14 ms | ~600 MPixels/s |

CPU baseline (single-threaded): ~80 ms → **~5× speedup** on this hardware.
