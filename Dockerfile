# ── Stage 1: build ──────────────────────────────────────────────────────────
FROM nvidia/cuda:12.3.1-devel-ubuntu22.04 AS builder

WORKDIR /workspace

# Copy source
COPY merge.cu mosaic.cu stb_image.h stb_image_write.h ./

# Compile for sm_75 (Turing) and sm_86 (Ampere) – extend as needed
RUN nvcc merge.cu  -O3 -arch=sm_75 -gencode arch=compute_86,code=sm_86 \
        -o merge  && \
    nvcc mosaic.cu -O3 -arch=sm_75 -gencode arch=compute_86,code=sm_86 \
        -o mosaic

# ── Stage 2: runtime ─────────────────────────────────────────────────────────
FROM nvidia/cuda:12.3.1-base-ubuntu22.04

WORKDIR /app

# Copy compiled binaries only (keeps image lean)
COPY --from=builder /workspace/merge  .
COPY --from=builder /workspace/mosaic .

# Sample images directory expected at runtime via volume mount:
#   docker run --gpus all -v $(pwd)/images:/app/images gpu-imgproc ./merge ...
VOLUME ["/app/images"]

LABEL org.opencontainers.image.description="GPU-accelerated image processing pipeline"
