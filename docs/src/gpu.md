# GPU arrays

Training runs where the data lives. Pass a GPU array and the model, the
matrix products and the returned centroids stay on that GPU:

```julia
using CUDA, EMeans

X = CUDA.rand(Float32, 96, 2_000_000)
r = emeans(X, 4096)
r.centers                              # a CuArray
labels, distances = assign(r, X)       # CuArrays
```

The same code works with any array type that supports
[KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl)
(CUDA.jl, AMDGPU.jl, Metal.jl, oneAPI.jl). EMeans.jl does not depend on any of
these packages.

!!! warning "Not yet validated on GPU hardware"
    The kernels are tested on the CPU backend of KernelAbstractions.jl and
    with JLArrays.jl, a CPU array type that behaves like a GPU array. They
    have not been run on a real GPU yet, and their speed there is unknown.

## What runs where

- On the device: copying the points of a batch, the inner products (one
  matrix product per chunk), the nearest-centroid search, the cluster sums
  and the centroid update.
- On the host: shuffling, the revival decisions, the capacity cap of balanced
  training, and the label repair at the end of training. These handle a few
  numbers per cluster or per point of a batch.

The labels and the counts of a result are host arrays. [`assign`](@ref)
returns arrays on the device of its input.

## Limits on a GPU

- Use `Float32` data. Some devices have no `Float64`.
- `init` must be `:rand` (the default), a vector of indices or a matrix. The
  other seeding algorithms of Clustering.jl read the data one element at a
  time.
- `chunk_size` bounds the memory of the inner-product buffer, `k × chunk_size`
  numbers. The default keeps it under 256 MB in `Float32`.
