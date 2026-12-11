# GPU arrays

Training runs where the data lives. Pass a GPU array and the model, the
matrix products and the returned centroids stay on that GPU. The package
never copies your data from one device to another:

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
these packages. [`emeans_balanced`](@ref) and the caller-driven loops work
the same way.

!!! warning "Not yet validated on GPU hardware"
    The kernels are tested on the CPU backend of KernelAbstractions.jl and
    with JLArrays.jl, a CPU array type that behaves like a GPU array. They
    have not been run on a real GPU yet, and their speed there is unknown.
    Nothing on this page, and none of the speed figures in the Python
    documentation, is a measurement of this package on a GPU. The snippets
    that name CUDA, AMDGPU or Metal arrays are shown as they would be written
    and were not run.

## How this differs from the Python GPU path

In Python, the GPU path is a separate class (`Emeans`, on PyTorch tensors)
with hand-written Triton and CuTe kernels, selected by `assignment_backend`
from the GPU model and the data's precision, with FP16, BF16, FP8 and INT8
variants. None of this exists here. There is one code path for CPU and GPU
arrays: the nearest-centroid search is a matrix product (`mul!`, which a GPU
array type sends to its vendor library) followed by a
KernelAbstractions.jl kernel that finds the minimum, and there is no keyword
that selects a backend: the array type selects it. [Coming from
Python](@ref) lists the Python features that are not ported.

## What runs where

- On the device: copying the points of a batch, the inner products (one
  matrix product per chunk), the nearest-centroid search, the cluster sums
  and the centroid update.
- On the host: shuffling, the revival decisions, the capacity cap and the
  bias of balanced training, and the label repair at the end of training.
  These handle a few numbers per cluster or per point of a batch. The balanced
  state moves the scores of each batch to the host.

The labels and the counts of a result are host arrays (`Vector{Int}`).
[`assign`](@ref) runs where its points `X` live and returns arrays on that
device; the centroids are moved there if they are elsewhere.

What the device must hold: your data (unless you stream it, below), the
`d×k` centroids and the same-sized batch sums, and with cost-based revival
three more `d×k` arrays (the running long axes) and, during the last pass, the
`d×k` sums for the closing mean, plus a working buffer of `d × chunk_size`
points and the `k × chunk_size` inner products. `revival=:none` and
`capture_assignments=false` need less. Python's guidance is the same in kind:
the data, the centroids with their running sums and a small working buffer.

## Using a GPU when the data does not fit on it

When the points do not fit in the device memory but the centroids do, run the
caller-driven loop of the [Guide](@ref) and copy each batch to the device yourself. Create
the state on the device with `backend`, then copy the batches:

```julia
using CUDA, KernelAbstractions, EMeans, Random

d, k, n = 96, 4096, 50_000_000
backend = KernelAbstractions.get_backend(CUDA.zeros(Float32, 1))
st = EmeansState(d, k, n; backend)
begin!(st, initial_centers)                           # a d×k host or device matrix
for rows in st.recipe.epoch_rows
    order = randperm(n)[1:rows]
    for first in 1:st.recipe.batch_size:rows
        index = order[first:min(first + st.recipe.batch_size - 1, rows)]
        batch = CuArray(read_points(index))           # your loader: host d×m matrix
        step!(st, batch)
    end
    end_epoch!(st)
end
centers = finalize!(st)                               # a CuArray
```

Every batch must be on the backend of the state, else the call is refused.
`initial_centers` may be on the host: `begin!` copies it to the device.
Overlapping loading and computing (Python suggests pinned host buffers and a
separate CUDA stream) is left to you; the package does nothing to hide the
copies. The data of this loop is never held on the device as a whole.

## Several GPUs and sharded centroids

Not ported. Python's `DistributedEmeans` (centroids copied on every GPU,
batches split across them), `EmeansShardedCentroids` (centroids split across
GPUs, for centroids too large for one GPU) and their IVF variant need
`torch.distributed`. The model of this package lives on one device, so both
the data (or its batches) and the centroids must fit on one device. See
[Coming from Python](@ref).

## Checking GPU code without a GPU

[JLArrays.jl](https://github.com/JuliaGPU/GPUArrays.jl) provides `JLArray`, a CPU array
type that runs the same KernelAbstractions.jl kernels and refuses
element-by-element indexing, as a GPU array does. This is what the package's
own tests use. It shows the data flow and catches scalar-indexing mistakes;
it says nothing about speed.

```julia
using EMeans, JLArrays, Random

rng = MersenneTwister(1)
X = randn(rng, Float32, 16, 20_000)
r = emeans(JLArray(X), 50; rng)
r.centers isa JLArray                        # true: the centroids stay on the "device"
labels, distances = assign(r, JLArray(X))    # JLArrays
assignments(r) isa Vector{Int}               # true: labels are returned on the host
```

The caller-driven loop on the stand-in device uses
`backend=JLArrays.JLBackend()`, or `KernelAbstractions.get_backend(array)`.

## Element types and precision

- Use `Float32` data. Some devices have no `Float64`; with `Float64` data the
  model is `Float64`.
- Other element types (`Float16`, integers) give a `Float32` model, the
  points being converted to `Float32` as they are loaded into the working
  buffer. This was tested with `Float16` on the stand-in device only.
- There is no BF16, FP16, FP8 or INT8 operand path. Python converts
  `FP32` data on a GPU to BF16 for the search by default, because recent GPUs
  multiply 16-bit numbers faster, and offers `QuantizedEmeans` with converters
  to choose a format. Here the search is always in the model's precision,
  which is what Python calls `quantizer=None` (native FP32). The Python
  caveats on 16-bit formats (FP16 overflows at 65,520; centering for data
  far from the origin; low dimension) therefore do not apply.
- Python's note that the centroids, the running sums and the returned
  distances always stay in FP32 holds here too: they are in the model's type.

## Limits on a GPU

- `init` must be `:rand` (the default), a vector of indices or a matrix. The
  other seeding algorithms of Clustering.jl read the data one element at a
  time.
- `chunk_size` bounds the memory of the inner-product buffer, `k × chunk_size`
  numbers. The default keeps it under 256 MB in `Float32` (and the chunk at
  65,536 points at most).
- Non-finite values: a point with `NaN` or `Inf` coordinates has no nearest
  centroid and the assignment raises an `ArgumentError`. The Python GPU
  path does not check its data and can train silently on a few bad values;
  here you get an error instead, as on the CPU. This check was exercised on
  the stand-in device, not on a GPU.
- Reproducibility: sums are accumulated in a different order on a different
  backend, so results agree up to rounding, not bit for bit. Python's
  `torch.use_deterministic_algorithms` has no counterpart.
- The undocumented keyword `kernels=true` runs the KernelAbstractions.jl
  kernels on the CPU; it is for testing.
