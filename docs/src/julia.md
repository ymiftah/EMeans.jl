# Julia Specifics

This page covers conventions and features specific to the Julia implementation. For the algorithm itself, see the official Python reference in [faiss (`contrib/e_means`)](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means).

## Data layout and indexing

- **Column-major `d × n` matrices:** Unlike NumPy/faiss (`n × d` row-major), points are the **columns** of a `d × n` matrix and centroids are `d × k`, matching [Clustering.jl](https://github.com/JuliaStats/Clustering.jl).
- **1-based labels:** Cluster labels are `1:k`. Points not visited during the final pass (for example, when `max_points_per_centroid` subsamples the dataset or `nepochs < 1`) have label `0` in `assignments(r)`.

## `Clustering.jl` integration

Both [`EmeansResult`](@ref) and [`BalancedEmeansResult`](@ref) subtype `Clustering.ClusteringResult`, and EMeans.jl re-exports `assignments`, `counts`, `wcounts`, `nclusters`, and `KmeansResult`:

- **`assignments(r)` vs `assign(r, X)`:** `assignments(r)` returns the labels recorded during the final pass at no extra cost (while centroids are still moving). Call [`assign`](@ref)`(r, X)` for exact nearest-centroid labels against the final `r.centers`.
- **Initialization (`init`):** Accepts `:rand` (default), `:kmpp`, `:kmcen`, any `Clustering.SeedingAlgorithm`, a vector of `k` column indices, or a `d × k` initial centroid matrix.
- **Interoperability:** Convert an [`EmeansResult`](@ref) to a standard `Clustering.KmeansResult` with `KmeansResult(r, X)`.

## Element types and precision

- `Float64` input runs training in `Float64`.
- `Float32` and integer inputs run training in `Float32`.
- Prefer `Float32` when possible for throughput and GPU compatibility.
- In caller-driven state ([`EmeansState`](@ref) / [`BalancedEmeansState`](@ref)), pass `eltype=Float32` (default) or `eltype=Float64` explicitly.

## GPU execution (`KernelAbstractions.jl`)

EMeans.jl dispatches on the array type via [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) and works with `CuArray` (CUDA.jl), `ROCArray` (AMDGPU.jl), `MtlArray` (Metal.jl), and `oneArray` (oneAPI.jl):

```julia
using CUDA, EMeans

Xg = CUDA.rand(Float32, 64, 200_000)
r = emeans(Xg, 1024)
labels, distances = assign(r, Xg)     # stays on device (CuArrays)
```

- **No implicit transfers:** Training runs where `X` lives, and `r.centers` stays on that device.
- **GPU initialization:** Use `init=:rand` (default), column indices, or a `d × k` centroid matrix (CPU `Clustering.jl` seeding algorithms like `:kmpp` do not run on GPU arrays).
- **Streaming on GPU:** Pass `backend=KernelAbstractions.get_backend(sample_gpu_array)` to [`EmeansState`](@ref) or [`BalancedEmeansState`](@ref), then feed batches on that device.
- **`IndexIVFFlat` on GPU:** [`IndexIVFFlat`](@ref) builds and queries on whichever backend the centroids live on.

## Tiling and threading

- **`chunk_size`** and **`centroid_block`** (default `4096`): Control the point-chunk and centroid-block sizes used to tile distance buffers on both CPU and GPU, bounding peak memory for large `n` or `k`.
- **CPU threads:** Multi-threaded CPU paths use Julia's thread pool (`julia -t auto` or `JULIA_NUM_THREADS`).
