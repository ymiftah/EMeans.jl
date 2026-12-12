# Guide

## Parameters

By default, you only need to pass the data matrix `X` (`d×n`, one point per column) and the number of clusters `k`. The batch size and initial step size are derived automatically from scaling laws.

### Core options

- **`nepochs`** (`Real`, default `5`): Number of passes over the data. Fractional values (e.g. `2.5`) are supported. Five passes is typically enough to match or beat Lloyd's k-means at convergence.
- **`batch_law`** (`Symbol`, default `:auto`): How the batch size is chosen:
  - `:auto`: Uses `:quality` for `d ≤ 16` and `:throughput` otherwise.
  - `:throughput`: Larger batches for higher speed.
  - `:quality`: Batches ~8× smaller for lower final error.
- **`batch_size`** (`Integer`, optional): Overrides the batch-size law. `alpha0` adjusts automatically.
- **`alpha0`** (`Real`, optional): Overrides the initial step size (in `(0, 1]`).
- **`max_points_per_centroid`** (`Integer`, optional): Caps the training set to a random subset of `max_points_per_centroid * k` points; points not trained on receive label `0`.

### Scaling laws

With ``n`` points, ``k`` clusters, ``T`` passes (`nepochs`), and batch size ``B``:

| Law | Formula |
|:--|:--|
| Batch size (`:throughput`) | ``B = 0.014486\, k^{-0.023788}\, n^{1.028066}\, T^{0.900220}`` |
| Batch size (`:quality`) | ``B = 0.00181075\, k^{-0.023788}\, n^{1.028066}\, T^{0.900220}`` |
| Initial step size | ``\alpha_0 = 1.1171\, k^{-0.5596}\, B^{0.9644}\, n^{-0.4310}\, T^{-0.1379}`` |

``B`` is rounded to the nearest power of two and capped near ``n/2``; ``\alpha_0`` is clamped to ``[10^{-4}, 1]``. Inspect the resolved plan without training using [`EMeans.Recipe`](@ref):

```@example guide
using EMeans, Random

rng = MersenneTwister(1)
X = randn(rng, Float32, 64, 20_000)

# 1. Custom pass count
r = emeans(X, 100; nepochs=3, rng)
(r.recipe.batch_size, round(r.recipe.alpha0; digits=4), r.recipe.steps_per_pass)
```

```julia
# 2. Fractional passes
r = emeans(X, 100; nepochs=2.5)

# 3. Quality mode (~8x smaller batches)
r = emeans(X, 100; batch_law=:quality)

# 4. Manual batch size (alpha0 adjusts automatically)
r = emeans(X, 100; batch_size=1024)

# 5. Full manual override
r = emeans(X, 100; batch_size=1024, alpha0=0.05)
```

## All settings and results

| Keyword | Default | What it does |
|:--|:--|:--|
| `nepochs` | `5` | Passes over the data (may be fractional) |
| `batch_law` | `:auto` | `:auto`, `:throughput`, or `:quality` |
| `batch_size` | from law | Points per update |
| `alpha0` | from law | Initial step size in `(0, 1]` |
| `init` | `:rand` | `:rand`, `:kmpp`, `:kmcen`, a `SeedingAlgorithm`, column indices, or a `d×k` matrix |
| `revival` | `:cost` | `:cost` (default), a mass threshold `τ::Real` (e.g. `0.1`), or `:none` |
| `spherical` | `false` | Cluster by direction (cosine similarity) on unit-norm vectors |
| `max_points_per_centroid` | `nothing` | Train on a random subset of `max_points_per_centroid * k` points |
| `capture_assignments` | `true` | Record each point's label from the last pass |
| `closing_handover` | `true` | Repair last-pass labels around revivals before computing closing means |
| `chunk_size` | automatic | Points scored at once (trades memory for speed) |
| `centroid_block` | `4096` | Centroids scored in one BLAS call (tiles the distance buffer for large `k` on CPU and GPU) |
| `rng` | `Random.default_rng()` | RNG for initialization, shuffling, and revivals |
| `display` | `:none` | `:none`, `:final` (summary), or `:iter` (one line per pass) |

[`emeans`](@ref) returns an [`EmeansResult`](@ref) (a `Clustering.ClusteringResult`):

| Field / Function | What it is |
|:--|:--|
| `r.centers` | `d×k` centroids, on the same device as `X` |
| `assignments(r)` | 1-based cluster labels from the last pass (`0` if unvisited) |
| `counts(r)` | Points per cluster in the last pass |
| `nclusters(r)` | Number of clusters `k` |
| `assign(r, Xnew)` | Returns `(labels, distances)` to the nearest final centroid (or similarities if `spherical=true`) |
| `r.objective` | Per-pass objective measured while centroids move |
| `r.stats` | Per-pass [`EpochStats`](@ref) (`objective`, `time`, `imbalance`, `nsplits`) |
| `r.recipe` | Resolved [`EMeans.Recipe`](@ref) |
| `r.nsplits` | Total number of cluster revivals |
| `r.handover_stats` | `(second, searched, twins)` counts from the closing handover, or `nothing` when it did not run |

`assignments(r)` comes from the last pass at no extra cost, while centroids are still moving. For exact nearest-centroid labels, call `assign(r, X)`. For code expecting a `Clustering.KmeansResult`, convert with `KmeansResult(r, X)`.

Use `Float32` data when possible — `Float64` input runs the model in `Float64`, while `Float32` and integer inputs run in `Float32`.

## Spherical e-means

Pass `spherical=true` to cluster unit-norm vectors by cosine similarity. Centroids are rescaled to unit norm, and [`assign`](@ref) returns inner products (higher is closer):

```@example guide
Xs = X ./ sqrt.(sum(abs2, X; dims=1))
rs = emeans(Xs, 100; spherical=true, rng)
labels, similarities = assign(rs, Xs)
round(maximum(similarities); digits=3)
```

Normalize your inputs to unit norm before calling `emeans`; norms are not checked automatically.

## On GPU

Pass a GPU array (`CuArray`, `ROCArray`, `MtlArray`, `oneArray`) and training runs on that device with centroids returned on the same device. EMeans.jl never moves data between host and device implicitly:

```julia
using CUDA, EMeans

Xg = CUDA.rand(Float32, 64, 200_000)
r = emeans(Xg, 1024)
labels, distances = assign(r, Xg)     # CuArrays
```

On a GPU, use `Float32` data and `init=:rand` (default), column indices, or a `d×k` matrix.

## Approximate search (`IndexIVFFlat`)

For large numbers of centroids `k`, exact exhaustive `assign` scales linearly with `k`. [`IndexIVFFlat`](@ref) partitions the `k` centroids into `nlist` inverted lists using a coarse `emeans` quantizer and searches only the `nprobe` nearest lists per query:

```@example guide
idx = IndexIVFFlat(r.centers, 16; nprobe=4, rng)
approx_labels, approx_dists = assign(idx, X)
# Exact 2-NN search over the probed lists (returns (l1, d1, l2, d2)):
l1, d1, l2, d2 = EMeans.search_2nn(idx, X; nprobe=4)
round(sum(approx_labels .== assign(r, X)[1]) / size(X, 2); digits=3)
```

- Setting `nprobe == nlist` searches every list and matches exact exhaustive [`assign`](@ref) (with lowest-ID tie-breaking).
- Call [`EMeans.add!`](@ref)`(idx, new_centers)` to replace the indexed centroids while keeping the coarse quantizer.
- `IndexIVFFlat` runs on whichever backend (`CPU` or GPU) the centroids live on; pass a GPU array to build and query the index on the device.

## Data too big for memory

When the dataset does not fit in RAM or GPU memory, use [`EmeansState`](@ref) to feed shuffled batches yourself:

```@example guide
d, k, n = 8, 20, 4_000
Y = randn(MersenneTwister(2), Float32, d, n)

st = EmeansState(d, k, n; nepochs=3, rng=MersenneTwister(3))
EMeans.begin!(st, Y[:, randperm(MersenneTwister(4), n)[1:k]])

shuffler = MersenneTwister(5)
for rows in st.recipe.epoch_rows
    order = randperm(shuffler, n)[1:rows]
    for first in 1:st.recipe.batch_size:rows
        idx = order[first:min(first + st.recipe.batch_size - 1, rows)]
        EMeans.step!(st, Y[:, idx])   # load batch from disk or move to GPU here
    end
    EMeans.end_epoch!(st)
end
centers = EMeans.finalize!(st)
size(centers)
```

- Pass `backend=KernelAbstractions.get_backend(sample_gpu_array)` to `EmeansState` to train on a GPU, then send each batch on that device.
- Each pass must supply `st.recipe.epoch_rows[pass]` points in batches of `st.recipe.batch_size` (the last batch holds the remainder).
- If a single batch is too large for memory, call [`EMeans.accumulate!`](@ref) on sub-batches and then [`EMeans.update!`](@ref) once with the last returned [`BatchStats`](@ref).

## How it works

See [Algorithm](@ref) for the EMA update, cosine schedule, cluster revival, and closing mean.
