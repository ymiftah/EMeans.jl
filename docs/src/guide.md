# Guide

## Data layout and element types

Points are the columns of a `d×n` matrix. The model is `Float64` when the data
is `Float64`, and `Float32` for every other element type. `Float32` is the
usual choice: it is faster and the algorithm does not need more precision.

## The pass budget

`nepochs` is the number of passes over the data (default 5). It is the main
setting. More passes lower the error, with diminishing returns; 5 to 10 is
typical. It may be fractional: `nepochs=2.5` makes two full passes and one
pass over half of the points.

The batch size and the step size are derived from the problem size (`n`, `k`
and `nepochs`). Two laws are available for the batch size:

- `batch_law=:throughput` uses large batches: fewer, larger matrix products.
- `batch_law=:quality` uses batches about 8 times smaller: more updates and a
  lower error, at some cost in time.

The default `:auto` picks `:quality` for `d ≤ 16`. `batch_size` and `alpha0`
override the laws. [`Recipe`](@ref) shows what a given problem resolves to,
without training:

```julia
Recipe(1_000_000, 96, 4096; nepochs=5)
```

## Initial centroids

`init` accepts what `Clustering.kmeans` accepts, a seeding algorithm
(`:rand`, `:kmpp`, `:kmcen` or a `SeedingAlgorithm`) or a vector of `k` column
indices, and also a `d×k` matrix of centroids. The default is `:rand`. Cluster revival makes
e-means much less sensitive to the initial centroids than Lloyd's algorithm,
so `:kmpp` is rarely worth its cost.

## Cluster revival

A centroid that receives too few points is wasted. During training such a
centroid is moved next to a busy cluster, which is split in two.

- `revival=:cost` (default) moves a centroid when removing it would cost less
  than splitting another cluster would gain.
- `revival=τ` for a number `τ` moves a centroid whose mass falls below `τ`
  times the mean mass (`0.1` is the usual value).
- `revival=:none` turns revival off.

## Labels, counts and centroids

[`emeans`](@ref) labels each point during the last pass, while the centroids
still move. Each centroid returned is the exact mean of the points labelled
with it, and `counts(r)` counts those points. A point is therefore not always
labelled with its nearest final centroid. For nearest-centroid labels, call
[`assign`](@ref):

```julia
labels, distances = assign(r, X)
```

Label 0 marks a point that the last pass did not visit. This happens only
with `max_points_per_centroid`, which trains on a random subset.

`r.objective` holds the sum of squared distances of each pass, also measured
while the centroids move. It overstates the error of the final centroids;
`sum(assign(r, X)[2])` gives that.

`capture_assignments=false` skips the labels and saves memory.

## Use with Clustering.jl

[`EmeansResult`](@ref) is a `Clustering.ClusteringResult`: `assignments`,
`counts`, `wcounts` and `nclusters` work, and so do the functions of
Clustering.jl that take a clustering, such as `randindex` or `silhouettes`.
For code that needs a `KmeansResult`:

```julia
km = KmeansResult(r, X)
```

## Spherical clustering

`spherical=true` clusters by direction. Each point goes to the centroid of
highest inner product, and the centroids returned have unit norm. Normalise
the points to unit norm first; this is not checked. `assign` then returns
inner products in place of distances, where higher is closer.

```julia
X ./= sqrt.(sum(abs2, X; dims=1))
r = emeans(X, 500; spherical=true)
labels, similarities = assign(r, X)
```

## Data that does not fit in memory

[`EmeansState`](@ref) exposes the training loop. The caller loads and shuffles
the points:

```julia
st = EmeansState(d, k, n; nepochs=5)
begin!(st, initial_centers)
for rows in st.recipe.epoch_rows            # points to supply in each pass
    for batch in my_batches(rows, st.recipe.batch_size)
        labels = step!(st, batch)           # batch is d×m
    end
    end_epoch!(st)
end
centers = finalize!(st)
```

Each pass must supply `rows` points in batches of `st.recipe.batch_size` (the
last batch of a pass holds the remainder), each point at most once per pass,
in a fresh random order. A batch can be supplied in several pieces with
[`accumulate!`](@ref) followed by one [`update!`](@ref).

The loop does not keep labels across batches, so it does not repair the
labels around a revival of the last pass as `emeans` does; see
[`EmeansResult`](@ref).

## Reproducibility

Pass `rng` to fix the initial centroids, the shuffling and the revivals. With
the same generator, thread count and array type, a run is reproducible. Runs
on different backends or thread counts can differ in the last digits, since
sums are taken in a different order.
