# Usage & Examples

> **Algorithm & theory:** For how e-means, scaling laws, cluster revival, and balanced dual updates work, see the official Python reference in [faiss (`contrib/e_means`)](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means) and the [paper](https://arxiv.org/abs/2611.09501).

All data matrices are `d × n` (one point per column). See [Julia Specifics](@ref) for layout, precision, GPU, and optional `Clustering.jl` support, and [API Reference](@ref) for all keywords and fields.

## Standard e-means

```@example guide
using EMeans, Random

rng = MersenneTwister(1)
X = randn(rng, Float32, 64, 20_000)

r = emeans(X, 100; rng)                    # 5 passes by default
labels, distances = assign(r, X)           # exact nearest final centroid
size(r.centers), extrema(labels), length(r.counts)
```

Common overrides (batch size and `alpha0` are chosen automatically from scaling laws unless specified):

```julia
r = emeans(X, 100; nepochs=2.5)            # fractional passes supported
r = emeans(X, 100; batch_law=:quality)     # :auto (default), :throughput, or :quality
r = emeans(X, 100; batch_size=1024)        # alpha0 adjusts automatically
r = emeans(X, 100; batch_size=1024, alpha0=0.05)
r = emeans(X, 100; max_points_per_centroid=256)
```

Inspect the resolved plan without training via [`EMeans.Recipe`](@ref):

```@example guide
rec = EMeans.Recipe(size(X, 2), size(X, 1), 100; nepochs=3)
(rec.batch_size, round(rec.alpha0; digits=4), rec.steps_per_pass)
```

## Spherical e-means

Pass `spherical=true` on unit-norm inputs to cluster by cosine similarity; [`assign`](@ref) returns inner products (higher is closer):

```@example guide
Xs = X ./ sqrt.(sum(abs2, X; dims=1))
rs = emeans(Xs, 100; spherical=true, rng)
labels, similarities = assign(rs, Xs)
round(maximum(similarities); digits=3)
```

## Balanced e-means

[`emeans_balanced`](@ref) produces clusters of nearly equal size (Euclidean distance only, 25 passes by default):

```@example guide
Xb = randn(rng, Float32, 16, 20_000)
rb = emeans_balanced(Xb, 32; nepochs=10, rng)

labels_bal, dists_bal = assign(rb, Xb)               # biased (balanced) routing
labels_nn, dists_nn = assign(rb, Xb; biased=false)   # plain nearest centroid
extrema(rb.counts)
```

Relax exact balance into an allowed size band with `lower_factor` and `upper_factor`, or inspect the training/polish split with [`BalancedRecipe`](@ref):

```@example guide
rb_band = emeans_balanced(Xb, 32; nepochs=10, lower_factor=0.8, upper_factor=1.25, rng)
rec_b = BalancedRecipe(size(Xb, 2), size(Xb, 1), 32; nepochs=10)
(extrema(rb_band.counts), (rec_b.train_epochs, rec_b.polish_epochs))
```

## Approximate search (`IndexIVFFlat`)

For large `k`, [`IndexIVFFlat`](@ref) partitions centroids into `nlist` inverted lists and probes `nprobe` lists per query:

```@example guide
idx = IndexIVFFlat(r.centers, 16; nprobe=4, rng)
approx_labels, approx_dists = assign(idx, X)
l1, d1, l2, d2 = EMeans.search_2nn(idx, X; nprobe=4)
round(sum(approx_labels .== assign(r, X)[1]) / size(X, 2); digits=3)
```

Use [`EMeans.add!`](@ref)`(idx, new_centers)` to replace the indexed centroids while keeping the coarse quantizer.

## Streaming / out-of-core batches

When the dataset does not fit in memory, drive training with [`EmeansState`](@ref) (or [`BalancedEmeansState`](@ref) for balanced clustering):

```@example guide
d, k, n = 8, 20, 4_000
Y = randn(MersenneTwister(2), Float32, d, n)

st = EmeansState(d, k, n; nepochs=3, rng=MersenneTwister(3))
start_training!(st, Y[:, randperm(MersenneTwister(4), n)[1:k]])

shuffler = MersenneTwister(5)
for rows in st.recipe.epoch_rows
    order = randperm(shuffler, n)[1:rows]
    for first in 1:st.recipe.batch_size:rows
        idx = order[first:min(first + st.recipe.batch_size - 1, rows)]
        train_on_batch!(st, Y[:, idx])
    end
    finish_pass!(st)
end
centers = finish_training!(st)
size(centers)
```

- If a single batch is too large for memory, call [`assign_batch_and_accumulate_statistics!`](@ref) on sub-batches, then [`move_centroids_toward_batch_means!`](@ref) once with the last returned [`BatchStats`](@ref), then [`revive_underused_clusters_when_due!`](@ref).
- For [`BalancedEmeansState`](@ref), every batch must have exactly `st.recipe.batch_size` points (`st.recipe.steps_per_pass` batches per pass; remainder points are skipped).
