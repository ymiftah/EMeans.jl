# Guide

This page covers everything you need to run [`emeans`](@ref) on data that
fits in memory, and to run the training loop yourself on data that does not.
[Balanced clustering](@ref) and [GPU arrays](@ref) have their own pages, [How
it works](@ref) has the algorithm, and [Coming from Python](@ref) lists the
differences with the faiss implementation this package ports.

## What e-means is

e-means is a replacement for Lloyd's k-means, developed at Meta FAIR by
Bessa et al. ([paper](https://arxiv.org/abs/2611.09501)). It processes the
points in mini-batches. Each centroid is the ratio of two exponential moving
averages: of the sum, and of the count, of the points it receives. The batch
size and the step size come from two fitted scaling laws, so that the number
of passes over the data (`nepochs`) is the only setting you normally need to
choose. [How it works](@ref) gives the update.

The paper and the faiss implementation report that e-means reaches the loss
of Lloyd's k-means in about one tenth of the epochs, and a lower loss at
convergence, with no extra hyperparameter, over a wide range of dataset
sizes, dimensions and numbers of clusters. These are claims about the
reference implementation and its experiments; the measurements of this
package, on three synthetic problems and a CPU, are on the [Benchmarks](@ref)
page.

!!! note "Citing"
    If you use e-means, please cite the paper:

    ```bibtex
    @misc{bessa2026emeans,
      title  = {{e-means}: outperforming {k-means} (in one-tenth the epochs)},
      author = {Bessa, Swann and Mazar{\'e}, Pierre-Emmanuel and Szilvasy, Gergely and
                Touvron, Hugo and Picard, David and Douze, Matthijs and J{\'e}gou, Herv{\'e}},
      year   = {2026},
      note   = {Preprint},
      url    = {https://arxiv.org/abs/2611.09501}
    }
    ```

    The Julia code is a port of the MIT-licensed reference in
    [faiss `contrib/e_means`](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means).

## Quick start

```@example guide
using EMeans, Random, Statistics

rng = MersenneTwister(1)
X = randn(rng, Float32, 64, 20_000)       # one point per column

r = emeans(X, 100; rng)                   # 100 clusters, 5 passes by default
size(r.centers)                           # (64, 100): one centroid per column
```

`r` is an [`EmeansResult`](@ref). Its labels come from the last pass over the
data, and [`assign`](@ref) finds the nearest centroid of any points:

```@example guide
assignments(r)[1:5]                       # label of the first 5 points
counts(r)[1:5]                            # points behind the first 5 centroids
Xnew = randn(rng, Float32, 64, 1_000)
labels, distances = assign(r, Xnew)       # nearest centroid, squared distance
(labels[1:5], round.(distances[1:3]; digits=1))
```

!!! note "Labels are 1-based and the second output of `assign` is the distance"
    Julia labels run from 1 to `k`, and `assign` returns `(labels, distances)`.
    The Python class returns `(distances, labels)` with labels from 0.

The model is `Float64` when the data is `Float64`, and `Float32` for every
other element type (`Float16`, integers, ...). `Float32` is the usual choice:
it is faster and the algorithm does not need more precision. All
computation is in the model's type; there are no reduced-precision (BF16,
FP16, FP8, INT8) search paths in this package.

## Data layout

Points are the **columns** of a `d×n` matrix, as in Clustering.jl. The
centroids are the columns of the `d×k` matrix `r.centers`. This is the
transpose of the Python layout, where `x` has shape `(n, d)` and the centroids
`(k, d)`. If your data is `n×d`, pass `permutedims(X)` (a copy) or `X'`
(a lazy wrapper; the result is correct but slower, since the columns are not
contiguous).

## The pass budget

`nepochs` is the number of passes over the data (default 5). It is the main
setting. More passes lower the error, with diminishing returns; 5 to 10 is
typical, and the paper and the reference report that 5 is typically enough to
beat Lloyd's loss at convergence. It may be fractional: `nepochs=2.5` makes two full
passes and one pass over half of the points. The half pass is placed before
the last full pass, so that the closing mean is taken over a complete pass.

The batch size `B` and the initial step size `α₀` are derived from `n`, `k`
and `nepochs`. [`Recipe`](@ref) shows what a given problem resolves to,
without training. Its arguments are `n`, `d`, `k`:

```@example guide
rec = Recipe(1_000_000, 96, 4096; nepochs=5)
(rec.batch_law, rec.batch_size, round(rec.alpha0; digits=4), rec.steps_per_pass)
```

### The batch laws

Two laws give the batch size:

- `batch_law=:throughput` uses large batches: fewer, larger matrix products.
- `batch_law=:quality` uses batches about 8 times smaller: more updates and,
  usually, a lower final error, at some cost in time (and more on small
  datasets, where there are too few points per cluster in a batch).

The default `:auto` picks `:quality` for `d ≤ 16` and `:throughput`
otherwise. The reference found that the quality batch has a larger advantage at
low dimension. `batch_size` and `alpha0` override the laws.

### The scaling laws

With ``n`` points, ``k`` clusters, ``T`` passes (`nepochs`) and batch size ``B``:

| Law | Formula |
|:--|:--|
| Batch size, `:throughput` | ``B = 0.014486\, k^{-0.023788}\, n^{1.028066}\, T^{0.900220}`` |
| Batch size, `:quality` | ``B = 0.00181075\, k^{-0.023788}\, n^{1.028066}\, T^{0.900220}`` |
| Initial step size | ``\alpha_0 = 1.1171\, k^{-0.5596}\, B^{0.9644}\, n^{-0.4310}\, T^{-0.1379}`` |

These are the constants shipped in the faiss reference, which differ from the
paper's Table 2. Two constraints apply:

- The batch size is rounded to the nearest power of two and capped near
  ``n/2``. The batch therefore grows with the budget in jumps, and the quality
  is not monotone across a rounding boundary.
- The initial step size is clamped to ``[10^{-4}, 1]``. Giving `batch_size`
  without `alpha0` computes `alpha0` from the step law at that batch size.

The boundary can be seen without training. With 4 million points and 16,384
clusters, the batch doubles between 2.8 and 3 passes:

```@example guide
[Recipe(4_000_000, 96, 16_384; nepochs=T).batch_size for T in (2.8, 3)]
```

The step size then follows a cosine schedule from `α₀` down to `0.1 α₀`;
[`scheduled_alpha`](@ref) evaluates it.

### Overriding the recipe

```@example guide
# 1. Custom pass count (default scaling laws apply)
Recipe(1_000_000, 64, 1024; nepochs=3).steps_per_pass
# 2. Fractional passes: two full passes and a half one, in this order
Recipe(1_000, 64, 10; nepochs=2.5).epoch_rows
# 3. Quality mode (about 8 times smaller batch)
Recipe(1_000_000, 64, 1024; batch_law=:quality).batch_size
# 4. Manual batch size: alpha0 follows the step law at that size
Recipe(1_000_000, 64, 1024; batch_size=8192).alpha0
# 5. Full manual override
Recipe(1_000_000, 64, 1024; batch_size=8192, alpha0=0.05).alpha0
```

The same keywords go to `emeans(X, k; nepochs=3)`, `emeans(X, k;
batch_law=:quality)`, `emeans(X, k; batch_size=8192, alpha0=0.05)` and so on.

## Settings of `emeans`

Only `X` and `k` are required. All the rest are keywords.

| Keyword | Default | What it does |
|:--|:--|:--|
| `nepochs` | `5` | Passes over the data; may be fractional. |
| `batch_law` | `:auto` | `:throughput`, `:quality` or `:auto` (`:quality` for `d ≤ 16`). |
| `batch_size` | from the law | Points per update. Capped at `n`. |
| `alpha0` | from the step law | Initial step size, in `(0, 1]`. |
| `init` | `:rand` | Initial centroids: see below. |
| `revival` | `:cost` | `:cost`, a mass threshold `τ`, or `:none`: see below. |
| `spherical` | `false` | Cluster by direction, centroids on the unit sphere. |
| `max_points_per_centroid` | `nothing` | Train on a random subset of this many points per cluster. |
| `capture_assignments` | `true` | Keep the label of each point from the last pass. |
| `closing_handover` | `true` | Repair the last-pass labels around revivals: see below. |
| `chunk_size` | from `d`, `k` | Points assigned at once. Memory and speed only. |
| `rng` | `Random.default_rng()` | Random numbers for the initial centroids, the shuffling and the revivals. |
| `display` | `:none` | `:final` prints a summary, `:iter` one line per pass. |

The docstring of [`emeans`](@ref) is authoritative (`?emeans` in the REPL;
Python's `help(Emeans)`). There is also an undocumented
`kernels` keyword (default `false`) that runs the KernelAbstractions.jl
kernels on the CPU; it exists to test the GPU code path and is not useful
otherwise.

## Initial centroids

`init` accepts what `Clustering.kmeans` accepts: a seeding algorithm
(`:rand`, `:kmpp`, `:kmcen` or a `SeedingAlgorithm`) or a vector of `k` column
indices. It also accepts a `d×k` matrix of centroids. The default is `:rand`,
`k` distinct random points. Cluster revival makes e-means much less
sensitive to the initial centroids than Lloyd's algorithm, so `:kmpp` is
rarely worth its cost.

```@example guide
r = emeans(X, 100; rng, init=X[:, 1:100])                 # a matrix
r = emeans(X, 100; rng, init=randperm(rng, 20_000)[1:100]) # column indices
size(r.centers)
```

## Cluster revival

A centroid that receives too few points is wasted. During training, every
five updates such a centroid is moved next to a busy cluster, which is split
in two. This is the same idea as the split in `faiss.Kmeans`.

- `revival=:cost` (default) moves a centroid when removing it would cost less
  than splitting another cluster would gain. Each cluster keeps a running
  removal cost and a running estimate of its long axis. The rule is in [How
  it works](@ref). It needs at least two clusters: with `k = 1` there is no
  revival.
- `revival=τ` for a number `τ` moves a centroid whose mass falls below `τ`
  times the mean mass (`0.1` is the usual value), to a donor drawn in
  proportion to its mass. `τ = 0` is the same as `:none`.
- `revival=:none` turns revival off.

Revival continues until the end of training, including the last pass; the
closing handover below makes the last-pass labels consistent with it.
`r.nsplits` counts the revivals and `r.stats[i].nsplits` gives them per pass.

!!! note "Differences with the Python defaults"
    Python spells `:cost` as `unused_threshold=None`, and a number as
    `unused_threshold=τ`. In the Python classes that use mass-based revival
    by default, revival is switched off for `d ≤ 2`. Here `revival=τ` is
    applied as given in every dimension, and `:cost` is the default for
    every `k > 1` and every `d`. If revival hurts on your very low-dimensional
    data, pass `revival=:none`.

## Labels, counts and centroids

[`emeans`](@ref) labels each point during the last pass, while the centroids
still move. Each centroid returned is the exact mean of the points labelled
with it (the *closing mean*), and `counts(r)` counts those points. A point is
therefore not always labelled with its nearest final centroid. For
nearest-centroid labels, call [`assign`](@ref):

```@example guide
labels, distances = assign(r, X)
mean(labels .== assignments(r))           # most, but not all, labels agree
```

For a fixed budget of ``T`` passes it is better to run e-means for ``T``
passes and use the returned labels, than to run ``T-1`` passes and call
`assign` on the training points, which costs as much as one pass.

Label 0 marks a point that the last pass did not visit. This happens only
with `max_points_per_centroid`, which trains on a random subset (Python uses
-1).

`r.objective` holds the sum of squared distances of each pass, also measured
while the centroids move. It overstates the error of the final centroids;
`sum(assign(r, X)[2])` gives that. `capture_assignments=false` skips the
labels and saves their memory (8 bytes per point, and 4 more during training
for the handover).

### The closing handover

Cost-based revival can move a centroid during the last pass, after it already
received points. Its closing mean would then average points that no longer
belong to it. With `closing_handover=true` (the default) and captured
assignments, [`emeans`](@ref) repairs the last-pass labels at the end of
training:

1. A point assigned to a centroid before that centroid was revived takes its
   second-nearest centroid, or is assigned afresh if that centroid was also
   revived after the point was assigned to it.
2. A donor's other points from before its first later split go to the nearer
   of the two centroids of that split.
3. Every centroid becomes the mean of its final last-pass points. A centroid
   with none keeps its running position.

Without captured labels, or with `closing_handover=false`, the two centroids
of a last-pass split return the mean of the points assigned to them after the
split, and `counts` counts only those. The handover only applies to
cost-based revival. A caller-driven loop does not keep labels across batches
and so does not repair them: see below.

### What the result holds

| Result | Python | What it is |
|:--|:--|:--|
| `r.centers` | `em.centroids` | The `d×k` centroids, on the device of the data. |
| `assignments(r)` | `em.assignments` | Last-pass labels, 1-based, `0` for unvisited. |
| `counts(r)` | | Points behind each closing mean. |
| `r.objective` | `em.obj` | Error of each pass, measured while the centroids move. |
| `r.stats` | `em.iteration_stats` | One [`EpochStats`](@ref) per pass: `objective`, `time`, `imbalance`, `nsplits`. |
| `r.recipe` | `em.recipe` | The [`Recipe`](@ref): `batch_size`, `alpha0`, `steps_per_pass`, `epoch_rows`, ... |
| `r.nsplits` | `em.n_splits` | Number of revivals. |
| `r.spherical` | | Whether the clustering was by direction. |

`imbalance` is ``k \sum_j n_j^2 / n^2``, which is 1 for equal clusters.
`time` is the seconds since the start of training.

## Following a run

`display=:final` prints a summary and `display=:iter` one line per pass
(Python's `verbose=True`):

```julia
r = emeans(X, 100; rng, nepochs=2.5, display=:iter)
```

```
e-means: 20000 points in dimension 64, 100 clusters, 2.5 passes (batch 1024, alpha0 0.838, throughput batch law)
  pass 1 / 3 (20000 points, 0.16 s): objective=1.19880522747612e6, imbalance=1.222, splits=85
  pass 2 / 3 (10000 points, 0.16 s): objective=580325.3886985779, imbalance=1.05, splits=5
  pass 3 / 3 (20000 points, 0.17 s): objective=1.150239175502777e6, imbalance=1.011, splits=0
e-means finished in 0.17 s: last-pass objective 1.150239175502777e6, 90 revivals
```

(Output of one run on `randn(MersenneTwister(1), Float32, 64, 20_000)`; the times
are seconds since the start of training and vary from run to run.)

## Training on a subset

`max_points_per_centroid` caps the training set, as in `faiss.Kmeans`. When
`X` has more than `max_points_per_centroid * k` points, `emeans` trains on a
random subset of that many, and gives label 0 to the others. The scaling laws
then use the size of the subset.

```@example guide
r = emeans(X, 100; rng, max_points_per_centroid=50)    # 5000 of the 20000 points
(count(==(0), assignments(r)), sum(counts(r)))
```

Call `assign` to label the points that were left out.

## Use with Clustering.jl

[`EmeansResult`](@ref) is a `Clustering.ClusteringResult`: `assignments`,
`counts`, `wcounts` and `nclusters` work, and so do the functions of
Clustering.jl that take a clustering, such as `randindex` or `silhouettes`.
For code that needs a `KmeansResult`:

```julia
km = KmeansResult(r, X)
```

## Spherical clustering

`spherical=true` clusters by direction. It maximises the cosine similarity
between each point and its centroid. On points of norm 1 this is the same as
minimising the squared distance on the unit sphere, which equals
``2 - 2\cos``. Compared with the Euclidean update there are three changes:

- before every use, each centroid is its running average rescaled to norm 1
  (a zero centroid stays zero);
- each point goes to the centroid of highest inner product, which for points
  of norm 1 is the highest cosine similarity;
- the closing step takes each cluster's exact mean, then rescales it to norm 1.

The reported objective is the sum of ``2 - 2\langle x, c\rangle`` over the
points. Normalise the points to unit norm yourself; this is not checked.
Points of another norm are accepted silently: their labels still follow the
inner product, but long points pull their centroid harder than short ones and
the objective and the similarities are no longer cosine quantities.
[`assign`](@ref) then returns inner products in place of squared distances,
where higher is closer.

```@example guide
using LinearAlgebra: norm
Xs = X ./ sqrt.(sum(abs2, X; dims=1))
rs = emeans(Xs, 100; rng, spherical=true)
labels, similarities = assign(rs, Xs)
(round(maximum(similarities); digits=3), round(minimum(norm.(eachcol(rs.centers))); digits=3))
```

Spherical mode is not available in
[`emeans_balanced`](@ref).

## Data that does not fit in memory

[`emeans`](@ref) needs all points as one matrix. When they do not fit,
[`EmeansState`](@ref) exposes the same training loop, which `emeans` itself
runs. The caller loads and shuffles the points:

```@example guide
d, k, n = 8, 20, 4_000
Y = randn(MersenneTwister(2), Float32, d, n)
st = EmeansState(d, k, n; nepochs=3, rng=MersenneTwister(3))
begin!(st, Y[:, randperm(MersenneTwister(4), n)[1:k]])   # d×k initial centroids
shuffler = MersenneTwister(5)
for rows in st.recipe.epoch_rows            # points to supply in each pass
    order = randperm(shuffler, n)[1:rows]   # a fresh random order each pass
    for first in 1:st.recipe.batch_size:rows
        index = order[first:min(first + st.recipe.batch_size - 1, rows)]
        batch = Y[:, index]                 # in practice: read from disk
        step!(st, batch)                    # accumulate! then update!
    end
    end_epoch!(st)
end
centers = finalize!(st)
size(centers)
```

Rules:

- Call `begin!` first and `finalize!` last. `begin!` takes the `d×k` initial
  centroids; draw them yourself.
- Each pass must supply `st.recipe.epoch_rows[pass]` points, in batches of
  exactly `st.recipe.batch_size`; the last batch of a pass holds the remainder.
  A batch of another size is refused.
- Each point at most once per pass, in a fresh random order. The code checks
  the counts, not which points you send.
- A batch too large for memory can be supplied in pieces: call
  [`accumulate!`](@ref) on each piece, then [`update!`](@ref) once with what
  the last call returned. [`step!`](@ref) is `update!(st, accumulate!(st, batch))`
  and returns the batch's labels.
- Every batch must live on the backend of the state (see [GPU arrays](@ref)
  for the `backend` keyword).

```@example guide
st = EmeansState(d, k, n; nepochs=1, batch_size=1_000, rng=MersenneTwister(3))
begin!(st, Y[:, 1:k])
for first in 1:1_000:n
    accumulate!(st, Y[:, first:(first + 499)])                 # first half
    stats = accumulate!(st, Y[:, (first + 500):(first + 999)]) # second half
    update!(st, stats)
end
end_epoch!(st)
finalize!(st) |> size
```

The loop does not keep labels across batches, so it does not repair the
labels around a revival of the last pass as `emeans` does. Each centroid that
received points in the last pass becomes the exact mean of the points it
received after its last revival; the others keep their running position. The
keywords of [`emeans`](@ref) that concern the loop (`nepochs`, `batch_law`,
`batch_size`, `alpha0`, `revival`, `spherical`, `chunk_size`, `rng`) are
keywords of [`EmeansState`](@ref); the others belong to `emeans` itself. A
state is for one run: create a new one for another.

## Threads and memory

- On the CPU the nearest-centroid search is one matrix product per chunk of
  points, in BLAS, followed by a threaded search for the minimum. Start Julia
  with several threads (`julia -t auto`) and check
  `LinearAlgebra.BLAS.get_num_threads()`; the [Benchmarks](@ref) page measured
  `BLAS.set_num_threads(Threads.nthreads())` making the product about 1.8
  times faster on one machine. Python's counterparts are `faiss.omp_set_num_threads`
  and `torch.set_num_threads`.
- `chunk_size` bounds the memory of the inner-product buffer. On the CPU the
  default keeps it at about 16 million numbers at most (64 MB in `Float32`)
  with the centroids scored in blocks of at most 4096; on a device, at about 67
  million (256 MB). Raise it if you have memory and a small `k`; lower it for a very
  large `k`.
- The Python documentation recommends a GPU when ``n \times k > 10^{10}``. This
  package has not been run on a real GPU: see [GPU arrays](@ref).

## Reproducibility

Pass `rng` to fix the initial centroids, the shuffling and the revivals. With
the same generator, thread count and array type, a run is reproducible. Runs
on different backends or thread counts can differ in the last digits, since
sums are taken in a different order. The random numbers are drawn differently
from the Python implementation, so the results agree with it statistically
and not bit for bit.

## Troubleshooting

- *"some points have no nearest centroid: the data or the centroids contain
  NaN or infinite values"*: the data has a `NaN` or `Inf`. Clean it first.
  (The Python GPU path does not check for this; it can train silently on bad
  values. Here the assignment step raises on the CPU and on the
  KernelAbstractions path.)
- Very many clusters make each batch slow, as one matrix product per batch
  scores every point against every centroid. There is no approximate
  assignment in this package; see [Coming from Python](@ref).
- A very large `k` relative to `n`: with `batch_law=:quality`, a batch can
  hold fewer than one point per cluster, and the error can be higher than with
  `:throughput` (the [Benchmarks](@ref) show this on `mix-d128`). Try the other
  law or a larger `batch_size`.
- Clusters of very uneven size are normal for e-means and k-means. For
  nearly equal sizes use [`emeans_balanced`](@ref).

## Links

- The paper: [arXiv 2611.09501](https://arxiv.org/abs/2611.09501).
- The Python reference: [faiss `contrib/e_means`](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means),
  with code contributions by Gergely Szilvasy, Swann Bessa and Matthijs Douze,
  and the paper's reproduction scripts in
  [`benchs/e_means`](https://github.com/facebookresearch/faiss/tree/main/benchs/e_means).
- Browser demos of e-means and of balanced e-means in two dimensions:
  [playground](https://e-means.github.io/playground.html) and
  [balanced playground](https://e-means.github.io/balanced-playground.html).
