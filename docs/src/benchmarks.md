# Benchmarks

The Julia numbers on this page come from `benchmark/run.jl` and
`benchmark/reference.py` in the repository, run once on one machine. They show
orders of magnitude, not precise ratios. They were measured on a CPU, with no
GPU, on three synthetic problems; nothing here measures EMeans.jl on a GPU or
at the scale of the paper's experiments.

## What the paper and the Python implementation report

These are results of the authors, for their implementation and their
experiments, quoted so that you know what to expect and where to look. They
are not measurements of this package.

- e-means reaches the loss of Lloyd's k-means in about 10 times fewer epochs
  and, on their CPU and GPU timings, about 10 times less wall-clock, and
  reaches a lower loss at convergence, with no additional hyperparameter. A
  figure in the
  [Python README](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)
  compares e-means with Lloyd's k-means in epochs, CPU time and GPU time. It
  reports 5 passes as typically enough to beat Lloyd's loss at convergence.
- The Python README states that e-means is robust to a large array of scales,
  datasets and dimensions (see the paper). Its source records that the
  constants of the scaling laws were fitted on full passes over 100,000 to 100
  million training rows from 23 datasets.
- The Python source records why the default `batch_law` is `:auto`: on 30,000
  synthetic configurations (`n` from ``10^5`` to ``10^6``, `k` from 10 to
  ``10^4``) at 3 passes, the throughput batch made 8 times fewer updates and
  cost e-means 11 to 20 percentage points of wins against Lloyd's algorithm at
  25 iterations when `d ≤ 16`, and 0 to 6 points above that dimension.
- The Python source also records that on 2-D data (the foursquare and geonames
  corpora), reviving dead clusters by mass cost held-out error: switching it
  off lowered the median held-out error by 7 to 10% (36 paired runs, 3
  passes), and made no difference at `d = 3` and `d = 14`. This package does
  not switch revival off at low dimension (see [Guide](@ref)).
- Python advises a GPU when ``n \times k > 10^{10}``.
- The reproduction scripts of the paper are in `benchs/e_means` of faiss, and
  demos in the Python tree run on DEEP1M (one GPU, 3 passes, 10 seeds) and on
  10 billion DINO vectors (resident on two GPUs, and streamed from SSD). None
  of these was run for this package. See [Coming from Python](@ref).

The results below are this package's own, on a much smaller scale. They agree
in direction with the first claim: 5 passes of e-means beat 25 Lloyd iterations
here, and 10 Lloyd iterations did not reach its error either.

## Setup

- Machine: a cloud virtual machine with 4 virtual cores (Intel Xeon, 2.3 GHz)
  and 15 GB of memory, shared with other tenants. Repeated timings on it vary
  by up to about 30%. No GPU.
- Julia 1.10.10 with 4 threads and 4 OpenBLAS threads; EMeans.jl at the
  commit of this page; Clustering.jl 0.15.
- Python: `faiss-cpu` 1.16.1 with 4 OpenMP threads.
- Data: mixtures of Gaussians with unit covariance, with component weights
  proportional to the cube of a uniform number, generated with a fixed seed.
- Every Julia method starts from the same `k` random points. The reference
  e-means is run with the batch size and initial step that EMeans.jl
  resolved, because the released `faiss-cpu` has older constants for the two
  laws than the source this port follows. It draws its own initial points.
- Error is the sum of squared distances of all points to their nearest final
  centroid. The relative error is against `Clustering.kmeans` with 25
  iterations.
- e-means timings are the best of 2 runs, after compilation. The k-means
  timings are single runs. `Clustering.kmeans` runs with `tol=0`, so that it
  performs the stated number of iterations.

## Results

The tables and figures below are built from the files in
[`benchmark/results`](https://github.com/ymiftah/EMeans.jl/tree/main/benchmark/results)
each time the documentation is built, so they always show the committed run.

```@setup bench
using CairoMakie, EMeans, Markdown, Printf

const RESULTS = joinpath(pkgdir(EMeans), "benchmark", "results")

function readtsv(name)
    lines = readlines(joinpath(RESULTS, name))
    header = Symbol.(split(lines[1], '\t'))
    return [NamedTuple{Tuple(header)}(Tuple(split(l, '\t'))) for l in lines[2:end]]
end

rows = map(vcat(readtsv("julia.tsv"), readtsv("python.tsv"))) do r
    (
        dataset=String(r.dataset),
        method=String(r.method),
        seconds=parse(Float64, r.seconds),
        sse=parse(Float64, r.sse),
        spread=parse(Float64, r.spread),
    )
end
problems = Dict(
    String(r.dataset) => (d=r.d, n=parse(Int, r.n), k=parse(Int, r.k)) for
    r in readtsv("recipes.tsv")
)
datasets = unique(r.dataset for r in rows)
find(dataset, method) = only(r for r in rows if r.dataset == dataset && r.method == method)
passes(method) = parse(Int, last(split(method, '-')))

# Method families: label, colour, marker.
families = [
    ("emeans-" => ("EMeans.jl `emeans`", :royalblue, :circle)),
    ("faiss-emeans-" => ("faiss `NumpyEmeans` (Python)", :darkorange, :utriangle)),
    ("Clustering.kmeans-" => ("`Clustering.kmeans` (Lloyd)", :crimson, :rect)),
    ("faiss-kmeans-" => ("faiss `Kmeans` (Lloyd)", :gray40, :diamond)),
]
family(method) = last(only(f for f in families if startswith(method, first(f))))

function label(method)
    name = first(family(method))
    law = occursin("throughput", method) ? ", `:throughput`" :
          occursin("quality", method) ? ", `:quality`" : ""
    return name * law
end

function results_table(dataset)
    base = find(dataset, "Clustering.kmeans-25").sse
    out = "| Method | Passes | Time (s) | Error (SSE) | Relative error |\n|:--|--:|--:|--:|--:|\n"
    for r in rows
        (r.dataset == dataset && !occursin("balanced", r.method)) || continue
        out *= @sprintf(
            "| %s | %d | %.2f | %.4e | %.4f |\n",
            label(r.method), passes(r.method), r.seconds, r.sse, r.sse / base
        )
    end
    return Markdown.parse(out)
end

function python_table()
    out = "| Dataset | Recipe | Julia (s) | Python (s) | Python / Julia time | Julia / Python error |\n|:--|:--|--:|--:|--:|--:|\n"
    for dataset in datasets, config in configs
        jl, py = find(dataset, "emeans-$config"), find(dataset, "faiss-emeans-$config")
        law, n = split(config, '-')
        out *= @sprintf(
            "| %s | `:%s`, %s passes | %.2f | %.2f | %.2f | %.4f |\n",
            dataset, law, n, jl.seconds, py.seconds, py.seconds / jl.seconds, jl.sse / py.sse
        )
    end
    return Markdown.parse(out)
end

function kmeans_table()
    out = "| Dataset | `emeans` (s) | Lloyd iterations | `kmeans` (s) | Speed-up | `emeans` / `kmeans` error |\n|:--|--:|--:|--:|--:|--:|\n"
    for dataset in datasets, iters in (10, 25)
        em, km = find(dataset, "emeans-throughput-5"), find(dataset, "Clustering.kmeans-$iters")
        out *= @sprintf(
            "| %s | %.2f | %d | %.2f | %.0fx | %.4f |\n",
            dataset, em.seconds, iters, km.seconds, km.seconds / em.seconds, em.sse / km.sse
        )
    end
    return Markdown.parse(out)
end

function balanced_table()
    out = "| Dataset | Implementation | Time (s) | Error (SSE) | Size spread |\n|:--|:--|--:|--:|--:|\n"
    for dataset in datasets
        any(r -> r.dataset == dataset && r.method == "balanced-25", rows) || continue
        for (method, name) in (
            "balanced-25" => "`emeans_balanced`",
            "faiss-balanced-25" => "faiss `NumpyEmeansBalanced`",
            "emeans-quality-5" => "`emeans`, `:quality`, 5 passes (not balanced)",
        )
            r = find(dataset, method)
            out *= @sprintf("| %s | %s | %.2f | %.4e | %.4f |\n", dataset, name, r.seconds, r.sse, r.spread)
        end
    end
    return Markdown.parse(out)
end

comma(n) = replace(string(n), r"(?<=\d)(?=(\d{3})+$)" => ",")
nothing
```

### Time against error

Each point is one run: its wall-clock time and its error relative to
`Clustering.kmeans` with 25 iterations (the dashed line). Lower and further
left is better. The number next to a point is its number of passes over the
data.

```@example bench
fig = Figure(; size=(1000, 520))
for (i, dataset) in enumerate(datasets)
    p = problems[dataset]
    ax = Axis(
        fig[1, i];
        title="$dataset\nn = $(comma(p.n)), d = $(p.d), k = $(comma(p.k))",
        xlabel="time (s, log scale)",
        ylabel=i == 1 ? "error relative to Clustering.kmeans, 25 iterations" : "",
        xscale=log10,
        xticks=([0.3, 1, 3, 10, 30, 100, 300], ["0.3", "1", "3", "10", "30", "100", "300"]),
    )
    base = find(dataset, "Clustering.kmeans-25").sse
    hlines!(ax, [1.0]; color=:black, linestyle=:dash, linewidth=1)
    for r in rows
        (r.dataset == dataset && !occursin("balanced", r.method)) || continue
        _, color, marker = family(r.method)
        hollow = occursin("quality", r.method)
        scatter!(
            ax, [r.seconds], [r.sse / base];
            marker, markersize=14, color=hollow ? :white : color,
            strokecolor=color, strokewidth=2,
        )
        text!(
            ax, r.seconds, r.sse / base;
            text=string(passes(r.method)), offset=(8, 4), fontsize=11, color,
        )
    end
    xlims!(ax, nothing, 2 * maximum(r.seconds for r in rows if r.dataset == dataset))
end
entries = [
    MarkerElement(; marker=m, color=c, markersize=14) for (_, (_, c, m)) in families
]
names = [replace(first(last(f)), "`" => "") for f in families]
push!(entries, MarkerElement(; marker=:circle, color=:white, strokecolor=:black, strokewidth=2, markersize=14))
push!(names, "hollow marker: :quality law")
Legend(fig[2, 1:3], entries, names; orientation=:horizontal, nbanks=2, framevisible=false)
fig
```

### Julia against Python

The same algorithm, in EMeans.jl and in faiss's NumPy implementation, with
the same batch size and initial step. A bar above 1 means EMeans.jl was
faster.

```@example bench
configs = ["throughput-5", "throughput-10", "quality-5", "quality-10"]
fig = Figure(; size=(900, 380))
ax = Axis(
    fig[1, 1];
    xticks=(1:length(datasets), datasets),
    ylabel="time of faiss NumpyEmeans / time of EMeans.jl",
    title="e-means: speed of EMeans.jl relative to the Python reference",
)
palette = [:royalblue, :lightskyblue, :seagreen, :lightgreen]
for (i, dataset) in enumerate(datasets), (j, config) in enumerate(configs)
    ratio = find(dataset, "faiss-emeans-$config").seconds / find(dataset, "emeans-$config").seconds
    barplot!(ax, [i + (j - 2.5) * 0.2], [ratio]; width=0.18, color=palette[j])
    text!(ax, i + (j - 2.5) * 0.2, ratio; text=@sprintf("%.2f", ratio), align=(:center, :bottom), fontsize=11)
end
hlines!(ax, [1.0]; color=:black, linestyle=:dash, linewidth=1)
Legend(
    fig[1, 2],
    [PolyElement(; color=c) for c in palette],
    [":throughput, 5 passes", ":throughput, 10 passes", ":quality, 5 passes", ":quality, 10 passes"];
    framevisible=false,
)
fig
```

```@example bench
python_table()
```

### e-means against `Clustering.kmeans`

Wall-clock time of `Clustering.kmeans` divided by that of
`emeans(X, k; nepochs=5)` with the `:throughput` law, and the error e-means
reached relative to that k-means run (below 1 means e-means has the lower
error).

```@example bench
fig = Figure(; size=(900, 380))
ax = Axis(
    fig[1, 1];
    xticks=(1:length(datasets), datasets),
    ylabel="time of Clustering.kmeans / time of emeans (log scale)",
    yscale=log10,
    title="Speed-up of emeans (5 passes) over Clustering.kmeans",
)
for (i, dataset) in enumerate(datasets), (j, iters) in enumerate((10, 25))
    em = find(dataset, "emeans-throughput-5")
    km = find(dataset, "Clustering.kmeans-$iters")
    ratio = km.seconds / em.seconds
    barplot!(ax, [i + (j - 1.5) * 0.35], [ratio]; width=0.32, fillto=1.0, color=(:crimson, j == 1 ? 0.45 : 1.0))
    text!(ax, i + (j - 1.5) * 0.35, ratio; text=@sprintf("%.0fx", ratio), align=(:center, :bottom), fontsize=12)
end
ylims!(ax, 1, 400)
Legend(
    fig[1, 2],
    [PolyElement(; color=(:crimson, 0.45)), PolyElement(; color=:crimson)],
    ["against 10 Lloyd iterations", "against 25 Lloyd iterations"];
    framevisible=false,
)
fig
```

```@example bench
kmeans_table()
```

### All runs

```@example bench
results_table("mix-d64")
```

```@example bench
results_table("mix-d32")
```

```@example bench
results_table("mix-d128")
```

## Balanced e-means

25 passes with the default settings. The error is that of the biased routing,
and the size spread is the standard deviation of the cluster sizes over their
mean.

```@example bench
balanced_table()
```

## Reading the results

- On these three problems, e-means with 5 passes reaches a lower error than
  Lloyd's algorithm with 25 iterations, in either implementation of Lloyd's
  algorithm.
- EMeans.jl and the reference e-means reach the same error to within 0.5%.
  EMeans.jl took between about the same time and half the time of the
  reference; the gap is largest on `mix-d128`, the problem with the most
  clusters.
- Against `Clustering.kmeans`, e-means with 5 passes was tens of times faster
  here (see the speed-up table). Most of that gap is the implementation, not
  the algorithm: faiss's `Kmeans` runs the same Lloyd iterations 10 to 20
  times faster than `Clustering.kmeans`. Against faiss's `Kmeans` with 25
  iterations, e-means with 5 passes ranges from about as fast (`mix-d32`) to
  several times faster (`mix-d128`).
- The `:quality` law gave a lower error than `:throughput` on `mix-d32` and
  `mix-d64` and a higher one on `mix-d128`, where it leaves fewer than one
  point per cluster in a batch. The default `:auto` law uses `:throughput`
  for these dimensions.
- Balanced clustering brings the size spread from about 0.4 to about 0.01,
  for an error 3 to 4% higher than unbalanced e-means.
- Timings on this shared machine moved by up to about 40% between two runs of
  the whole benchmark; the errors were identical. Read time ratios below 1.5
  as "about the same".

## Performance notes

- Most of the time goes to one matrix product per batch, in BLAS. Julia sets
  the number of BLAS threads to half of the cores on some machines; on this
  one, `LinearAlgebra.BLAS.set_num_threads(Threads.nthreads())` made that
  product about 1.8 times faster.
- Start Julia with several threads (`julia -t auto`): the nearest-centroid
  search and the cluster sums use Julia threads.

## What is not measured

- Any GPU. The GPU path has only run on the CPU and on JLArrays (see
  [GPU arrays](@ref)).
- Large `n` or `k` (the problems here have up to 500,000 points and 4,096
  clusters), so the CPU and GPU regimes of the paper are out of range.
- Spherical clustering, and balanced clustering against the Python balanced
  class beyond the two datasets above.
- Quality on real data. The datasets are Gaussian mixtures.
- Reduced-precision paths: there are none (see [Coming from Python](@ref)).

## Reproducing

```
julia --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=benchmark -t 4 benchmark/run.jl benchmark/results
pip install faiss-cpu
python benchmark/reference.py benchmark/results
```

The two scripts overwrite the result files that this page reads.
