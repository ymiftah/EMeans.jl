```@raw html
---
# https://vitepress.dev/reference/default-theme-home-page
layout: home

hero:
  name: "EMeans.jl"
  text: "Mini-batch clustering in a few passes"
  tagline: A Julia port of e-means, a replacement for Lloyd's k-means built on exponential moving averages
  image:
    src: /logo.svg
    alt: EMeans.jl
  actions:
    - theme: brand
      text: Getting started
      link: /generated/tutorials/getting_started
    - theme: alt
      text: Examples
      link: /generated/examples/playground
    - theme: alt
      text: GitHub
      link: https://github.com/ymiftah/EMeans.jl

features:
  - title: About 10x fewer epochs than Lloyd
    details: The e-means paper reports the loss of Lloyd's k-means in about one tenth of the epochs. The Benchmarks page has this package's own measurements.
    link: /benchmarks
  - title: Balanced variant
    details: emeans_balanced gives clusters of nearly equal size, with a learned bias that routes points to centroids.
    link: /balanced
  - title: GPU through KernelAbstractions.jl
    details: One code path for CPU and GPU arrays. The GPU path is tested on the CPU and with JLArrays, not yet on a real GPU.
    link: /gpu
  - title: Clustering.jl-compatible results
    details: Data is a d x n matrix with one point per column, and results work with assignments, counts and nclusters.
    link: /guide
---
```

EMeans.jl is a Julia port of
[e-means](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)
([Bessa et al., 2026](https://arxiv.org/abs/2611.09501)), a mini-batch
replacement for Lloyd's k-means. Each centroid is the ratio of two exponential
moving averages: of the sum, and of the count, of the points it receives. A
few passes over the data are enough, where Lloyd's algorithm needs tens.

The package follows the conventions of
[Clustering.jl](https://github.com/JuliaStats/Clustering.jl): data is a `d×n`
matrix with one point per column, and the result is a `ClusteringResult`. It
runs on CPU arrays and, through
[KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl), on
GPU arrays.

## Benchmarks at a glance

Measured on 4 CPU cores, on three synthetic problems (up to 500,000 points
and 4,096 clusters); the [Benchmarks](benchmarks.md) page has the figures,
the full tables and the setup.

- **Against `Clustering.kmeans`**: `emeans` with its default 5 passes was 25
  to 87 times faster than 25 Lloyd iterations, and reached an error 2 to 4%
  lower.
- **Against the Python reference** (faiss `NumpyEmeans`, same recipe):
  the same error to within 0.5%, in between 0.93 and 1.9 times the speed.

## Installation

The package is not registered yet:

```julia
using Pkg
Pkg.add(url="https://github.com/ymiftah/EMeans.jl")
```

It needs Julia 1.10 or later.

## First steps

```julia
using EMeans

X = rand(Float32, 64, 200_000)        # one point per column
r = emeans(X, 500)                    # 500 clusters, 5 passes over the data

r.centers                             # 64×500 centroids
assignments(r)                        # label of each point, from the last pass
counts(r)                             # points per cluster
labels, distances = assign(r, X)      # nearest final centroid of each point
```

For clusters of nearly equal size:

```julia
r = emeans_balanced(X, 500)
extrema(counts(r))                    # both close to 200_000 / 500
```

The [Guide](@ref) covers the settings, [Balanced clustering](@ref) the
balanced variant and [GPU arrays](@ref) the use of a GPU.

## What is ported

| Reference (faiss `contrib/e_means`) | Here |
|:--|:--|
| `NumpyEmeans`: training, cost-based and mass-based revival, closing mean and handover | [`emeans`](@ref), [`EmeansState`](@ref) |
| Spherical mode | `emeans(...; spherical=true)` |
| `NumpyEmeansBalanced` | [`emeans_balanced`](@ref), [`BalancedEmeansState`](@ref) |
| PyTorch classes | the same functions on GPU arrays |
| Hand-written GPU kernels, multi-GPU, IVF | not ported |

The port follows the reference at faiss commit `0fd8cc8`. Random numbers are
drawn differently, so results agree with the reference statistically, not bit
for bit.
