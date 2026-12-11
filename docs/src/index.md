# EMeans.jl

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
