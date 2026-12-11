```@raw html
---
layout: home

hero:
  name: "EMeans.jl"
  text: "Outperforming k-means in one-tenth the epochs"
  tagline: Mini-batch k-means based on exponential moving averages, with automatic scaling laws and balanced clustering.
  image:
    src: /logo.svg
    alt: EMeans.jl
  actions:
    - theme: brand
      text: Guide
      link: /guide
    - theme: alt
      text: Balanced e-means
      link: /balanced
    - theme: alt
      text: API Reference
      link: /api
    - theme: alt
      text: GitHub
      link: https://github.com/ymiftah/EMeans.jl

features:
  - title: ~10x fewer epochs
    details: Reaches or beats Lloyd's k-means loss in about one-tenth the epochs, with batch size and step size chosen automatically.
    link: /guide
  - title: Balanced clustering
    details: emeans_balanced produces clusters of nearly equal size via dual gradient descent.
    link: /balanced
  - title: CPU and GPU arrays
    details: Runs on standard Julia arrays and GPU arrays (CUDA.jl, AMDGPU.jl, Metal.jl, oneAPI.jl) through KernelAbstractions.jl.
    link: /guide#On-GPU
  - title: Clustering.jl compatible
    details: Uses d x n column-major data and returns a ClusteringResult supporting assignments, counts, and nclusters.
    link: /api
---
```

## What e-means is

EMeans.jl implements **e-means** ([Bessa et al., 2026](https://arxiv.org/abs/2611.09501)), a mini-batch replacement for Lloyd's k-means based on exponential moving averages. Batch size and learning rate are chosen automatically from scaling laws, so `nepochs` is normally the only setting you need to choose.

Try the interactive browser demos: [e-means playground](https://e-means.github.io/playground.html) · [balanced e-means playground](https://e-means.github.io/balanced-playground.html).

## Installation

Requires Julia 1.10 or later:

```julia
using Pkg
Pkg.add(url="https://github.com/ymiftah/EMeans.jl")
```

## Quick start

Points are the **columns** of a `d×n` matrix (matching [Clustering.jl](https://github.com/JuliaStats/Clustering.jl)):

```@example quickstart
using EMeans

X = rand(Float32, 64, 50_000)         # 50,000 points of dimension 64
r = emeans(X, 200)                    # 200 clusters, 5 passes by default

r.centers                             # 64×200 centroids
assignments(r)                        # 1-based cluster label per point (from the last pass)
counts(r)                             # points per cluster

Xnew = rand(Float32, 64, 1_000)
labels, distances = assign(r, Xnew)   # nearest final centroid and squared distance
size(r.centers), extrema(labels)
```

On a GPU, pass a GPU array — the centroids stay on the device:

```julia
using CUDA, EMeans

Xg = CUDA.rand(Float32, 64, 200_000)
r = emeans(Xg, 1024)
r.centers                             # CuArray
```

For clusters of nearly equal size, use [`emeans_balanced`](@ref):

```julia
r = emeans_balanced(X, 200)           # 25 passes by default
extrema(counts(r))
```

## Citing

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
