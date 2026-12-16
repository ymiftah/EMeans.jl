```@raw html
---
layout: home

hero:
  name: "EMeans.jl"
  text: "Outperforming k-means in one-tenth the epochs"
  tagline: Julia port of e-means with CPU/GPU support and optional Clustering.jl integration.
  image:
    src: /logo.svg
    alt: EMeans.jl
  actions:
    - theme: brand
      text: Usage & Examples
      link: /guide
    - theme: alt
      text: Julia Specifics
      link: /julia
    - theme: alt
      text: API Reference
      link: /api
    - theme: alt
      text: GitHub
      link: https://github.com/ymiftah/EMeans.jl

features:
  - title: Usage & Examples
    details: Standard, spherical, balanced, IVF-Flat, and streaming examples in Julia.
    link: /guide
  - title: Julia Specifics
    details: Column-major layout, optional Clustering.jl interop, GPU arrays via KernelAbstractions.jl, and precision notes.
    link: /julia
  - title: Benchmarks
    details: CPU and CUDA timings against Clustering.jl and faiss.
    link: /benchmarks
  - title: API Reference
    details: Complete docstrings for all exported functions, types, and caller-driven training state.
    link: /api
---
```

## About

EMeans.jl is a Julia port of [e-means](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means) ([Bessa et al., 2026](https://arxiv.org/abs/2611.09501)).

For the algorithm, scaling laws, and methodological details, refer to the official Python reference implementation in [faiss (`contrib/e_means`)](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means), the [paper](https://arxiv.org/abs/2611.09501), and the interactive playgrounds ([e-means](https://e-means.github.io/playground.html) · [balanced e-means](https://e-means.github.io/balanced-playground.html)).

## Installation

Requires Julia 1.10 or later:

```julia
using Pkg
Pkg.add(url="https://github.com/ymiftah/EMeans.jl")
```

## Quick start

```@example quickstart
using EMeans

X = rand(Float32, 64, 50_000)         # d × n (one point per column)
r = emeans(X, 200)                    # 200 clusters, 5 passes by default

labels, distances = assign(r, X)      # nearest final centroid
size(r.centers), extrema(labels)
```

## Citing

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
