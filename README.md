# EMeans.jl

[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://ymiftah.github.io/EMeans.jl/dev/)
[![CI](https://github.com/ymiftah/EMeans.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/ymiftah/EMeans.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Aqua](https://github.com/ymiftah/EMeans.jl/actions/workflows/Aqua.yml/badge.svg?branch=main)](https://github.com/ymiftah/EMeans.jl/actions/workflows/Aqua.yml?query=branch%3Amain)
[![JET](https://github.com/ymiftah/EMeans.jl/actions/workflows/JET.yml/badge.svg?branch=main)](https://github.com/ymiftah/EMeans.jl/actions/workflows/JET.yml?query=branch%3Amain)
[![Code Style: Runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl)

A Julia implementation of [e-means](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)
([paper](https://arxiv.org/abs/2611.09501)), a mini-batch replacement for
Lloyd's k-means based on exponential moving averages.

## Installation

Requires Julia 1.10 or later:

```julia
using Pkg
Pkg.add(url="https://github.com/ymiftah/EMeans.jl")
```

## Quick start

```julia
using EMeans

X = rand(Float32, 64, 200_000)        # one point per column
r = emeans(X, 500)                    # 500 clusters, 5 passes by default
r.centers                             # 64×500 centroids
assignments(r)                        # 1-based label per point (from the last pass)
labels, distances = assign(r, X)      # nearest final centroid
```

On a GPU, pass a GPU array — centroids stay on the device:

```julia
using CUDA, EMeans
r = emeans(CUDA.rand(Float32, 64, 200_000), 500)
```

For clusters of nearly equal size, use `emeans_balanced`:

```julia
r = emeans_balanced(X, 500)           # 25 passes by default
extrema(counts(r))
labels, distances = assign(r, X)      # routed with learned biases
```

## Documentation

Full documentation is available at <https://ymiftah.github.io/EMeans.jl/dev/>.

## Citation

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

## License

MIT.
