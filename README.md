# EMeans.jl

[![CI](https://github.com/ymiftah/EMeans.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/ymiftah/EMeans.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Aqua](https://github.com/ymiftah/EMeans.jl/actions/workflows/Aqua.yml/badge.svg?branch=main)](https://github.com/ymiftah/EMeans.jl/actions/workflows/Aqua.yml?query=branch%3Amain)
[![JET](https://github.com/ymiftah/EMeans.jl/actions/workflows/JET.yml/badge.svg?branch=main)](https://github.com/ymiftah/EMeans.jl/actions/workflows/JET.yml?query=branch%3Amain)
[![Code Style: Blue](https://img.shields.io/badge/code%20style-blue-4495d1.svg)](https://github.com/JuliaDiff/BlueStyle)

A Julia port of [e-means](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)
([paper](https://arxiv.org/abs/2611.09501)), a mini-batch replacement for
Lloyd's k-means based on exponential moving averages.

**Status: early development.** Milestones M0–M7 of
[`docs/PLAN.md`](docs/PLAN.md) are done: training, assignment, cost-based and
mass-based cluster revival, spherical mode, balanced e-means, the
caller-driven batch loop, a KernelAbstractions.jl path for GPU arrays,
documentation and benchmarks. The GPU path is tested on the CPU and with
JLArrays only; it has not been run on a real GPU yet. The package is not
registered.

Install with `Pkg.add(url="https://github.com/ymiftah/EMeans.jl")`.

```julia
using EMeans

X = rand(Float32, 64, 200_000)        # one point per column
r = emeans(X, 500)                    # 5 passes by default
r.centers                             # 64×500
assignments(r)                        # label of each point, from the last pass
labels, distances = assign(r, X)      # nearest final centroid
```

On a GPU, pass a GPU array; the model and the centroids stay on the device:

```julia
using CUDA
r = emeans(CuArray(X), 500)
r.centers                             # a CuArray
```

For clusters of nearly equal size, use balanced e-means:

```julia
r = emeans_balanced(X, 500)           # 25 passes by default
extrema(counts(r))                    # both close to 200_000 / 500
labels, distances = assign(r, X)      # routed with the learned bias
```

Goals:

- an API close to [Clustering.jl](https://github.com/JuliaStats/Clustering.jl)
  (`emeans(X, k)` returning a `ClusteringResult`);
- one code path for CPU and GPU arrays through
  [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl).

## Documentation and benchmarks

The documentation is under [`docs/src`](docs/src); build it with

```
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

[`docs/src/benchmarks.md`](docs/src/benchmarks.md) compares EMeans.jl with
`Clustering.kmeans` and with the faiss reference on a 4-core CPU. On its three
synthetic problems, 5 passes of e-means reach a lower error than 25 iterations
of Lloyd's algorithm, in 1 to 3 seconds.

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

MIT. Portions are ported from the MIT-licensed faiss reference implementation.
