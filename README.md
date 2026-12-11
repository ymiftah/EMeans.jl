# EMeans.jl

A Julia port of [e-means](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)
([paper](https://arxiv.org/abs/2611.09501)), a mini-batch replacement for
Lloyd's k-means based on exponential moving averages.

**Status: early development.** The CPU core works (milestone M1 of
[`docs/PLAN.md`](docs/PLAN.md)): training, assignment, mass-based cluster
revival and the caller-driven batch loop. Cost-based revival (the reference's
default), GPU support, spherical and balanced modes are not implemented yet.

```julia
using EMeans

X = rand(Float32, 64, 200_000)        # one point per column
r = emeans(X, 500)                    # 5 passes by default
r.centers                             # 64×500
assignments(r)                        # label of each point, from the last pass
labels, distances = assign(r, X)      # nearest final centroid
```

Goals:

- an API close to [Clustering.jl](https://github.com/JuliaStats/Clustering.jl)
  (`emeans(X, k)` returning a `ClusteringResult`);
- one code path for CPU and GPU arrays through
  [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl).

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
