# EMeans.jl

A Julia port of [e-means](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)
([paper](https://arxiv.org/abs/2611.09501)), a mini-batch replacement for
Lloyd's k-means based on exponential moving averages.

**Status: early development.** Only the training recipe (M0) is implemented. See
[`docs/PLAN.md`](docs/PLAN.md) for the implementation plan.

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
