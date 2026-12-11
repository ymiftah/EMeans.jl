# Benchmarks

Measured on a 4-core CPU (Julia 1.10, 4 threads, `Float32` synthetic Gaussian mixtures). Error is total sum of squared distances (SSE) to the nearest final centroid.

## `emeans` vs `Clustering.kmeans`

`emeans` (5 passes, `:throughput`) against `Clustering.kmeans` (25 Lloyd iterations):

| Dataset (`n`, `d`, `k`) | `emeans` (s) | `Clustering.kmeans` (s) | Speed-up | Error ratio |
|:--|:--|--:|--:|--:|
| `mix-d32` (500k, 32, 256) | 0.99 | 24.61 | 25× | 0.980 |
| `mix-d64` (200k, 64, 1,024) | 1.30 | 113.48 | 87× | 0.976 |
| `mix-d128` (100k, 128, 4,096) | 3.08 | 251.61 | 82× | 0.964 |

## `emeans` vs faiss (Python)

`emeans` (5 passes) against faiss `NumpyEmeans` (5 passes, same recipe) and faiss Lloyd `Kmeans` (25 iterations):

| Dataset | EMeans.jl (s) | faiss `NumpyEmeans` (s) | faiss `Kmeans` (s) | EMeans / faiss error |
|:--|--:|--:|--:|--:|
| `mix-d32` | 0.99 | 1.14 | 1.17 | 0.995 |
| `mix-d64` | 1.30 | 1.38 | 5.79 | 0.999 |
| `mix-d128` | 3.08 | 4.32 | 19.02 | 1.001 |

## Balanced e-means

25 passes with default settings. Size spread is `std(counts) / mean(counts)`:

| Dataset | Method | Time (s) | Error (SSE) | Size spread |
|:--|:--|--:|--:|--:|
| `mix-d32` | `emeans_balanced` | 5.18 | 2.50e7 | 0.004 |
| `mix-d32` | faiss `NumpyEmeansBalanced` | 2.85 | 2.50e7 | 0.006 |
| `mix-d32` | `emeans` (`:quality`, 5 passes) | 1.05 | 2.41e7 | 0.425 |
| `mix-d64` | `emeans_balanced` | 6.57 | 1.50e7 | 0.011 |
| `mix-d64` | faiss `NumpyEmeansBalanced` | 6.62 | 1.50e7 | 0.012 |
| `mix-d64` | `emeans` (`:quality`, 5 passes) | 1.56 | 1.45e7 | 0.404 |

## Reproducing

```bash
julia --project=benchmark -t 4 benchmark/run.jl benchmark/results
python benchmark/reference.py benchmark/results
```
