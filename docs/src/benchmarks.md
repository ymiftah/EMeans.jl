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

## GPU (CUDA)

Measured on an AMD Ryzen 9 5900HS (8 threads) vs. NVIDIA GeForce RTX 3060 Laptop GPU (`Float32`, Julia 1.13, `CUDA.jl` 6.6):

| Dataset | Method | CPU (s) | CUDA (s) | Speed-up |
|:--|:--|--:|--:|--:|
| `mix-d32` (500k, 32, 256) | `emeans` (`:throughput`, 5 passes) | 0.907 | 0.084 | 10.8× |
| `mix-d32` | `emeans` (`:quality`, 5 passes) | 0.497 | 0.170 | 2.9× |
| `mix-d32` | `emeans_balanced` (25 passes) | 3.521 | 0.522 | 6.7× |
| `mix-d32` | `assign` | 0.160 | 0.006 | 26.7× |
| `mix-d64` (200k, 64, 1,024) | `emeans` (`:throughput`, 5 passes) | 1.516 | 0.075 | 20.2× |
| `mix-d64` | `emeans` (`:quality`, 5 passes) | 0.764 | 0.235 | 3.3× |
| `mix-d64` | `emeans_balanced` (25 passes) | 4.804 | 0.621 | 7.7× |
| `mix-d64` | `assign` | 0.235 | 0.009 | 26.1× |
| `mix-d128` (100k, 128, 4,096) | `emeans` (`:throughput`, 5 passes) | 3.049 | 0.195 | 15.6× |
| `mix-d128` | `emeans` (`:quality`, 5 passes) | 2.799 | 0.583 | 4.8× |
| `mix-d128` | `emeans_balanced` (25 passes) | 14.561 | 1.672 | 8.7× |
| `mix-d128` | `assign` | 0.574 | 0.024 | 23.9× |

## Reproducing

```bash
julia --project=benchmark -t 4 benchmark/run.jl benchmark/results
python benchmark/reference.py benchmark/results
julia --project=benchmark/gpu -t 8 benchmark/gpu/run.jl benchmark/results CUDA
```
