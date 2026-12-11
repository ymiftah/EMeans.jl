# Benchmarks

These numbers come from `benchmark/run.jl` and `benchmark/reference.py` in the
repository, run once on one machine. They show orders of magnitude, not
precise ratios.

## Setup

- Machine: a cloud virtual machine with 4 virtual cores (Intel Xeon, 2.3 GHz)
  and 15 GB of memory, shared with other tenants. Repeated timings on it vary
  by up to about 30%. No GPU.
- Julia 1.10.10 with 4 threads and 4 OpenBLAS threads; EMeans.jl at the
  commit of this page; Clustering.jl 0.15.
- Python: `faiss-cpu` 1.16.1 with 4 OpenMP threads.
- Data: mixtures of Gaussians with unit covariance, with component weights
  proportional to the cube of a uniform number, generated with a fixed seed.
- Every Julia method starts from the same `k` random points. The reference
  e-means is run with the batch size and initial step that EMeans.jl
  resolved, because the released `faiss-cpu` has older constants for the two
  laws than the source this port follows. It draws its own initial points.
- Error is the sum of squared distances of all points to their nearest final
  centroid. The relative error is against `Clustering.kmeans` with 25
  iterations.
- e-means timings are the best of 2 runs, after compilation. The k-means
  timings are single runs. `Clustering.kmeans` runs with `tol=0`, so that it
  performs the stated number of iterations.

## Results

### `mix-d64`: n = 200,000, d = 64, k = 1,024

| Method | Passes | Time (s) | Error (SSE) | Relative error |
|:--|--:|--:|--:|--:|
| `emeans`, `:throughput` | 5 | 0.94 | 1.4510e+07 | 0.9758 |
| `emeans`, `:throughput` | 10 | 1.58 | 1.4509e+07 | 0.9758 |
| `emeans`, `:quality` | 5 | 0.97 | 1.4506e+07 | 0.9756 |
| `emeans`, `:quality` | 10 | 2.14 | 1.4497e+07 | 0.9750 |
| `Clustering.kmeans` | 10 | 15.12 | 1.5027e+07 | 1.0106 |
| `Clustering.kmeans` | 25 | 121.88 | 1.4869e+07 | 1.0000 |
| faiss `NumpyEmeans`, throughput | 5 | 1.47 | 1.4518e+07 | 0.9764 |
| faiss `NumpyEmeans`, throughput | 10 | 2.87 | 1.4511e+07 | 0.9759 |
| faiss `NumpyEmeans`, quality | 5 | 1.76 | 1.4515e+07 | 0.9762 |
| faiss `NumpyEmeans`, quality | 10 | 2.99 | 1.4497e+07 | 0.9749 |
| faiss `Kmeans` | 10 | 2.41 | 1.4994e+07 | 1.0084 |
| faiss `Kmeans` | 25 | 5.90 | 1.4867e+07 | 0.9998 |

### `mix-d32`: n = 500,000, d = 32, k = 256

| Method | Passes | Time (s) | Error (SSE) | Relative error |
|:--|--:|--:|--:|--:|
| `emeans`, `:throughput` | 5 | 0.98 | 2.4303e+07 | 0.9800 |
| `emeans`, `:throughput` | 10 | 2.08 | 2.4369e+07 | 0.9826 |
| `emeans`, `:quality` | 5 | 0.87 | 2.4123e+07 | 0.9727 |
| `emeans`, `:quality` | 10 | 2.07 | 2.4062e+07 | 0.9703 |
| `Clustering.kmeans` | 10 | 10.30 | 2.5007e+07 | 1.0084 |
| `Clustering.kmeans` | 25 | 25.44 | 2.4799e+07 | 1.0000 |
| faiss `NumpyEmeans`, throughput | 5 | 1.20 | 2.4426e+07 | 0.9849 |
| faiss `NumpyEmeans`, throughput | 10 | 2.43 | 2.4360e+07 | 0.9823 |
| faiss `NumpyEmeans`, quality | 5 | 1.35 | 2.4160e+07 | 0.9742 |
| faiss `NumpyEmeans`, quality | 10 | 2.50 | 2.4185e+07 | 0.9752 |
| faiss `Kmeans` | 10 | 0.46 | 2.5203e+07 | 1.0163 |
| faiss `Kmeans` | 25 | 1.21 | 2.4926e+07 | 1.0051 |

### `mix-d128`: n = 100,000, d = 128, k = 4,096

| Method | Passes | Time (s) | Error (SSE) | Relative error |
|:--|--:|--:|--:|--:|
| `emeans`, `:throughput` | 5 | 2.15 | 1.3149e+07 | 0.9636 |
| `emeans`, `:throughput` | 10 | 5.19 | 1.2970e+07 | 0.9504 |
| `emeans`, `:quality` | 5 | 3.34 | 1.3301e+07 | 0.9747 |
| `emeans`, `:quality` | 10 | 5.70 | 1.3075e+07 | 0.9581 |
| `Clustering.kmeans` | 10 | 177.81 | 1.3802e+07 | 1.0114 |
| `Clustering.kmeans` | 25 | 365.70 | 1.3646e+07 | 1.0000 |
| faiss `NumpyEmeans`, throughput | 5 | 4.49 | 1.3142e+07 | 0.9630 |
| faiss `NumpyEmeans`, throughput | 10 | 8.64 | 1.2974e+07 | 0.9508 |
| faiss `NumpyEmeans`, quality | 5 | 5.21 | 1.3279e+07 | 0.9731 |
| faiss `NumpyEmeans`, quality | 10 | 9.49 | 1.3080e+07 | 0.9585 |
| faiss `Kmeans` | 10 | 7.87 | 1.3800e+07 | 1.0113 |
| faiss `Kmeans` | 25 | 19.35 | 1.3650e+07 | 1.0003 |


## Balanced e-means

25 passes with the default settings. The error is that of the biased routing,
and the size spread is the standard deviation of the cluster sizes over their
mean.

| Dataset | Implementation | Time (s) | Error (SSE) | Size spread |
|:--|:--|--:|--:|--:|
| `mix-d64` | `emeans_balanced` | 6.94 | 1.4998e+07 | 0.0113 |
| `mix-d64` | faiss `NumpyEmeansBalanced` | 6.82 | 1.4989e+07 | 0.0119 |
| `mix-d64` | `emeans`, `:quality`, 5 passes (not balanced) | 0.97 | 1.4506e+07 | 0.4041 |
| `mix-d32` | `emeans_balanced` | 4.12 | 2.5037e+07 | 0.0041 |
| `mix-d32` | faiss `NumpyEmeansBalanced` | 3.23 | 2.4984e+07 | 0.0056 |
| `mix-d32` | `emeans`, `:quality`, 5 passes (not balanced) | 0.87 | 2.4123e+07 | 0.4246 |

## Reading the results

- On these three problems, e-means with 5 passes reaches a lower error than
  Lloyd's algorithm with 25 iterations, in either implementation of Lloyd's
  algorithm.
- EMeans.jl and the reference e-means reach the same error to within 0.5%,
  and take similar times.
- Against `Clustering.kmeans`, e-means with 5 passes is 10 to 170 times
  faster here. Most of that gap is the implementation, not the algorithm:
  faiss's `Kmeans` runs the same Lloyd iterations 10 to 20 times faster than
  `Clustering.kmeans`, and against it e-means with 5 passes is between 1.4
  times slower (`mix-d32`) and 9 times faster (`mix-d128`) than 25
  iterations.
- The `:quality` law gave a lower error than `:throughput` on `mix-d32` and
  `mix-d64` and a higher one on `mix-d128`, where it leaves fewer than one
  point per cluster in a batch. The default `:auto` law uses `:throughput`
  for these dimensions.
- Balanced clustering brings the size spread from about 0.4 to about 0.01,
  for an error 3 to 4% higher than unbalanced e-means.

## Performance notes

- Most of the time goes to one matrix product per batch, in BLAS. Julia sets
  the number of BLAS threads to half of the cores on some machines; on this
  one, `LinearAlgebra.BLAS.set_num_threads(Threads.nthreads())` made that
  product about 1.8 times faster.
- Start Julia with several threads (`julia -t auto`): the nearest-centroid
  search and the cluster sums use Julia threads.

## Reproducing

```
julia --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=benchmark -t 4 benchmark/run.jl results
pip install faiss-cpu
python benchmark/reference.py results
```
