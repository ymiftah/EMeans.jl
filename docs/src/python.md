# Coming from Python

EMeans.jl is a port of the algorithm of faiss's Python e-means
([`contrib/e_means`](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means),
at commit `0fd8cc8`). This page is for readers who know the Python classes. It
maps their names and arguments to the Julia ones, lists the differences in
behaviour and defaults, and lists the Python features that are **not** ported,
with what to do instead.

In short: the algorithm (scaling-law recipe, EMA update, cost-based and
mass-based revival, closing mean and handover, spherical mode, balanced
e-means, caller-driven loop, `max_points_per_centroid`) is ported. The
hand-written GPU kernels, reduced-precision data formats, multi-GPU training
and IVF assignment are not. Results agree with Python statistically and not
bit for bit, since the random streams differ.

## The same run in both languages

Python:

```python
import numpy as np
from faiss.contrib.e_means import NumpyEmeans

x = np.random.rand(200_000, 64).astype("float32")   # n × d
em = NumpyEmeans(64, 500)                           # d, k; 5 passes by default
centroids, labels = em.train(x)                     # (500, 64), labels from 0
distances, new_labels = em.assign(x_new)
```

Julia:

```@example python
using EMeans, Random

rng = MersenneTwister(0)
X = rand(rng, Float32, 64, 20_000)               # d × n: one point per column
r = emeans(X, 50; rng)                           # k; 5 passes by default
centroids, labels = r.centers, assignments(r)    # 64×50, labels from 1
Xnew = rand(rng, Float32, 64, 1_000)
new_labels, distances = assign(r, Xnew)          # note the order of the outputs
size(centroids), extrema(labels)
```

## Installation

Python: `pip install faiss-cpu` is enough on a CPU with NumPy arrays; PyTorch
for tensors, CUDA-enabled PyTorch (which brings Triton) for GPUs, and
CUTLASS DSL, QuACK and `cuda-python` for the CuTe kernels on H100 and H200
(`cuda-cccl` optionally, for grouping speed). GPU kernels compile on first
use.

Julia: the package is not registered, so
`Pkg.add(url="https://github.com/ymiftah/EMeans.jl")`; it needs Julia 1.10 or
later. GPU use needs only the array package of your GPU (CUDA.jl, AMDGPU.jl,
Metal.jl, oneAPI.jl), which EMeans.jl does not depend on. Nothing compiles at
run time beyond Julia's usual first-call compilation.

## Conventions

| | Python | Julia |
|:--|:--|:--|
| Data | `x` of shape `(n, d)`, one point per row | `X` of size `d×n`, one point per column |
| Centroids | `(k, d)` | `d×k` (`r.centers`); `r.centers'` gives the Python layout |
| Initial centroids | `(k, d)` array or tensor | `d×k` matrix, or indices of `k` columns |
| Labels | `0` to `k-1`; `-1` for a point not trained on | `1` to `k`; `0` for a point not trained on |
| `assign` returns | `(distances, labels)` | `(labels, distances)` |
| Object | one mutable class per run (`train` fills attributes) | `emeans(X, k)` returns an immutable [`EmeansResult`](@ref) |
| Randomness | `seed=1234` | `rng`, any `AbstractRNG` (default `Random.default_rng()`). `MersenneTwister(1234)` fixes a run, but does not give Python's numbers |
| Options | strings (`"quality"`) | symbols (`:quality`) |
| Verbose | `verbose=True` | `display=:iter` (`:final` for a summary) |
| Element type | NumPy converts to FP32; tensors keep FP16/BF16/... for the search | model `Float64` for `Float64` data, `Float32` for everything else; always native precision |
| Dimension | `d` argument | read from `X` |

## Classes and functions

| Python | Julia |
|:--|:--|
| `NumpyEmeans(d, k, ...)`, `Emeans(d, k, ...)` | [`emeans`](@ref)`(X, k; ...)`. One function for CPU and GPU arrays |
| `.train(x, init_centroids=None)` | `emeans(X, k; init=...)` |
| `.assign(x)` | [`assign`](@ref)`(r, X)` |
| `NumpyEmeansBalanced`, `EmeansBalanced` | [`emeans_balanced`](@ref) |
| `.assign(x, biased=False)` | `assign(r, X; biased=false)` |
| `.bias` | `r.bias` |
| caller-driven `begin`, `accumulate`, `update`, `end_epoch`, `finalize` | [`EmeansState`](@ref), [`begin!`](@ref), [`accumulate!`](@ref), [`update!`](@ref), [`end_epoch!`](@ref), [`finalize!`](@ref) |
| balanced `begin`, `step_batch`, `end_epoch`, `finalize` | [`BalancedEmeansState`](@ref), `begin!`, [`step!`](@ref), `end_epoch!`, `finalize!` |
| `step_batch(rows)` | `step!(st, X)` on either state; for `EmeansState` it is `update!(st, accumulate!(st, X))` |
| `_resolve_recipe`, `em.recipe` before `train` | [`Recipe`](@ref)`(n, d, k; ...)`, [`BalancedRecipe`](@ref) |
| `_scheduled_alpha` | [`scheduled_alpha`](@ref) |

The two loop APIs differ in one respect. Python's `begin(global_n, init_centroids)`
is called on an object that already knows `d` and `k`; here `EmeansState(d, k,
n; ...)` is created first (it needs `n`, to resolve the recipe), then
`begin!(st, initial_centers)`.

## Arguments of `Emeans` and `NumpyEmeans`

| Python argument (default) | Julia keyword of `emeans` (default) |
|:--|:--|
| `d`, `k` | `k`; `d` from `X` |
| `nepochs=5` | `nepochs=5` |
| `batch_size=None` | `batch_size=nothing` |
| `alpha0=None` | `alpha0=nothing` |
| `batch_law="auto"` | `batch_law=:auto` |
| `seed=1234` | `rng=Random.default_rng()` |
| `verbose=False` | `display=:none` (`True` is `:iter`) |
| `assignment_chunk_size=None` | `chunk_size=nothing` |
| `centroid_chunk_size=4096` | no keyword: a constant of 4096 on the CPU |
| `assignment_backend="auto"` | none: the array type selects the backend |
| `capture_assignments=True` | `capture_assignments=true` |
| `spherical=False` | `spherical=false` |
| `unused_threshold=None` | `revival=:cost` |
| `unused_threshold=0.1` (a number) | `revival=0.1` |
| `unused_threshold=0` | `revival=:none` (or `0`) |
| `max_points_per_centroid=None` | `max_points_per_centroid=nothing` |
| `closing_handover=True` | `closing_handover=true` |
| `quantizer=...` (`QuantizedEmeans`) | not ported |
| `train(x, init_centroids)` | `init=` a `d×k` matrix, indices, or a Clustering.jl seeding (`:rand`, `:kmpp`, `:kmcen`) |

### Arguments of the balanced classes

| Python argument (default) | Julia keyword of `emeans_balanced` (default) |
|:--|:--|
| `nepochs=25` | `nepochs=25` (a whole number) |
| `batch_law="quality"` | `batch_law=:quality` (`:auto` also means `:quality`) |
| `u=0.02` | `u=0.02` |
| `polish_epochs=None` (`round(0.4 nepochs)`) | `polish_epochs=nothing` |
| `polish_u_cap=0.02` | `polish_u_cap=0.02` (`nothing` for none) |
| `lower_factor=1.0`, `upper_factor=1.0` | same |
| `cap_mode="rounds"` or `None` | `cap=true` or `false` |
| `cap_factor=2.0`, `cap_rounds=2`, `cap_anneal=True` | `cap_factor=2.0`, `cap_rounds=2`, `cap_anneal=true` |
| `cap_phase="both"` | `cap_phase=:both` |
| `inplace_quantile=0.5` | `inplace_quantile=0.5` |
| `donor_rule="proportional"` | `donor_rule=:proportional` |
| `unused_threshold=0.1` | `unused_threshold=0.1` |
| `split_eps=1e-4` | `split_eps=1e-4` |
| `alpha_min_factor=0.0` | `alpha_min_factor=0.0` |
| `cuda_graphs=True` | not ported |
| `spherical` (refused) | not accepted (refused) |

## Results and attributes

| Python | Julia |
|:--|:--|
| `em.centroids` | `r.centers` (`d×k`) |
| `em.assignments` | `assignments(r)` (also `r.assignments`) |
| `em.obj` | `r.objective` |
| `em.iteration_stats` | `r.stats` ([`EpochStats`](@ref), [`BalancedEpochStats`](@ref)) |
| `em.n_splits` | `r.nsplits` (balanced: also `r.ninplace`) |
| `em.recipe["batch_size"]`, `["alpha0"]`, `["steps_per_pass"]`, `["epoch_rows"]`, `["epoch_steps"]`, `["total_steps"]`, `["nepochs"]`, `["batch_law"]`, `["alpha_min_factor"]` | the fields of `r.recipe` with the same names ([`Recipe`](@ref)); `batch_law` is `nothing` when a `batch_size` was given |
| `em.recipe["alpha0_source"]` | `r.recipe.alpha0_given` |
| balanced `recipe["epoch_rows"]`, `["epoch_steps"]` | `pass_rows` and `steps_per_pass` of [`BalancedRecipe`](@ref) (every pass is the same) |
| `em.recipe["assignment_backend"]`, `["seed"]`, `["tail_policy"]`, `["init_usage"]`, `["check_unused_every"]`, `["batch_law_reason"]`, `["closing_handover"]`, ... | no counterpart: kernels are not selectable, and the constants are those of [How it works](@ref) |
| `em.closing_handover_stats` | none |
| `em.current_centroids()` | the field `st.centers` of a state during a caller-driven loop (internal; spherical positions are stored unnormalised) |
| (none) | `counts(r)`, `wcounts(r)`, `nclusters(r)`, `KmeansResult(r, X)` from Clustering.jl |
| balanced `em.cap_stats`-like counters | `r.cap_stats` ([`CapStats`](@ref)) |

## Differences in behaviour

- **Revival by mass at low dimension.** In the Python classes with
  mass-based revival by default, `unused_threshold=None` turns revival off for
  `d ≤ 2`. Here `revival=τ` is used as given in every dimension. Cost-based
  revival (`revival=:cost`) is the default for `k > 1`, as in Python.
- **Float64.** Python narrows NumPy input to FP32; here `Float64` data gives a
  `Float64` model.
- **GPU data checks.** Python does not check GPU data for NaN or infinity.
  Here the assignment step raises an error for a point with no nearest centroid.
- **CPU search.** Python uses `faiss.knn` for NumPy arrays; here a BLAS
  matrix product per chunk, followed by a threaded minimum search. Equal
  distances go to the lowest label.
- **Threads.** Python: `faiss.omp_set_num_threads` and `torch.set_num_threads`.
  Julia: `julia -t N` and `LinearAlgebra.BLAS.set_num_threads`.
- **Memory of labels.** 8 bytes per point (`Vector{Int}`), as in Python's
  8 bytes; the handover keeps 4 more per point during training.
- **Device of the model.** Python's GPU data is a PyTorch tensor and the
  model lives on the device of the starting centroids. Here the model lives on
  the backend of `X` or, for a caller-driven loop, of the `backend` keyword.
- **The wording of printed reports** differs.

## Not ported

Everything in this table is in the Python implementation and absent from this
package. A search of `src/` finds no quantization, distributed, sharding, IVF
or kernel-selection code, and `docs/PLAN.md` lists these as non-goals or as
evaluated and not kept.

| Python feature | Why / status | What to use instead |
|:--|:--|:--|
| Triton and CuTe kernels (`assignment_backend="triton"`, `"cute"`, `"native"`, backend dispatch by GPU model: H100/H200, B200, B300, A100, ...) | NVIDIA-specific performance work, outside the algorithm. | A GPU array through KernelAbstractions.jl (one matrix product plus a minimum-search kernel): [GPU arrays](@ref). Not validated on real GPUs. |
| Fused assignment kernel (distance and arg-min in one pass) | A fused kernel was tried on the CPU backend and was slower, so it was not kept (see `docs/PLAN.md`, "M8 outcome"). It could still pay on a device; this needs a GPU to decide. | The product plus search path. |
| Reduced-precision data: BF16 default conversion of FP32 data on GPU, FP16, FP8 (E4M3), INT8, UINT8; `QuantizedEmeans`, `CastQuantizer` (with `center=True`), `Fp8Quantizer`, `Int8Quantizer`, `.validate` | Needs hardware matrix products in small formats. A `Float16` product was tried on the CPU and was 14 to 150 times slower than BLAS, so it was not kept (see `docs/PLAN.md`). | Native precision (`Float32`, or `Float64` for `Float64` data). Python's `quantizer=None`. |
| CUDA graphs (`cuda_graphs`) | GPU kernel launch optimisation of the balanced class. | none |
| `DistributedEmeans`, `DistributedNumpyEmeans`, `DistributedEmeansBalanced`, `DistributedNumpyEmeansBalanced` (`torchrun`, `torch.distributed`, NCCL or Gloo) | Multi-process training is outside this package. | Train on one device. For data too big for it, the caller-driven loop ([Guide](@ref)). |
| `EmeansShardedCentroids` (centroids sharded across GPUs, for `k` too large for one GPU) | As above. | None: centroids must fit on one device. |
| `final_closing_mean(batches, assignments=codes)` and the three closing routes of the sharded class (cost finalisation, saved-label mode, fresh scan) | Belongs to the sharded class. | The single-device [closing](@ref "Closing") and its handover are ported. A caller-driven loop on one device takes the means of what it saw after each centroid's last revival. |
| `EmeansShardedCentroidsIVF`, `IndexIVFFlat`, `ivf_fine` and its CuTe and Triton kernels: approximate assignment through an inverted-file index, for very many centroids | Not ported. Assignment here is always exhaustive and exact. See below. | An exhaustive search; for more than about a million centroids, the Python implementation. |
| Overlapped loading with pinned buffers and a CUDA stream (`ssd_streaming.py`) | A property of the demo, not of the model. | Load batches in a task of your own. |
| `centroid_chunk_size` as a keyword | A constant (4096) here. | none |
| The Python tests and demos (`demos/demo_e_means*.py`, DINO10B demos, reproduction scripts in `benchs/e_means`) | They need the Python package, datasets and GPUs. | `Pkg.test("EMeans")` runs the Julia tests, whose test cases follow those of the Python tests; `benchmark/run.jl` is the Julia benchmark ([Benchmarks](@ref)). |
| Browser playgrounds ([e-means](https://e-means.github.io/playground.html), [balanced](https://e-means.github.io/balanced-playground.html)) | A web demo. | They explain the method in two dimensions and remain valid for it. |

Also absent in both languages: sample weights, spherical balanced e-means, and
fractional passes for balanced e-means.

## What the Python GPU path covers

For reference, so that you can tell what you do not get. Python selects the
assignment kernels from the GPU model and the data's type: CuTe on H100 and
H200 for BF16 data (and FP32 data, converted to BF16 by default), Triton on
other recent NVIDIA GPUs (A100 and newer; FP8 on H100, B200 and B300; INT8 on
A100, H100 and B200, with `d ≤ 43,919`), and a slower PyTorch fallback that
does not fuse the distance with the selection and serves native FP32 on any
CUDA GPU, including V100 and T4 and, through PyTorch, AMD GPUs. `float64` data
is refused. Batch sums are deterministic on one reduction path (FP32 or BF16,
`d ≤ 4096`, with `d ≥ 128` or SM90); `torch.use_deterministic_algorithms`
covers the others.

Python's reduced-precision rules, for readers who move data between the two:
BF16 keeps FP32's range and only rounds; FP16 turns values of 65,520 and above
into infinity silently (`CastQuantizer(d, torch.float16).validate(x)` checks);
FP8 and INT8 are calibrated on a sample, with a shift per dimension and one
power-of-two scale, and clamp values beyond it (448 for FP8). Centering
(`CastQuantizer(d, dtype, center=True)`) subtracts the data mean before
rounding, helps for vectors far from the origin, and is not available in
spherical mode. In dimension 2 or 3 FP32 is the safer choice. Centroids, running
sums and returned distances stay FP32 in every case, and on a CPU everything is
FP32. None of this applies here, where everything is in the model's precision.

## Several GPUs in Python

For reference, since it is not ported. `DistributedEmeans` copies the
centroids on every GPU and splits each batch, adding the per-cluster sums
across GPUs; you write the batch loop, there is no `train`, and it works on
CPUs too. `EmeansShardedCentroids` gives each GPU a slice of the centroids and
sends the whole batch to every GPU, which scores it against its slice; it has
`train(x_local)`, needs GPUs, `k` divisible by the number of GPUs and the same
number of rows on each, and its GPUs hold `batch_size * d * bytes` for the
gathered batch. Both need the batch and the rows of each pass divisible by the
number of GPUs; since batch sizes are powers of two, use 2, 4 or 8 GPUs. Each
GPU runs one copy of the program under `torchrun`, with a `torch.distributed`
group, and loads its own rows. The balanced variants have distributed classes
too, with the capacity cap computed over the whole batch, no distributed
`train` and no CUDA graphs.

## The IVF page

The Python `ivf_flat.md` documents an optional approximate assignment engine
for `EmeansShardedCentroidsIVF`: coarse routing to `nprobe` of `nlist` lists
(`coarse_niter`, `search_workspace_bytes`), then a fine search inside the
probed lists, with recipe additions `index_factory`, `nprobe`, `fine_dtype` and
`coarse_query_chunk`. It describes an `IndexIVFFlat(coarse_centroids,
nprobe, query_chunk)` with `add`, `search_1nn` and `search_2nn` and the
mutable policies `implem` (1 to 5, default 4), `dtype` (`"fp16"` default or
`"bf16"`) and `lowp_scope` (`"all"` or `"fine"`), their compatibility and
rebuild rules, FP32 accumulation in 16-wide steps, lowest-ID tie-breaking,
INT32 IDs, `(+inf, -1)` for a missing result, approximate removal costs for
revival and Oja donor gains, the memory of the search and of the revival
tables, and the CuTe (SM90, BF16) and Triton kernels. Spherical mode and
quantizers are refused there.

None of this exists in EMeans.jl: there is no IVF index, no approximate
assignment, and therefore none of its parameters, precision policies or
kernels. Every assignment is exact, over all `k` centroids, with a result
independent of chunking. The Python page presents the IVF engine as paying
off with very many centroids, typically above ``10^6``, spread over several
GPUs; `docs/PLAN.md` lists IVF assignment as a non-goal of this package. What
you can train here is bounded by the cost of one `k`-by-batch matrix product
per batch and by the memory of one device.
