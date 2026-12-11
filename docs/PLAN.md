# EMeans.jl implementation plan

This document plans a Julia port of e-means, the mini-batch k-means replacement
published by Meta FAIR ([paper](https://arxiv.org/abs/2611.09501)) and shipped
in faiss under
[`contrib/e_means`](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means).

All file names and constants below refer to the reference at faiss commit
`0fd8cc808e9005b84e04b0ec788a19386ce0df19`. Section 3 is written so that the
core can be implemented from this document, with the Python as a tiebreaker.

## 1. Goals and non-goals

Goals:

- Port the **algorithm**: scaling-law recipe, EMA centroid update, cluster
  revival, exact closing mean, spherical mode and balanced e-means.
- Offer an API that reads like [Clustering.jl](https://github.com/JuliaStats/Clustering.jl):
  `emeans(X, k)` on a `d×n` matrix, returning a `ClusteringResult`.
- Run the same code on CPU and GPU arrays through
  [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl)
  (KA). The input array type chooses the backend; data is never moved between
  devices implicitly.
- Expose the caller-driven batch loop, for data that does not fit on the
  training device.

Non-goals for the first release:

- The Triton and CuTe kernels, CUDA graph capture, and BF16/FP8/INT8 operand
  formats. These are NVIDIA-specific performance work, not part of the
  algorithm.
- Multi-process training (`DistributedEmeans`), sharded centroids and
  IVF-based assignment.
- Bitwise parity with the Python. The RNG streams differ, so parity is
  statistical (section 8).
- Sample weights. The reference has none.

## 2. Reference map

| Reference file | Lines | Content | Port |
|---|---|---|---|
| `base.py` | 635 | Constants, batch and step laws, epoch rows, cosine schedule, cost-based split selection, batch/epoch lifecycle | M1, M2 |
| `e_means.py` | 890 | `NumpyEmeans`: accumulate, EMA update, mass-based splits, closing mean, closing handover, `train`, `assign` | M1–M3 |
| `faiss/utils/distances.cpp` (`accumulate_cluster_sums`, `accumulate_removal_stats`, `update_removal_axes`) | ~80 | The three CPU helper kernels | M1, M2, M4 |
| `e_means_spherical.py` | 43 | Overflow-safe row normalisation | M5 |
| `e_means_balanced_numpy.py`, `balanced_recipe.py` | 1083 | `NumpyEmeansBalanced`: bias dual step, capacity cap, polish epochs | M6 |
| `e_means_torch.py`, `torch_backend.py` | 2491 | Tensor version of the same algorithm; consulted for GPU structure only | M4 (design input) |
| `quantizer*.py`, `e_means_quantized.py` | 1481 | Operand precision conversion | M8 (Float16 only) |
| `triton_assignment.py`, `cute*.py`, `balanced_triton.py`, `e_means_grouping.py` | ~7700 | Hand-written GPU kernels | Not ported |
| `e_means_distributed.py`, `sharded_centroids*.py`, `ivf_*.py`, `balanced_distributed.py` | ~2900 | Multi-GPU and IVF | Not ported |

## 3. Algorithm specification

Notation: `n` points of dimension `d`, `k` clusters, `T = nepochs` passes,
`B` batch size, `α` step size. State per cluster `j`: mass `N_j` and position
`c_j` (equal to `S_j / N_j` in the paper's sum-and-count form).

### 3.1 Recipe

Resolved once, from `(n, d, k, T)` and user overrides, and stored on the result.

- **Batch law.** `B_raw = C · k^-0.023788 · n^1.028066 · T^0.900220` with
  `C = 0.014486` (`:throughput`) or `C = 0.00181075` (`:quality`).
  `:auto` picks `:quality` when `d ≤ 16`, otherwise `:throughput`.
- **Rounding.** Round `B_raw` to the nearest power of two in ratio terms
  (`low` if `v/low < high/v`, else `high`; values `≤ 1` give 1).
- **Cap.** `:throughput` caps at `round_pow2(n/2)`; `:quality` caps at `n ÷ 2`.
  Then clamp to `[1, n]`. A user `batch_size` is only clamped to `n`.
- **Step law.** `α₀ = 1.1171 · k^-0.5596 · B^0.9644 · n^-0.4310 · T^-0.1379`,
  clamped to `[1e-4, 1]`. Used unless the user gives `alpha0`.
- **Epoch rows.** `whole = floor(T)`, `rem = round((T − whole)·n)` (ties to
  even). If `whole == 0`: `[rem]`. Otherwise `whole − 1` full passes, then
  `rem` if non-zero, then one full pass. The last pass is always complete
  when `T ≥ 1`, because it feeds the closing mean.
- **Steps.** Each pass has `ceil(rows / B)` steps; the last batch of a pass is
  the remainder. `total_steps` is the sum over passes.
- **Schedule.** At step `s` (0-based), `α = α₀ · (0.1 + 0.9 · ½(1 + cos(π·s/total_steps)))`.
- **Subsampling.** With `max_points_per_centroid = m` and `n > m·k`, train on
  a sorted random subset of `m·k` points; the others get label `0` in Julia
  (the reference uses `-1`; see section 9). The recipe uses the subset size.

### 3.2 Initialisation

- Initial centroids: `k` distinct random points (all of them if `n == k`),
  unless the caller supplies them.
- `N_j = 2^-16` for all `j`.
- Each pass visits a fresh random permutation, truncated to that pass's rows.
  The per-pass seed is derived from the user seed and must not replay the
  initialisation draw.

### 3.3 One step

For a batch, against a fixed snapshot of the centroids:

1. **Assign.** Each point goes to its nearest centroid by squared L2 distance.
   Ties go to the lowest index. Cost-based revival also needs the
   second-nearest distance `d2` and index.
2. **Accumulate.** Batch counts `n_j`, sums `s_j`, and the objective
   `Σ d1` (in Float64).
3. **EMA update.** With `γ = 1 − α`:
   - all clusters: `N_j ← γ·N_j`;
   - clusters with `n_j > 0`: `N_new = N_j + α·n_j`,
     `w = α·n_j / N_new`, `c_j ← c_j + w·(s_j/n_j − c_j)` (set exactly to the
     batch mean when `w == 1`), `N_j ← N_new`.
   - When `α == 1`, the previous mass of touched clusters is ignored. With
     `B = n` this is one Lloyd iteration, which is a test (section 8).
4. **Revival check** every 5 steps, after the update (3.4 or 3.5).

During the last pass, `n_j` and `s_j` are also added to pass totals for the
closing mean (3.6). Every pass keeps pass counts for the imbalance factor
`k·Σ counts² / rows²` and the moving-pass objective.

Accumulation uses the state float type while the batch holds at most `2^24`
points and Float64 above that.

### 3.4 Mass-based revival

Used when the caller passes a numeric `unused_threshold = τ` (`0` disables
revival).

- Dead: `N_j < τ · ΣN / k`. Donors: not dead and `N_j > 0`.
- Number of splits: `min(#dead, #donors)`.
- Donors are sampled without replacement in proportion to `N_j` (Gumbel
  top-k: key `log N_j − log(−log u_j)`, largest keys first). Targets are the
  first dead clusters by index.
- Each split halves the donor's mass, gives the other half to the target, and
  places the two copies as in 3.5 (the axis statistics `U` are tracked in this
  mode too; the removal cost `R` is not, so no second-nearest search).

### 3.5 Cost-based revival (default when `k > 1`)

Extra state per cluster: removal cost `R_j`, axis accumulator `U_j ∈ ℝ^d`, and
unit axis `u_j` (initialised to random unit vectors).

Per batch, for each point `x` assigned to `a`, with `y = x − c_a` (positions
before this step's update) and `p = ⟨y, u_a⟩`:

- `batchU_a += p·y`
- `batchR_a += d2 − d1` (non-finite margins count as 0)

At the update:

- `R_j ← γ·R_j + α·batchR_j` for all `j`.
- `U_j ← γ·U_j + α·batchU_j`. The reference applies the decay lazily through
  one shared scalar, folded back into `U` when it drops below `2^-32`; the
  port may do the same or decay eagerly, as long as results agree.
- For touched clusters, `u_j ← U_j / ‖U_j‖` when the norm is positive. This is
  Oja's rule for the cluster's long axis.

At a revival check:

1. Candidates: `R_j ≤ 0` or `R_j < 0.3 · median(R)`, sorted by `R` ascending
   (stable).
2. Donors: `N_j > 0`, not candidates, sorted by `‖U_j‖` descending (stable).
3. Pair them in order. A pair moves if `R_j ≤ 0` or `(2/π)·‖U_l‖ > R_j`.
   Stop at the first pair that does not; later pairs are dropped.
4. Split donor `l` into target `j`: with `s = sqrt(2‖U_l‖ / (π·N_l))` (mass
   before halving, computed in Float64, `0` if either quantity is zero or
   non-finite), the donor moves to `c_l − s·u_l` and the target to
   `c_l + s·u_l`. If the two copies are identical, nudge the target's first
   coordinate by one ulp.
5. Halve the donor's `N`, `U` and `R`, and copy them and `u` to the target.

### 3.6 Closing

After the last pass, each centroid with points in that pass becomes the exact
mean of those points. A centroid with none keeps its running position.

Cost-based revival can move centroids during the last pass, which leaves stale
labels. Two behaviours exist in the reference:

- **Without handover** (`closing_handover=false`, or labels not captured): at
  a last-pass split, zero the pass sums and counts of both donor and target,
  so each returns the mean of the points assigned after its last split.
- **With handover** (default when labels are captured): record, per target,
  how many last-pass points had been assigned when it moved, plus the list of
  split events. After the pass:
  1. a point assigned to a centroid before that centroid moved takes its
     recorded second-nearest centroid, unless that one also moved after the
     point was assigned; such points are assigned afresh against the current
     centroids;
  2. a donor's other points from before its first later split go to the
     nearer of the two centroids of that split (ties to the lower index);
  3. pass sums and counts are rebuilt for every affected centroid.

The returned labels are the last-pass labels. They are not always each
point's nearest final centroid; `assign` gives those.

### 3.7 Spherical mode

- Positions are stored unnormalised; every use for assignment reads them
  rescaled to unit norm (zero stays zero). Normalise with a max-abs prescale
  to avoid overflow.
- Assignment maximises the inner product. The objective is `Σ (2 − 2·sim)`.
- Closing takes the exact mean, then normalises.
- `assign` returns similarities, where higher is closer.
- Inputs are assumed to be unit-norm and are not checked.

### 3.8 Balanced e-means

One bias `b_j` per cluster; assignment minimises `‖x − c_j‖² − b_j`.

- **Budget.** `nepochs` (default 25, integer only) is split into training
  passes and `polish_epochs` (default `round(0.4·nepochs)`) where centroids
  are frozen and only the bias learns. The recipe is resolved at the training
  passes with the `:quality` law. The centroid schedule floor is 0, not 0.1.
  Every pass has `n ÷ B` full batches; the remainder is dropped, not kept.
- **Bias step.** With batch counts `n_j`, fair share `n̄ = mean(n_j)`, bands
  `lo = lower_factor·n̄`, `hi = upper_factor·n̄`, and rate
  `η = u · D · schedule` (`u = 0.02`; `D` is an EMA, rate 0.1, of the batch's
  mean squared distance; the schedule is a cosine from 1 to 0; the polish uses
  `min(u, polish_u_cap)`):
  `λ_j ← max(λ_j + η·(n_j − hi)/hi, 0)`, `μ_j ← max(μ_j + η·(lo − n_j)/lo, 0)`,
  `b_j = μ_j − λ_j`.
- **Capacity cap.** In each batch no cluster keeps more than
  `ceil(cap_factor·upper_factor / max(schedule, 1e-6) · B / k)` points
  (`cap_factor = 2`), so the cap widens as the bias rate anneals. An over-full cluster keeps
  the points with the largest margin over their second choice; the rest go to
  their second choice. Then `cap_rounds = 2` repair rounds send points that
  landed in a now-over-full cluster to their nearest cluster with room.
- **Revival.** Count-based (`unused_threshold = 0.1`), checked every 5 steps
  during training and applied before the EMA. A dead cluster whose bias is
  below the `inplace_quantile` (median) of live biases is revived in place by
  raising its bias; otherwise by a split with a multiplicative perturbation
  `split_eps = 1e-4`. Donors are drawn in proportion to usage, or largest
  first.
- **Statistics** use the capped labels and unbiased distances.

As implemented (M6), with these differences from the reference:

- The second choice is searched for every point whenever the cap is active.
  The reference searches it only for the points of over-full clusters when
  few clusters are over-full, which gives the same labels at a lower cost.
- Assignment scores leave out `‖x‖²`, which no ranking needs; the objective
  adds the batch's total `Σ‖x‖²` back.
- A repair round masks the full clusters by an infinite norm. The reference
  also has a variant that copies the open centroids when most are full.
- `cap_factor` must be at least 1, so that a point always has a cluster with
  room.
- The assignment search, the cluster sums and the EMA run on the backend of
  the data; the cap, the bias and the revival decisions run on the host.

## 4. Public API

### 4.1 One-call training

```julia
emeans(X::AbstractMatrix{<:Real}, k::Integer;
       nepochs::Real = 5,
       batch_law::Symbol = :auto,          # :auto | :throughput | :quality
       batch_size::Union{Nothing,Integer} = nothing,
       alpha0::Union{Nothing,Real} = nothing,
       init = :rand,                       # Symbol | SeedingAlgorithm | Vector{Int} | AbstractMatrix
       revival = :cost,                    # :cost | :none | Real (mass threshold)
       spherical::Bool = false,
       max_points_per_centroid::Union{Nothing,Integer} = nothing,
       capture_assignments::Bool = true,
       closing_handover::Bool = true,
       chunk_size::Union{Nothing,Integer} = nothing,
       rng::AbstractRNG = Random.default_rng(),
       display::Symbol = :none)            # :none | :final | :iter
    -> EmeansResult
```

- `X` is `d×n`, one point per column, as in Clustering.jl. This is the same
  memory layout as the reference's row-major `n×d`.
- `init` reuses `Clustering.initseeds` for symbols and `SeedingAlgorithm`s,
  so `:kmpp` works on CPU. `:rand` matches the reference.
- `display` and `rng` follow Clustering.jl; `nepochs` replaces `maxiter`/`tol`
  because e-means runs a fixed budget.

`emeans_balanced(X, k; kw...)` has the same shape, with the settings of 3.8.

### 4.2 Result type

```julia
struct EmeansResult{C<:AbstractMatrix,A<:AbstractVector{<:Integer},V<:AbstractVector} <: ClusteringResult
    centers::C            # d×k
    assignments::A        # last-pass labels, 1-based; 0 = not trained on
    counts::V             # last-pass cluster sizes
    objective::Vector{Float64}   # moving-pass objective, one per pass
    stats::Vector{EpochStats}    # objective, time, imbalance, splits per pass
    recipe::Recipe
    nsplits::Int
    spherical::Bool
end
```

- Implements `Clustering.assignments`, `counts`, `nclusters`, `wcounts`.
- `centers` is generic, so a GPU run returns centroids on the GPU. Labels and
  counts are host arrays: the closing handover works on them on the host.
- `KmeansResult(r)` converts to Clustering.jl's type (copying to CPU, with
  per-point costs computed by one `assign`), for code that dispatches on it.
- `KmeansResult` is not returned directly because its `assignments` field is
  a hard-coded `Vector{Int}`.

### 4.3 Assignment

```julia
assign(r::EmeansResult, X) -> (labels, distances)   # similarities when spherical
assign(centers::AbstractMatrix, X; spherical=false, chunk_size=nothing)
```

### 4.4 Caller-driven loop

```julia
st = EmeansState(d, k, n; kw...)       # same keywords as emeans
begin!(st, C0)                         # C0 lives on the training device
for rows in st.recipe.epoch_rows
    for batch in batches(rows, st.recipe.batch_size)   # caller loads and shuffles
        update!(st, accumulate!(st, batch))
    end
    end_epoch!(st)
end
C = finalize!(st)
```

- `accumulate!` may be called several times per logical batch;
  `update!` takes the last returned statistics.
- `step!(st, batch)` is `update!(st, accumulate!(st, batch))` and returns the
  batch's labels. Balanced training supports only `step!`, because the cap
  needs the whole batch.
- `emeans` is a thin driver over this loop, so there is one implementation.

## 5. Package layout

```
src/
  EMeans.jl            exports, includes
  recipe.jl            constants, batch/step laws, epoch rows, schedule (pure, scalar)
  state.jl             EmeansState, begin!, end_epoch!, finalize!
  assign.jl            chunked top-1/top-2 assignment; assign()
  accumulate.jl        cluster sums/counts, removal statistics
  update.jl            EMA update, removal-stat update, Oja axes
  revival.jl           mass-based and cost-based split selection and application
  closing.jl           closing mean, handover, twin reassignment
  spherical.jl         normalisation
  train.jl             emeans() driver, subsampling, display
  result.jl            EmeansResult, Clustering.jl interface
  balanced/            recipe, bias step, cap, revival, driver
  kernels/             KA kernels (section 6)
ext/
  EMeansCUDAExt.jl     optional: Float16 gemmEx!, device-specific tuning (M8)
test/  benchmark/  docs/
```

Dependencies: `Clustering`, `KernelAbstractions`, `LinearAlgebra`, `Random`.
No sorting package is needed: see section 6.
Clustering.jl is a hard dependency, not an extension, because an extension
cannot make `EmeansResult` a subtype of `ClusteringResult`.

Julia compat: 1.10 (LTS) and later.

## 6. Kernels and device strategy

Everything `O(n·d)` or larger runs on the array's backend. Everything `O(k)`
that is control logic (median, sorting candidates, pairing, drawing donors)
runs on the host from `k`-sized copies, every 5 steps.

| Operation | Cost | Implementation |
|---|---|---|
| Distances | `O(B·k·d)` | `mul!(G, Cᵀ, Xchunk)` through the backend's BLAS, chunked over points and centroids to bound `G` |
| Top-1 / top-2 | `O(B·k)` | KA kernel, one work item per point: scan `‖c‖² − 2G`, keep best and runner-up, lowest index on ties, then add `‖x‖²` |
| Cluster sums and counts | `O(B·d + B·k)` | KA kernel with one work item per cluster: it scans the block's labels and adds its own points, in order. Deterministic, no sort and no atomics. On CPU, threads own label ranges, as faiss does |
| Removal statistics | `O(B·d)` | Same kernel: `p = ⟨x − c, u⟩`, accumulate `p·(x − c)` and `d2 − d1` |
| EMA update, Oja normalisation | `O(k·d)` | Broadcasts or a small KA kernel |
| Split application | `O(splits·d)` | Indexed broadcasts |
| Row normalisation | `O(k·d)` | Broadcasts |

Notes:

- The reference's PyTorch fallback has this same GEMM-then-select structure
  and is documented as much slower than its fused Triton/CuTe kernels. The
  port should expect the same gap on NVIDIA hardware. A fused KA kernel that
  computes distances and the running minimum without materialising `G` is an
  M8 experiment, kept only if benchmarks favour it.
- The label scan costs `B·k` comparisons per block, about `1/d` of the
  distance computation. A sort-based or atomics-based scatter-add is an M8
  option if a GPU benchmark shows the scan to matter.
- The CPU path is the KA CPU backend plus BLAS. A specialised threaded path
  for plain `Array`s is allowed where it is measurably faster.
- State and statistics use the element type of `X` promoted to at least
  Float32; objectives are Float64. Integer inputs are converted.
- GPU inputs are not checked for NaN or infinity, as in the reference;
  `emeans` documents this and offers `check_finite=true`.

## 7. Milestones

Each milestone is one pull request with its tests.

| # | Scope | Done when |
|---|---|---|
| M0 | CI (Julia 1.10 and latest), formatter, test skeleton, `Recipe` and `recipe.jl` | Recipe functions equal golden values exported from the Python for a grid of `(n, d, k, T)`, including fractional `T` and both batch laws |
| M1 | CPU core: assignment, sums, axis statistics `U`, EMA update, mass-based revival (the default until M2), closing mean without handover, `EmeansState` lifecycle, `emeans`, `assign`, `EmeansResult` | Lloyd-equivalence test passes; loss on synthetic blobs within tolerance of `Clustering.kmeans`; Clustering.jl accessors work |
| M2 | Cost-based revival: top-2 assignment, `R`/`U`/axes, pairing rule, Gaussian half-mean splits; becomes the default | Unit tests per rule of 3.5; no empty clusters on a dataset built to produce them; loss not worse than M1 |
| M3 | Closing handover and twin reassignment | Hand-built scenarios for each handover case; final counts sum to the pass's rows; returned centroids equal the means of returned labels |
| M4 | KA backend: kernels of section 6, generic over array type | Full test suite passes on JLArrays in CI and on CUDA manually; CPU results match the M1–M3 path within floating-point tolerance |
| M5 | Public caller-driven loop, spherical mode, `max_points_per_centroid`, `display` | Streaming loop reproduces `emeans` exactly for the same batches; spherical objective matches `2 − 2·cos` |
| M6 | Balanced e-means | Imbalance factor near 1 on skewed data; band and cap unit tests; `biased=false` assignment available |
| M7 | Documentation (Documenter), benchmarks against `Clustering.kmeans` and the Python, registration in General | Benchmark report in the repo; docs build in CI |
| M8 | Optional: Float16 operands, fused assignment kernel, Metal/AMDGPU/oneAPI validation, multi-GPU | Each kept only with a benchmark showing a gain |

Status: M0 to M7 are implemented. Open items from them:

- M4: the kernels have not been run on a real GPU.
- M8 was evaluated and nothing from it was kept; see "M8 outcome" below.
- M7: the package is prepared for registration (metadata, compat bounds, Aqua
  checks, TagBot) but not registered; the version is still `0.1.0-DEV`. The
  documentation is built in CI and not published.

M1 to M3 are the algorithm and can be reviewed against the Python line by
line. M4 changes no behaviour, so M1–M3 tests are its regression suite.

### M8 outcome

M8 keeps an item only with a benchmark showing a gain. The two items that can
run without a GPU were measured on the CPU backend (4 cores, one batch of `m`
points, best of 3) and were not kept. The code of the experiment is not in the
repository.

| `d`, `k`, `m` | Product + search (current) | Fused kernel | `Float32` product | `Float16` product |
|:--|--:|--:|--:|--:|
| 64, 1024, 16384 | 16 ms | 108 ms | 9 ms | 565 ms |
| 128, 4096, 8192 | 54 ms | 494 ms | 17 ms | 2617 ms |
| 16, 256, 16384 | 3.4 ms | 5.8 ms | 1.9 ms | 27 ms |

- **Fused assignment kernel** (one kernel computing the inner products and
  the nearest centroid, without the `k × chunk` buffer): same labels, 1.7 to
  9 times slower on the CPU than the BLAS product followed by the search
  kernel. Not kept. It saves memory on a device and could still pay there;
  that needs a GPU to decide.
- **Float16 operands**: on the CPU a half-precision product falls back to
  generic code, 14 to 150 times slower than BLAS. Not kept. The gain the
  reference reports is on GPUs with half-precision matrix products.
- **Metal, AMDGPU, oneAPI and CUDA validation**, **multi-GPU**: not
  attempted. No GPU was available where this work was done.

Whoever has a GPU should first run the test suite and `benchmark/run.jl` with
a device array, then revisit the two rejected items there.

## 8. Validation

- **Golden values.** A small Python script (kept under `test/reference/`)
  dumps recipe outputs and the schedule to a TSV file; the Julia tests compare
  exactly for integers and to a relative tolerance of 1e-12 for floats.
- **Deterministic unit tests.** EMA update against the closed form; split
  geometry; candidate and donor ordering; epoch-row arithmetic; tie-breaking.
- **Lloyd equivalence.** `batch_size = n`, `alpha0 = 1`, revival off, one
  pass: centroids equal one Lloyd iteration from the same initialisation.
- **Invariants.** Last-pass counts sum to the pass's rows; closing centroids
  equal the means of the returned labels; masses stay positive.
- **Statistical parity.** Optional test via PythonCall: over several seeds and
  datasets, the final loss (from `assign`) is within a few percent of
  `NumpyEmeans`. Not run in default CI.
- **Quality.** At 5 passes the loss is at or below `Clustering.kmeans` at
  convergence on the benchmark datasets, which is the paper's headline claim.
- **Backends.** The same suite runs with `Array` and `JLArray` in CI; CUDA
  runs are manual until a GPU runner exists.

## 9. Decisions

Settled at plan review:

1. **Label for points left out by subsampling:** `0`, the 1-based counterpart
   of the reference's `-1`.
2. **Seeding:** accept `rng` like Clustering.jl and draw per-pass seeds from
   it. Cross-language seed parity is given up.
3. **Element type:** Float64 state is allowed when the input is Float64, where
   the reference always narrows to Float32.
4. **Clustering.jl** is a hard dependency.
5. **Naming:** `EMeans.jl` and `emeans`, by analogy with `kmeans`.

Still open:

1. **Performance on real GPUs.** M4 was validated on the CPU and on JLArrays
   only. Timings and tuning on CUDA, Metal and AMDGPU are pending.
2. **Upstreaming.** Whether to propose `emeans` to Clustering.jl once stable,
   or keep a separate package. A separate package is assumed here because of
   the KA dependency.
