# Balanced clustering

[`emeans_balanced`](@ref) produces clusters of nearly equal size, with fast
training and low distortion. It is balanced e-means, the variant of the
paper ([Bessa et al., 2026](https://arxiv.org/abs/2611.09501); see the
citation in the [Guide](@ref)) that reaches near-perfect balance by gradient
descent on the dual of balanced assignment.

Each cluster `j` carries a bias `b_j`, and a point goes to the cluster of
lowest `‖x − c_j‖² − b_j`. The biases are the dual variables of balanced
assignment: the Lagrange multipliers of the equal-size constraints. After
every batch they take a gradient step on the dual. The bias of a cluster that
received more than its share goes down and the bias of one that received
less goes up. The clusters therefore even out online, at the same time as
the centroids and at the cost of a mini-batch, without an extra term in the
objective. The update is written out in [How it works](@ref).

```@example balanced
using EMeans, Random, Statistics

rng = MersenneTwister(1)
# 40,000 points in 32 Gaussian groups of very uneven size, one point per column
centres = 2 .* randn(rng, Float32, 16, 32)
weights = cumsum(rand(rng, 32) .^ 3)
owner = [searchsortedfirst(weights, rand(rng) * weights[end]) for _ in 1:40_000]
X = centres[:, owner] .+ randn(rng, Float32, 16, 40_000)
r = emeans_balanced(X, 32; rng)               # 32 clusters, 25 passes: 15 + 10
extrema(counts(r)), 40_000 / 32               # sizes against the fair share
```

```@example balanced
size(r.bias)                                  # one bias per cluster
```

On a problem this small the sizes are balanced only roughly: there are few
batches and each batch holds a few points per cluster. The balance tightens
with more points per cluster; the [Benchmarks](@ref) page measures a size
spread of about 0.01 on 100,000 to 500,000 points.

## Routing new points

The balance belongs to the biased routing. Use [`assign`](@ref) on the result:

```@example balanced
labels, distances = assign(r, X)                  # balanced routing
labels2, distances2 = assign(r, X; biased=false)  # plain nearest centroid
routed = [count(==(j), labels) for j in 1:32]
nearest = [count(==(j), labels2) for j in 1:32]
(extrema(routed), extrema(nearest))               # sizes of the largest and smallest
```

Both return the true squared distances to the chosen centroids (the bias is
not included), so the plain nearest centroid always has the lower total.
In Python this is `em.assign(x)` against `em.assign(x, biased=False)`; there
the outputs are `(distances, labels)`.

The bias tunes the partition of the training data. Points from another
distribution routed with it balance less well.

## The budget

`nepochs` is the whole budget in passes over the data: a **whole number**,
default 25, more than for [`emeans`](@ref) because the bias needs time to
settle. The last `polish_epochs` of them (by default `round(0.4 nepochs)`, so
10 of 25) are the *polish*: the centroids are frozen and only the bias keeps
learning, which is what makes the clusters even. The other passes (15 of 25)
train the centroids and the bias together. The batch size and the step size
come from the scaling laws at the number of training passes, with the
quality law (8 times smaller batches than the throughput law) at every
dimension. So `nepochs=10` trains for 6 passes and polishes for 4:

```@example balanced
rec = BalancedRecipe(40_000, 16, 32; nepochs=10)
(rec.train_epochs, rec.polish_epochs, rec.batch_size, rec.steps_per_pass)
```

[`BalancedRecipe`](@ref) resolves the plan without training, as
[`Recipe`](@ref) does for `emeans`. Each pass visits `steps_per_pass * batch_size`
points (`pass_rows`), drawn in a fresh random order, and skips the remaining
`n mod batch_size`. There are no fractional passes.

## Settings

The keywords specific to balanced training. Their defaults are the recipe of
the paper's appendix on balanced e-means, as in the reference.

| Keyword | Default | What it does |
|:--|:--|:--|
| `nepochs` | `25` | Whole budget, in passes (a whole number). |
| `polish_epochs` | `round(0.4 nepochs)` | Passes at the end that freeze the centroids and only move the bias. |
| `u` | `0.02` | Balancing rate. The bias step is `u · D · s`, with `D` the running mean squared distance of a point to its centroid (rate 0.1) and `s` a cosine schedule from 1 to 0, restarted for the polish. `0` turns balancing off. |
| `polish_u_cap` | `0.02` | The polish uses the rate `min(u, polish_u_cap)`; `nothing` for no cap. |
| `batch_law` | `:quality` | `:auto` also means `:quality`: balanced e-means uses the quality law at every dimension. `batch_size` and `alpha0` override the laws, as for `emeans`. |
| `alpha_min_factor` | `0.0` | Floor of the cosine schedule of the centroid step, as a fraction of `alpha0`: 0 anneals it to zero (plain e-means stops at 0.1). |
| `lower_factor`, `upper_factor` | `1.0`, `1.0` | Allowed cluster sizes, as fractions of the fair share `B / k`; see below. |
| `cap` | `true` | The capacity cap; see below. Python: `cap_mode="rounds"`, and `cap_mode=None` for `false`. |
| `cap_factor` | `2.0` | No cluster keeps more than `cap_factor` fair shares of a batch (at least 1). |
| `cap_rounds` | `2` | Repair rounds after the cap. |
| `cap_anneal` | `true` | The cap widens as the bias rate anneals. |
| `cap_phase` | `:both` | Where the cap applies: `:both`, `:train` or `:polish`. |
| `unused_threshold` | `0.1` | A cluster is dead when its running mass falls below this fraction of the mean, checked every 5 batches during training. A count-based rule, not the cost-based revival of `emeans`. `0` turns it off. |
| `inplace_quantile` | `0.5` | A dead cluster whose bias is below this quantile of the live clusters' biases (`0.5`: the median) is revived in place: its bias is raised to that value and its centroid kept. `nothing` revives every dead cluster by a split. |
| `donor_rule` | `:proportional` | Which live cluster a split takes: drawn in proportion to its mass, or `:largest` (the largest clusters first). |
| `split_eps` | `1e-4` | Relative size of the perturbation that separates the two halves of a split. |

The other keywords are those of [`emeans`](@ref) and mean the same:
`init`, `batch_size`, `alpha0`, `max_points_per_centroid`,
`capture_assignments`, `chunk_size`, `rng` and `display`. There is no
`revival`, `spherical` or `closing_handover`. Python's `cuda_graphs` is not
ported. Keywords that do not exist are refused with an error that lists the
valid ones.

## How strict the balance is

By default every cluster aims at exactly the fair share `B / k` points per
batch. `lower_factor` and `upper_factor` (with
`0 < lower_factor ≤ 1 ≤ upper_factor`) relax this into a band. For example
`lower_factor=0.9, upper_factor=1.2` lets a cluster hold between 0.9 and 1.2
fair shares: outside the band the bias pushes the cluster back in, inside it
the bias relaxes toward zero. A band distorts the clustering less.

```@example balanced
share = 40_000 / 32
rb = emeans_balanced(X, 32; rng, lower_factor=0.5, upper_factor=2)
(extrema(counts(r) ./ share), extrema(counts(rb) ./ share))   # default, then the band
```

The band is a target for the bias, not a strict quota on every batch. The
capacity cap scales with `upper_factor`. With `lower_factor < 0.1` the
dead-cluster test (`unused_threshold`) can revive clusters that the band
allows.

- `u` is the balancing rate. A higher rate balances faster and follows the
  noise of the batches more.
- Balance costs some error: points are sent to clusters that are not their
  nearest. On data with isolated groups much smaller than `n / k`, equal sizes
  would need a cluster to span several groups, and the bias may not get there
  within the budget; check `counts(r)`. The [Benchmarks](@ref) page has
  measurements: the size spread falls from about 0.4 to about 0.01 for an
  error 3 to 4% higher.
- Each batch should hold several points per cluster for its counts to say
  anything. The default batch size takes care of that for usual sizes; with a
  very large `k` relative to `n`, pass a larger `batch_size`.

## The capacity cap

Early in training the bias is still small, and a few clusters could swallow a
batch. The cap prevents that: no cluster keeps more than
`cap_factor · upper_factor / s · B / k` points of a batch of `B` points, where
the schedule `s` decreases from 1 to 0 so that the cap widens and fades out
(`cap_anneal=true`). A cluster over the cap keeps the points that prefer it
most, measured by the margin over their second choice; the others go to their
second choice. Then `cap_rounds` repair rounds send the points that landed in
a cluster now over the cap to their nearest cluster with room. `cap=false`
turns the cap off.

`r.cap_stats` is a [`CapStats`](@ref) that reports how often it acted over the
run: `steps`, `moved`, `evicted`, `rounds` and `left_over` (batches that ended
with a cluster above the cap). `r.stats` holds a [`BalancedEpochStats`](@ref)
per pass, with its `phase` (`:train` or `:polish`), `imbalance`, `nsplits`
and `ninplace` (revivals in place).

```@example balanced
(r.cap_stats.steps, r.stats[end].phase, round(r.stats[end].imbalance; digits=3))
```

## What the result holds

[`BalancedEmeansResult`](@ref) has `centers` (`d×k`), `bias`, `assignments`,
`counts`, `objective` (without the bias), `stats`, `recipe`, `nsplits`,
`ninplace` and `cap_stats`.

- The centroids are the moving averages as they are: balanced training takes
  **no closing mean**, so a centroid is not the exact mean of its points. The
  Python class has none either.
- The points of the last pass keep the cluster that pass gave them, after the
  cap. The points it skipped (`n mod batch_size` of them) are routed with the
  final bias, and counted. Label 0 marks a point left out by
  `max_points_per_centroid`.

## Data that does not fit in memory

[`BalancedEmeansState`](@ref) exposes the loop, as [`EmeansState`](@ref) does,
with [`begin!`](@ref), [`step!`](@ref), [`end_epoch!`](@ref) and
[`finalize!`](@ref). Python calls the batch call `step_batch`.

```@example balanced
n, d, k = 5_000, 8, 16
Z = randn(MersenneTwister(1), Float32, d, n)
st = BalancedEmeansState(d, k, n; nepochs=4, rng=MersenneTwister(2))
begin!(st, Z[:, 1:k])                          # d×k initial centroids
plan = st.recipe
shuffler = MersenneTwister(3)
for pass in 1:plan.nepochs
    order = randperm(shuffler, n)              # a fresh random order each pass
    for s in 1:plan.steps_per_pass
        batch = Z[:, order[((s - 1) * plan.batch_size + 1):(s * plan.batch_size)]]
        step!(st, batch)                       # returns the batch's labels
    end
    end_epoch!(st)
end
centers = finalize!(st)
(size(centers), size(st.bias))
```

Rules:

- Every batch holds **exactly** `st.recipe.batch_size` points, because the cap
  ranks the points of a whole batch.
- A pass supplies `st.recipe.steps_per_pass` batches of points drawn without
  repetition; the points left over are skipped. `end_epoch!` checks the count.
- You own loading, shuffling and storing the labels; the state keeps only one
  batch of workspace. `step!` returns the labels after the cap.
- The statistics-only [`accumulate!`](@ref) / [`update!`](@ref) pair of
  `emeans` does not exist here, because the cap needs the rows of the whole
  batch.
- Euclidean distance only.

On a GPU array the centroids stay on the device while the bias, the cap and
the revival decisions run on the host: see [GPU arrays](@ref). Several GPUs or
processes (Python's `DistributedEmeansBalanced`) are not ported.
