# Balanced e-means

[`emeans_balanced`](@ref) produces clusters of nearly equal size by learning a per-cluster bias `b_j` alongside the centroids. Each point is routed to the cluster minimizing `‖x − c_j‖² − b_j` via gradient descent on the dual of balanced assignment.

```@example balanced
using EMeans, Random

rng = MersenneTwister(1)
centres = 2 .* randn(rng, Float32, 16, 32)
weights = cumsum(rand(rng, 32) .^ 3)
owner = [searchsortedfirst(weights, rand(rng) * weights[end]) for _ in 1:40_000]
X = centres[:, owner] .+ randn(rng, Float32, 16, 40_000)

r = emeans_balanced(X, 32; rng)          # 25 passes by default (15 train + 10 polish)
extrema(counts(r)), 40_000 / 32
```

## Assigning new points

Use [`assign`](@ref) with the trained result to apply the learned biases, or pass `biased=false` for plain nearest-centroid assignment:

```@example balanced
labels, distances = assign(r, X)                  # balanced routing
labels_nn, dists_nn = assign(r, X; biased=false)  # plain nearest centroid
(extrema([count(==(j), labels) for j in 1:32]), extrema([count(==(j), labels_nn) for j in 1:32]))
```

Both return the true squared distances to the chosen centroids (without the bias term).

## Budget and polish

`nepochs` (default `25`, integer) is split into training passes and `polish_epochs` (default `round(0.4 * nepochs)`) at the end where centroids are frozen and only the biases keep updating. Inspect the plan with [`BalancedRecipe`](@ref):

```@example balanced
rec = BalancedRecipe(40_000, 16, 32; nepochs=10)
(rec.train_epochs, rec.polish_epochs, rec.batch_size, rec.steps_per_pass)
```

## Parameters

| Keyword | Default | What it does |
|:--|:--|:--|
| `nepochs` | `25` | Total passes (whole number) |
| `polish_epochs` | `round(0.4 * nepochs)` | Final passes with frozen centroids where only biases update |
| `u` | `0.02` | Bias learning rate (`0` disables balancing) |
| `polish_u_cap` | `0.02` | Cap on `u` during polish (`nothing` for no cap) |
| `batch_law` | `:quality` | Batch-size law (defaults to `:quality` at all dimensions) |
| `lower_factor`, `upper_factor` | `1.0`, `1.0` | Allowed cluster size band as fractions of `B / k` |
| `cap` | `true` | Enable per-batch capacity cap during early training |
| `cap_factor` | `2.0` | Max fair shares a cluster may keep in one batch (`≥ 1`) |
| `cap_rounds` | `2` | Repair rounds after applying the cap |
| `cap_anneal` | `true` | Widen the cap as the bias schedule anneals |
| `cap_phase` | `:both` | When the cap applies: `:both`, `:train`, or `:polish` |
| `unused_threshold` | `0.1` | Dead-cluster mass threshold (`0` disables revival) |
| `inplace_quantile` | `0.5` | Revive dead clusters with low bias in place up to this bias quantile (`nothing` to always split) |
| `donor_rule` | `:proportional` | Donor selection for splits: `:proportional` or `:largest` |
| `split_eps` | `1e-4` | Relative perturbation size for splits |
| `alpha_min_factor` | `0.0` | Cosine schedule floor for centroid step size |

Common options from [`emeans`](@ref) (`init`, `batch_size`, `alpha0`, `max_points_per_centroid`, `capture_assignments`, `chunk_size`, `rng`, `display`) also apply. Balanced training uses Euclidean distance only (`spherical` is not supported) and returns a [`BalancedEmeansResult`](@ref) with `r.centers`, `r.bias`, `assignments(r)`, `counts(r)`, `r.stats`, and `r.cap_stats`.

## Size bands

Relax exact balancing into an allowed size band with `lower_factor` and `upper_factor` (`0 < lower_factor ≤ 1 ≤ upper_factor`). Inside the band, biases relax toward zero, reducing distortion:

```@example balanced
rb = emeans_balanced(X, 32; lower_factor=0.8, upper_factor=1.25, rng)
extrema(counts(rb))
```

## Streaming batches

When data does not fit in memory, drive training with [`BalancedEmeansState`](@ref):

```@example balanced
n, d, k = 5_000, 8, 16
Z = randn(MersenneTwister(1), Float32, d, n)
st = BalancedEmeansState(d, k, n; nepochs=4, rng=MersenneTwister(2))
EMeans.begin!(st, Z[:, 1:k])

plan = st.recipe
shuffler = MersenneTwister(3)
for _ in 1:plan.nepochs
    order = randperm(shuffler, n)
    for s in 1:plan.steps_per_pass
        batch = Z[:, order[((s - 1) * plan.batch_size + 1):(s * plan.batch_size)]]
        EMeans.step!(st, batch)
    end
    EMeans.end_epoch!(st)
end
centers = EMeans.finalize!(st)
size(centers), size(st.bias)
```

Every batch must have exactly `st.recipe.batch_size` points (remainder points at the end of a pass are skipped).
