# Balanced clustering

[`emeans_balanced`](@ref) produces clusters of nearly equal size. Each cluster
`j` carries a bias `b_j`, and a point goes to the cluster of lowest
`‖x − c_j‖² − b_j`. After every batch, the bias of a cluster that received
more than its share goes down and the bias of one that received less goes up.

```julia
r = emeans_balanced(X, 256)
extrema(counts(r))            # close to n / 256
r.bias                        # one bias per cluster
```

## Routing new points

The balance belongs to the biased routing. Use [`assign`](@ref) on the result:

```julia
labels, distances = assign(r, Y)                 # balanced routing
labels, distances = assign(r, Y; biased=false)   # nearest centroid, not balanced
```

Both return the true squared distances to the chosen centroids.

## The budget

`nepochs` defaults to 25, more than for [`emeans`](@ref): the bias needs time
to settle. The last 40% of the passes are polish passes, where the centroids
are frozen and only the bias moves. `polish_epochs` changes that share.

## How strict the balance is

- `lower_factor` and `upper_factor` set the band of allowed sizes, as factors
  of the fair share `n / k`. The default `(1, 1)` asks for equal sizes.
  `lower_factor=0.5, upper_factor=2` lets sizes vary fourfold and distorts the
  clustering less.
- `u` is the balancing rate. A higher rate balances faster and follows the
  noise of the batches more.

Balance costs some error: points are sent to clusters that are not their
nearest. On data with isolated groups much smaller than `n / k`, equal sizes
would need a cluster to span several groups, and the bias may not get there
within the budget; check `counts(r)`.

Each batch should hold several points per cluster for its counts to say
anything. The default batch size takes care of that for usual sizes; with a
very large `k` relative to `n`, pass a larger `batch_size`.

## The capacity cap

Early in training the bias is still small, and a few clusters could swallow a
batch. The cap prevents that: no cluster keeps more than
`cap_factor · upper_factor / s · B / k` points of a batch of `B` points, where
the schedule `s` decreases from 1 to 0 so that the cap fades out. Points over
the cap go to their second choice. `r.cap_stats` reports how often it acted.

## Data that does not fit in memory

[`BalancedEmeansState`](@ref) exposes the loop, as [`EmeansState`](@ref) does.
Every batch must hold exactly `st.recipe.batch_size` points, because the cap
ranks the points of a whole batch.
