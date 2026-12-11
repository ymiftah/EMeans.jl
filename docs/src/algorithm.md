# How it works

This page summarises the algorithm; the
[paper](https://arxiv.org/abs/2611.09501) has the derivations and the
experiments.

## The update

Lloyd's algorithm recomputes every centroid from all the points at each
iteration. e-means processes the points in batches. Each cluster keeps a mass
`N_j` and a position `c_j`. For a batch that gives the cluster `n_j` points
of sum `s_j`, and a step `α`:

```math
N_j \leftarrow (1-\alpha)\,N_j + \alpha\,n_j, \qquad
c_j \leftarrow c_j + \frac{\alpha\,n_j}{N_j}\Bigl(\frac{s_j}{n_j} - c_j\Bigr)
```

with the new `N_j` on the right. This is an exponential moving average of the
sums and of the counts, written on their ratio. A cluster that receives no
point keeps its position, and its mass decays.

## Batch size and step

The batch size `B` and the initial step `α₀` come from power laws in the
number of points, the number of clusters and the pass budget, fitted by the
authors of the method. The step then follows a cosine schedule from `α₀` down
to `0.1 α₀`. [`Recipe`](@ref) holds the resolved values and
[`scheduled_alpha`](@ref) the schedule.

## Revival

Every five updates, clusters that serve little are moved next to clusters
that would gain from a second centroid.

The cost-based rule keeps two running quantities per cluster. The removal
cost `R_j` sums, over the points of the cluster, how much farther their
second-nearest centroid is. The long-axis statistic `U_j` estimates the
direction and size of the largest spread of the cluster. A centroid moves
when its removal cost is lower than the gain of splitting the donor,
`(2/π)‖U‖`. The donor is split along its long axis.

The mass-based rule moves the centroids whose mass falls below a fraction of
the mean, to donors drawn in proportion to their mass.

## Closing

In the last pass the sums and counts of all points are kept, and each
centroid is replaced by the exact mean of the points it received. After a
revival in the last pass, the points concerned are relabelled so that this
remains true for the two centroids of the split.

## Balanced variant

Balanced e-means adds a bias `b_j` to each cluster and assigns by
`‖x − c_j‖² − b_j`. With `n_j` the points a batch gives to cluster `j` and `Q`
the fair share, two non-negative multipliers follow the size band
`[lo, hi] = [lower_factor · Q, upper_factor · Q]`:

```math
\lambda_j \leftarrow \max\Bigl(0,\ \lambda_j + \eta\,\frac{n_j - hi}{hi}\Bigr), \qquad
\mu_j \leftarrow \max\Bigl(0,\ \mu_j + \eta\,\frac{lo - n_j}{lo}\Bigr), \qquad
b_j = \mu_j - \lambda_j
```

The step is `η = u · D · s`, with `D` a running mean of the squared distance
of a point to its centroid, which gives the bias the scale of the data, and
`s` a cosine schedule from 1 to 0. A capacity cap bounds what one cluster
keeps from a batch while the bias is still small. The last passes freeze the
centroids and let the bias settle.
