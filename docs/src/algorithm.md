# How it works

This page summarises the algorithm; the
[paper](https://arxiv.org/abs/2611.09501) has the derivations and the
experiments, and the BibTeX entry to cite is in the [Guide](@ref). Equation
and algorithm numbers below refer to the paper. The port follows the faiss
reference at commit `0fd8cc8`.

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
sums and of the counts, written on their ratio. In terms of a running sum
`S_j` and a running count `N_j`, the centroid is `c_j = S_j / N_j`:

```
N_j <- (1 - alpha) * N_j + alpha * n_j      # running count of the points cluster j receives
S_j <- (1 - alpha) * S_j + alpha * s_j      # running sum of those points
c_j  = S_j / N_j                            # the centroid
```

A cluster that receives no point keeps its position, and its mass decays. All
masses start at ``2^{-16}`` (the paper uses ``10^{-10}``). With the whole
dataset as one batch and a step of 1, the update is exactly one Lloyd
iteration. What e-means adds to it:

- The batch size and the starting step size come from two scaling laws, which
  set them automatically for any problem size.
- The step size shrinks during training along a cosine curve, down to a tenth
  of its starting value.
- A cluster that receives too few points is revived by splitting a busy
  cluster in two, as `faiss.Kmeans` does. The default rule is described under
  Revival below.
- At the end of the last pass, each centroid is set to the exact mean of the
  points that pass assigned to it. This costs nothing extra, because those
  assignments were already made.

Points are assigned to the nearest centroid from
``\lVert x - c\rVert^2 = \lVert x\rVert^2 - 2\langle x, c\rangle + \lVert c\rVert^2``,
with the inner products computed by one matrix product per chunk of points
and equal distances going to the lowest label. A batch that is too large for
memory is accumulated piece by piece, with the same result.

## Batch size and step

The batch size `B` and the initial step `α₀` come from power laws in the
number of points, the number of clusters and the pass budget, fitted by the
authors of the method; the constants and their rounding are in the
[Guide](@ref). The step then follows a cosine schedule from `α₀` down to
`0.1 α₀`, evaluated by [`scheduled_alpha`](@ref):

```math
\alpha_t = \alpha_0\Bigl(0.1 + 0.9\cdot\tfrac12\bigl(1+\cos(\pi\, t / T_{\text{steps}})\bigr)\Bigr)
```

[`Recipe`](@ref) holds the resolved values. Remainder batches are kept (the
last batch of a pass holds what is left), and fractional pass budgets are
supported, as extensions of the paper's Algorithm 1.

## Revival

Every five updates, clusters that serve little are moved next to clusters
that would gain from a second centroid. A moved centroid is placed on one half
of a split of the donor; the donor keeps the other, and each takes half of the
donor's mass.

The **cost-based rule** (default, `revival=:cost`) keeps two running
quantities per cluster, as exponential moving averages like the centroid:

- the removal cost ``R_j``, the sum over the points of the cluster of
  ``d_2 - d_1``, with ``d_1`` and ``d_2`` the squared distances to the nearest
  and second-nearest centroids: how much worse the points would be served if
  the centroid disappeared;
- the long-axis statistic ``U_j``, which estimates the direction ``u_j`` and
  size of the largest spread of the cluster by Oja's rule: with
  ``y = x - c_j`` and ``p = \langle y, u_j\rangle``, it accumulates
  ``p\,y`` and ``u_j = U_j/\lVert U_j\rVert``.

The clusters with ``R_j < 0.3`` times the median of the ``R``, or
``R_j \le 0``, are candidates to move, cheapest first. Donors are the other
clusters with positive mass, longest axis first. Candidate and donor are paired
in that order, and a candidate moves to split its donor only if the split
gains more than the removal costs:

```math
\tfrac{2}{\pi}\,\lVert U_l\rVert > R_j,
```

(a candidate with ``R_j \le 0`` always moves). Pairing stops at the first pair
that does not move. Without the gain test two centroids sharing one cluster
would each look free to remove, both would leave, and the cluster would be
orphaned. A split puts the two copies at ``c_l \mp s\,u_l``, with

```math
s = \sqrt{\frac{2\,\lVert U_l\rVert}{\pi\,N_l}},
```

the half-means of a Gaussian along the long axis ``u_l`` (``N_l`` is the mass
before the split). Identical copies, which would tie forever, are separated
by one unit in the last place.

The **mass-based rule** (`revival=τ`) moves the centroids whose mass falls
below ``\tau`` times the mean mass, in index order, each to a donor drawn
without replacement in proportion to its mass. The split is the same.
`revival=:none` turns revival off. Both revivals continue until the end of
training.

## Closing

In the last pass the sums and counts of all points are kept, and each
centroid is replaced by the exact mean of the points it received. A revival
during that pass moves a centroid away from the points it had received, so
the points concerned are relabelled first (the *closing handover*, on by
default; steps listed in the [Guide](@ref)) so that every centroid is the mean
of points that belong to it. The labels of the last pass are taken while the
centroids still move, so a point is not always labelled with its nearest
final centroid.

## Spherical variant

Spherical e-means is the same update with three changes: the centroids are
read rescaled to unit norm before every use; each point goes to the centroid
of highest inner product; and the closing mean is rescaled to unit norm. For
unit vectors ``x`` and ``c``, ``\lVert x - c\rVert^2 = 2 - 2\langle x, c\rangle``,
so maximising the inner product minimises the squared distance on the unit
sphere, and the reported objective is the sum of ``2 - 2\langle x, c\rangle``.
Running positions are stored unnormalised, and a zero centroid stays zero.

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
of a point to its centroid (updated at rate 0.1), which gives the bias the
scale of the data, and `s` a cosine schedule from 1 to 0. These are gradient
steps on the dual of the balanced assignment problem, the biases being its
Lagrange multipliers. A capacity cap bounds what one cluster keeps from a
batch while the bias is still small. The last passes (the polish) freeze the
centroids and let the bias settle. The centroid step follows its own cosine
schedule, down to zero by default (`alpha_min_factor=0`).

Revival in balanced training differs from `emeans`: a cluster is dead when its
mass is below a fraction of the mean (`unused_threshold`). A dead cluster whose
bias is below a quantile of the live clusters' biases is *revived in place*,
by raising its bias to that value and keeping its centroid; any other dead
cluster is the target of a split of a donor, by a multiplicative
perturbation of relative size `split_eps` (as in faiss). See [Balanced
clustering](@ref) for the keywords.
