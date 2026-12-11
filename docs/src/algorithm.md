# Algorithm

A brief overview of how e-means works; see [Bessa et al. (2026)](https://arxiv.org/abs/2611.09501) for derivations and experiments.

## Exponential moving average update

Each cluster ``j`` maintains a running mass ``N_j`` (initialized to ``2^{-16}``) and centroid ``c_j``. Given a mini-batch where cluster ``j`` receives ``n_j`` points with sum ``s_j``, and step size ``\alpha``:

```math
N_j \leftarrow (1 - \alpha)\,N_j + \alpha\,n_j, \qquad
c_j \leftarrow c_j + \frac{\alpha\,n_j}{N_j}\left(\frac{s_j}{n_j} - c_j\right)
```

Equivalently, ``c_j = S_j / N_j`` where ``S_j \leftarrow (1 - \alpha)\,S_j + \alpha\,s_j``. With a single batch of all points and ``\alpha = 1``, this reduces to one Lloyd iteration.

The batch size ``B`` and initial step size ``\alpha_0`` come from the scaling laws in the [Guide](@ref). Over the ``T_{\text{steps}}`` updates, ``\alpha`` follows a cosine decay from ``\alpha_0`` to ``0.1\,\alpha_0``:

```math
\alpha_t = \alpha_0\left(0.1 + 0.45\left(1 + \cos\frac{\pi t}{T_{\text{steps}}}\right)\right)
```

## Cluster revival

Every 5 updates, under-utilized clusters are moved to split busy clusters:

- **Cost-based (`revival=:cost`, default):** Each cluster tracks an EMA of its removal cost ``R_j = \sum (d_2 - d_1)`` (second-nearest minus nearest squared distance) and its principal axis ``U_j`` via Oja's rule (unit direction ``u_j = U_j / \|U_j\|``). Candidates with ``R_j \le 0`` or ``R_j < 0.3\,\mathrm{median}(R)`` (cheapest first) are paired with donors (largest ``\|U_l\|`` first) and split when ``R_j \le 0`` or ``\tfrac{2}{\pi}\|U_l\| > R_j``. The donor and target are placed at ``c_l \mp s\,u_l`` with ``s = \sqrt{2\|U_l\| / (\pi N_l)}`` and each receives half of the donor's mass.
- **Mass-based (`revival=τ`):** Clusters with ``N_j < \tau\,\bar{N}`` are moved to donors sampled proportionally to ``N_l``, using the same split geometry.

## Closing mean

During the final pass, points are accumulated into exact cluster means. When cost-based revival moves a centroid during the last pass and `closing_handover=true`, affected points are reassigned to their runner-up or split twin before computing the final means.

## Variants

- **Spherical (`spherical=true`):** Centroids are normalized to unit norm before each assignment and at closing; points are assigned by maximum inner product.
- **Balanced ([`emeans_balanced`](@ref)):** Adds a per-cluster dual bias ``b_j`` and assigns by ``\|x - c_j\|^2 - b_j``. Dual multipliers update after each batch toward the target size band ``[\text{lower\_factor}, \text{upper\_factor}] \cdot B/k``, stabilized by a per-batch capacity cap early in training and followed by polish passes with frozen centroids.
