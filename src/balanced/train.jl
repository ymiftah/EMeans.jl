# One-call balanced training on data held in memory, and its result type.

"""
    BalancedEmeansResult <: Clustering.ClusteringResult

The output of [`emeans_balanced`](@ref).

# Fields
- `centers`: the `d×k` centroids, on the backend of the training data.
- `bias`: the bias `b_j` of each cluster. A point is routed to the cluster of
  lowest `‖x − c_j‖² − b_j`; see [`assign`](@ref).
- `assignments`: the cluster of each point, or `nothing` when they were not
  captured. The points of the last pass keep the cluster that pass gave them,
  after the capacity cap; the points it skipped are routed with the final
  bias. Label 0 marks a point left out by `max_points_per_centroid`.
- `counts`: the number of points labelled with each cluster, or, when the
  assignments were not captured, the number the last pass gave it.
- `objective`: the sum of squared distances of each pass, bias not included.
- `stats`: one [`BalancedEpochStats`](@ref) per pass.
- `recipe`: the [`BalancedRecipe`](@ref) that was run.
- `nsplits`, `ninplace`: clusters revived by a split, and in place.
- `cap_stats`: the [`CapStats`](@ref) of the run.

`Clustering.assignments`, `counts`, `nclusters` and `wcounts` work on this
type.
"""
struct BalancedEmeansResult{
        T <: AbstractFloat, C <: AbstractMatrix{T}, A <: Union{Nothing, AbstractVector{Int}},
    } <: ClusteringResult
    centers::C
    bias::Vector{T}
    assignments::A
    counts::Vector{Int}
    objective::Vector{Float64}
    stats::Vector{BalancedEpochStats}
    recipe::BalancedRecipe
    nsplits::Int
    ninplace::Int
    cap_stats::CapStats
end

Clustering.wcounts(r::BalancedEmeansResult) = Float64.(r.counts)

function Clustering.assignments(r::BalancedEmeansResult)
    r.assignments === nothing &&
        throw(ArgumentError("assignments were not captured (capture_assignments=false)"))
    return r.assignments
end

function Base.show(io::IO, r::BalancedEmeansResult)
    d, k = size(r.centers)
    return print(
        io,
        "BalancedEmeansResult($k clusters in dimension $d, $(r.recipe.n) points, ",
        "$(length(r.objective)) passes, last imbalance $(last(r.stats).imbalance))",
    )
end

"""
    assign(r::BalancedEmeansResult, X; biased=true, chunk_size=nothing, centroid_block=$CENTROID_BLOCK)
        -> (labels, distances)

Assign each column of `X` to a cluster of `r`. With `biased=true` (the
default) a point goes to the cluster of lowest `‖x − c_j‖² − b_j`: the routing
that training balanced. With `biased=false` it goes to its nearest centroid,
which is not balanced. Either way the distances returned are the squared
distances to the chosen centroids, bias not included.
"""
function assign(
        r::BalancedEmeansResult, X::AbstractMatrix{<:Real}; biased::Bool = true, kwargs...
    )
    biased || return assign(r.centers, X; kwargs...)
    return assign_biased(r.centers, r.bias, X; kwargs...)
end

"Biased assignment: labels of lowest `‖x − c_j‖² − b_j` and true squared distances."
function assign_biased(
        centers::AbstractMatrix{<:Real},
        bias::AbstractVector{<:Real},
        X::AbstractMatrix{<:Real};
        chunk_size::Union{Nothing, Integer} = nothing,
        centroid_block::Integer = CENTROID_BLOCK,
        kernels::Bool = false,
    )
    centers, bias, X = one_based(centers), one_based(bias), one_based(X)
    d, k = size(centers)
    size(X, 1) == d ||
        throw(DimensionMismatch("X has dimension $(size(X, 1)), the centroids have $d"))
    length(bias) == k ||
        throw(DimensionMismatch("there are $(length(bias)) biases for $k centroids"))
    T = state_eltype(promote_type(eltype(centers), eltype(X)))
    backend = KA.get_backend(X)
    C = centers_on(backend, T, centers)
    # Shifted so that every biased distance is at least the true one.
    offset = to_backend(backend, convert(Vector{T}, maximum(bias) .- host_array(bias)))
    cnorm = KA.zeros(backend, T, k)
    column_norms!(cnorm, C)
    cnorm .+= offset
    labels, distances = assign_scored(C, cnorm, X; chunk_size, centroid_block, kernels)
    distances .= max.(distances .- offset[labels], zero(T))
    return labels, distances
end

"""
    emeans_balanced(X, k; kwargs...) -> BalancedEmeansResult

Cluster the columns of the `d×n` matrix `X` into `k` clusters of nearly equal
size with balanced e-means.

Each cluster `j` carries a bias `b_j`, and a point goes to the cluster of
lowest `‖x − c_j‖² − b_j`. After every batch the bias of a cluster that
received more than its share goes down, and the bias of one that received
less goes up, so the clusters even out without an extra term in the
objective. To route new points the same way, use
`assign(result, X)`; nearest-centroid assignment (`biased=false`) is not
balanced.

# Keywords
- `nepochs=25`: passes over the data, a whole number.
- `polish_epochs`: how many of them, at the end, keep the centroids frozen
  and only move the bias. By default `round($POLISH_FRACTION · nepochs)`.
- `batch_law=:quality`, `batch_size`, `alpha0`: as in [`emeans`](@ref), with
  the laws taken at the number of training passes. `:auto` means `:quality`.
- `alpha_min_factor=0`: floor of the cosine schedule of the centroid step, as
  a fraction of `alpha0`.
- `init=:rand`: initial centroids, as in [`emeans`](@ref).
- `u=0.02`: balancing rate. The bias step is `u · D · s`, with `D` the
  running mean squared distance of a point to its centroid and `s` a cosine
  schedule from 1 to 0, restarted for the polish.
- `polish_u_cap=$POLISH_U_CAP`: the polish uses the rate `min(u, polish_u_cap)`;
  `nothing` for no cap.
- `lower_factor=1`, `upper_factor=1`: the size band. Cluster sizes are pushed
  into `[lower_factor, upper_factor]` times the fair share `n / k`. Needs
  `0 < lower_factor ≤ 1 ≤ upper_factor`.
- `cap=true`: capacity cap. In each batch of `B` points no cluster keeps more
  than `ceil(cap_factor · upper_factor / s · B / k)` points. A cluster over
  the cap keeps the points that prefer it most over their second choice; the
  others go to their second choice, and `cap_rounds` repair rounds move the
  points that overfill a cluster this way to a cluster with room.
- `cap_factor=2` (at least 1), `cap_rounds=2`.
- `cap_anneal=true`: divide the cap by the schedule `s`, so that it widens as
  the bias step shrinks. With `false` it is `ceil(cap_factor · upper_factor · B / k)`.
- `cap_phase=:both`: apply the cap in `:train`, `:polish` or `:both`.
- `unused_threshold=$UNUSED_THRESHOLD`: a cluster whose mass falls below this
  fraction of the mean is revived (training passes only); 0 for no revival.
- `inplace_quantile=0.5`: a dead cluster whose bias is below this quantile of
  the biases of the live clusters is revived in place, by raising its bias to
  it. The other dead clusters are moved next to a donor, which is split.
  `nothing` splits for every dead cluster.
- `donor_rule=:proportional`: donors are drawn in proportion to their mass;
  `:largest` takes the largest clusters.
- `split_eps=$SPLIT_EPS`: relative size of the perturbation separating the two
  halves of a split.
- `max_points_per_centroid`, `capture_assignments=true`, `chunk_size`,
  `centroid_block`, `rng`, `display=:none`: as in [`emeans`](@ref).

Each pass visits `(n ÷ B) · B` points in a fresh random order and skips the
rest. The centroids returned are the moving averages: there is no closing
mean, so a centroid is not the exact mean of its points. Spherical clustering
is not supported.

Training runs where `X` lives, as for [`emeans`](@ref); the bias, the labels
and the counts are returned on the host.

# Examples
```julia
X = rand(Float32, 32, 100_000)
r = emeans_balanced(X, 256)
extrema(counts(r))                      # close to 100_000 / 256
labels, distances = assign(r, rand(Float32, 32, 1000))
```
"""
function emeans_balanced(
        X::AbstractMatrix{<:Real},
        k::Integer;
        init = :rand,
        max_points_per_centroid::Union{Nothing, Integer} = nothing,
        capture_assignments::Bool = true,
        chunk_size::Union{Nothing, Integer} = nothing,
        centroid_block::Integer = CENTROID_BLOCK,
        rng::AbstractRNG = Random.default_rng(),
        display::Symbol = :none,
        kernels::Bool = false,
        kwargs...,
    )
    X = one_based(X)
    for key in keys(kwargs)
        key in BALANCED_KEYWORDS || throw(
            ArgumentError(
                "emeans_balanced has no keyword $key; the training keywords are " *
                    join(BALANCED_KEYWORDS, ", "),
            ),
        )
    end
    d, n = size(X)
    1 <= k <= n ||
        throw(ArgumentError("k must be between 1 and the number of points $n, got $k"))
    display in (:none, :final, :iter) ||
        throw(ArgumentError("display must be :none, :final or :iter, got :$display"))
    T = state_eltype(eltype(X))
    initial = initial_centers(init, X, k, rng)
    subset = training_subset(X, k, max_points_per_centroid, rng)
    trained = subset === nothing ? n : length(subset)
    st = BalancedEmeansState(
        d,
        k,
        trained;
        chunk_size,
        centroid_block,
        eltype = T,
        rng = Random.Xoshiro(rand(rng, UInt64)),
        backend = KA.get_backend(X),
        kernels,
        kwargs...,
    )
    return train!(
        st, X, initial, subset, rng, capture_assignments, chunk_size, kernels, display
    )
end

# The training loop, behind a function barrier (see `train!` for `EmeansState`).
function train!(
        st::BalancedEmeansState,
        X::AbstractMatrix{<:Real},
        initial,
        subset::Union{Nothing, Vector{Int}},
        rng::AbstractRNG,
        capture_assignments::Bool,
        chunk_size::Union{Nothing, Integer},
        kernels::Bool,
        display::Symbol,
    )
    n = size(X, 2)
    start_training!(st, initial)
    recipe = st.recipe
    trained = recipe.n
    display === :none || print_header(recipe)
    assignments = capture_assignments ? zeros(Int, n) : nothing
    batch, rows = recipe.batch_size, recipe.pass_rows
    order = Int[]
    for epoch in 1:(recipe.nepochs)
        order = Random.randperm(rng, trained)
        subset === nothing || (order = subset[order])
        capture = capture_assignments && epoch == recipe.nepochs
        for first in 1:batch:rows
            index = view(order, first:(first + batch - 1))
            codes = train_batch!(st, X, index)
            capture && assignments !== nothing && write_batch_labels_at_point_positions!(assignments, index, codes)
        end
        stat = finish_pass!(st)
        display === :iter && print_epoch(recipe, epoch, stat)
    end
    centers = finish_training!(st)
    counts = copy(st.pass_counts)
    if assignments !== nothing && rows < trained
        # The points the last pass skipped are routed with the final bias.
        tail = order[(rows + 1):end]
        labels, _ = assign_biased(centers, st.bias, X[:, tail]; chunk_size, kernels)
        labels = host_array(labels)
        @inbounds for i in eachindex(tail)
            assignments[tail[i]] = labels[i]
            counts[labels[i]] += 1
        end
    end
    result = BalancedEmeansResult(
        centers,
        copy(st.bias),
        assignments,
        counts,
        [s.objective for s in st.stats],
        st.stats,
        recipe,
        st.progress.nsplits,
        st.progress.ninplace,
        st.cap_stats,
    )
    display === :none || print_summary(result)
    return result
end

function print_header(recipe::BalancedRecipe)
    law = recipe.batch_law === nothing ? "batch given" : "$(recipe.batch_law) batch law"
    println(
        "balanced e-means: $(recipe.n) points in dimension $(recipe.d), ",
        "$(recipe.k) clusters, $(recipe.train_epochs) + $(recipe.polish_epochs) passes ",
        "(batch $(recipe.batch_size), alpha0 $(round(recipe.alpha0; sigdigits = 3)), $law)",
    )
    return nothing
end

function print_epoch(recipe::BalancedRecipe, epoch::Integer, stat::BalancedEpochStats)
    println(
        "  pass $epoch / $(recipe.nepochs) ($(stat.phase), ",
        "$(round(stat.time; digits = 2)) s): objective=$(stat.objective), ",
        "imbalance=$(round(stat.imbalance; digits = 4)), splits=$(stat.nsplits), ",
        "in place=$(stat.ninplace)",
    )
    return nothing
end

function print_summary(result::BalancedEmeansResult)
    stat = last(result.stats)
    println(
        "balanced e-means finished in $(round(stat.time; digits = 2)) s: last-pass ",
        "objective $(stat.objective), imbalance $(round(stat.imbalance; digits = 4)), ",
        "$(result.nsplits) splits, $(result.ninplace) revivals in place",
    )
    return nothing
end
