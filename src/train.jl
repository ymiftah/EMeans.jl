# One-call training on data held in memory.

"""
    emeans(X, k; kwargs...) -> EmeansResult

Cluster the columns of the `d×n` matrix `X` into `k` clusters with e-means.

e-means is a mini-batch replacement for Lloyd's k-means: each centroid is the
ratio of two exponential moving averages, of the sum and of the count of the
points it receives. The batch size and the step size are set from the problem
size; only the number of passes over the data, `nepochs`, usually needs
choosing.

# Keywords
- `nepochs=5`: passes over the data; may be fractional.
- `batch_law=:auto`: `:throughput`, `:quality` (a batch about 8 times
  smaller: lower error, more updates), or `:auto`, which picks `:quality` for
  `d ≤ $AUTO_QUALITY_MAX_D`.
- `batch_size`, `alpha0`: override the batch size and the initial step size.
- `init=:rand`: initial centroids. A seeding algorithm name or object of
  Clustering.jl (`:rand`, `:kmpp`, ...), a vector of `k` column indices, or a
  `d×k` matrix.
- `revival=:cost`: how clusters that receive too few points are revived, by
  splitting a busy cluster in two.
  - `:cost`: move a centroid when removing it costs less than splitting
    another cluster gains.
  - a number `τ`: move a centroid whose mass falls below `τ` times the mean.
  - `:none`: no revival.
- `spherical=false`: cluster by direction. Each point goes to the centroid of
  highest inner product and the centroids are kept on the unit sphere.
  Normalise the points to unit norm first: this is not checked, and with
  other norms long points weigh more and the objective is not a cosine one.
- `max_points_per_centroid`: when `X` has more than this many points per
  cluster, train on a random subset of `max_points_per_centroid * k` points.
  The other points get label 0. By default all points are used.
- `capture_assignments=true`: keep the label of each point from the last pass.
- `closing_handover=true`: after a cost-based revival in the last pass,
  relabel the points it concerns, so that each centroid is the mean of the
  points labelled with it. Needs `capture_assignments`. Without it, both
  centroids of such a split are the mean of the points they received after it.
- `chunk_size`: points assigned at once; affects memory and speed only.
- `centroid_block=$CENTROID_BLOCK`: centroids scored in one BLAS call; tiles
  the inner-product buffer on CPU and GPU to bound memory for large `k`,
  without changing the result.
- `rng`: random number generator for the initialisation, the shuffling and
  the revivals.
- `display=:none`: `:final` prints a summary, `:iter` one line per pass.

The model is `Float64` for `Float64` data and `Float32` otherwise.

# GPU arrays
Training runs where `X` lives. For a GPU array (`CuArray`, `MtlArray`, ...)
the model and the returned centroids are on that GPU; `X` is never copied to
another device. The labels and counts are returned on the host. On a GPU:

- the data is not checked for NaN or infinite values beyond what assignment
  detects;
- use `init=:rand` (the default), a vector of indices or a matrix: the other
  seeding algorithms of Clustering.jl index the data one element at a time.

# Examples
```julia
X = rand(Float32, 64, 200_000)
r = emeans(X, 500)
r.centers                     # 64×500
assignments(r)                # label of each point, from the last pass
labels, distances = assign(r, rand(Float32, 64, 1000))
```
"""
function emeans(
        X::AbstractMatrix{<:Real},
        k::Integer;
        nepochs::Real = 5,
        batch_law::Symbol = :auto,
        batch_size::Union{Nothing, Integer} = nothing,
        alpha0::Union{Nothing, Real} = nothing,
        init = :rand,
        revival::Union{Symbol, Real} = :cost,
        spherical::Bool = false,
        max_points_per_centroid::Union{Nothing, Integer} = nothing,
        capture_assignments::Bool = true,
        closing_handover::Bool = true,
        chunk_size::Union{Nothing, Integer} = nothing,
        centroid_block::Integer = CENTROID_BLOCK,
        rng::AbstractRNG = Random.default_rng(),
        display::Symbol = :none,
        kernels::Bool = false,
    )
    X = one_based(X)
    d, n = size(X)
    1 <= k <= n ||
        throw(ArgumentError("k must be between 1 and the number of points $n, got $k"))
    display in (:none, :final, :iter) ||
        throw(ArgumentError("display must be :none, :final or :iter, got :$display"))
    T = state_eltype(eltype(X))
    initial = initial_centers(init, X, k, rng)
    subset = training_subset(X, k, max_points_per_centroid, rng)
    trained = subset === nothing ? n : length(subset)
    st = EmeansState(
        d,
        k,
        trained;
        nepochs,
        batch_law,
        batch_size,
        alpha0,
        revival,
        chunk_size,
        centroid_block,
        eltype = T,
        rng = Random.Xoshiro(rand(rng, UInt64)),
        backend = KA.get_backend(X),
        kernels,
        spherical,
    )
    return train!(
        st, X, initial, subset, rng, capture_assignments, closing_handover, display
    )
end

# The training loop, written to be read from top to bottom. In outline:
#
#     centers ← k initial points
#     for each pass over the data, in a fresh random order:
#         for each mini-batch:
#             1. assign every point to its nearest centroid
#             2. accumulate the statistics of each cluster
#             3. move each centroid toward the mean of its points
#             4. every few steps, revive the clusters that are underused
#     centers ← mean of the points each centroid received in the last pass
#
# It sits behind a function barrier: it is compiled for the concrete type of
# the state, which `emeans` cannot infer from its keywords.
function train!(
        st::EmeansState,
        X::AbstractMatrix{<:Real},
        initial,
        subset::Union{Nothing, Vector{Int}},
        rng::AbstractRNG,
        capture_assignments::Bool,
        closing_handover::Bool,
        display::Symbol,
    )
    recipe = st.recipe
    k, batch_size = recipe.k, recipe.batch_size
    number_of_points, number_of_trained_points = size(X, 2), recipe.n
    number_of_passes = length(recipe.epoch_rows)
    display === :none || print_header(recipe)

    # centers ← k initial points; every centroid starts with a small mass.
    start_training!(st, initial)

    # Where the labels of the last pass are kept, when the caller wants them.
    # Label 0 marks a point that the last pass did not visit.
    labels_of_all_points = capture_assignments ? zeros(Int, number_of_points) : nothing
    labels_of_batch = capture_assignments ? Vector{Int}(undef, batch_size) : nothing
    # A cost-based revival in the last pass leaves some labels out of date.
    # To repair them at the end, the runner-up centroid of each point is kept.
    repair_labels = capture_assignments && closing_handover && st.revival === :cost
    runner_up_of_all_points = repair_labels ? zeros(Int32, number_of_points) : nothing
    runner_up_of_batch = repair_labels ? Vector{Int}(undef, batch_size) : nothing

    visiting_order = Int[]
    for (pass, points_in_pass) in enumerate(recipe.epoch_rows)
        # A fresh random order of the points for this pass.
        visiting_order = shuffled_visiting_order(rng, number_of_trained_points, subset)
        is_last_pass = pass == number_of_passes
        record_labels = capture_assignments && is_last_pass
        repair_labels && is_last_pass && (st.progress.handover = Handover(k))

        for batch_start in 1:batch_size:points_in_pass
            batch_stop = min(batch_start + batch_size - 1, points_in_pass)
            batch_columns = view(visiting_order, batch_start:batch_stop)

            # 1. Assign every point of the batch to its nearest centroid.
            # 2. Accumulate, for each cluster, the sum and the count of its
            #    points, and the statistics the revival needs.
            if record_labels && labels_of_all_points !== nothing && labels_of_batch !== nothing
                assign_batch_and_accumulate_statistics!(
                    st, X, batch_columns, labels_of_batch, runner_up_of_batch
                )
                write_batch_labels_at_point_positions!(
                    labels_of_all_points, batch_columns, labels_of_batch
                )
                revivals_of_last_pass = st.progress.handover
                if revivals_of_last_pass !== nothing &&
                        runner_up_of_all_points !== nothing && runner_up_of_batch !== nothing
                    write_batch_labels_at_point_positions!(
                        runner_up_of_all_points, batch_columns, runner_up_of_batch
                    )
                    revivals_of_last_pass.done += length(batch_columns)
                end
            else
                assign_batch_and_accumulate_statistics!(st, X, batch_columns, nothing)
            end

            # 3. Move each centroid toward the mean of its points in the
            #    batch; a centroid with more mass moves less.
            move_centroids_toward_batch_means!(st)

            # 4. Every few steps, revive the underused clusters by splitting
            #    busy ones in two.
            revive_underused_clusters_when_due!(st)
        end

        # Record the objective and the balance of the pass, and reset its totals.
        statistics_of_pass = finish_pass!(st)
        display === :iter && print_epoch(recipe, pass, statistics_of_pass)
    end

    # Bring the labels of the last pass up to date with the revivals that
    # happened during it, so that each centroid ends as the mean of the points
    # labelled with it.
    repair_statistics = if labels_of_all_points !== nothing && runner_up_of_all_points !== nothing
        repair_labels_of_clusters_revived_in_last_pass!(
            st,
            X,
            visiting_order,
            last(recipe.epoch_rows),
            labels_of_all_points,
            runner_up_of_all_points,
        )
    else
        nothing
    end

    # centers ← mean of the points each centroid received in the last pass.
    centers = finish_training!(st)

    result = EmeansResult(
        centers,
        labels_of_all_points,
        round.(Int, st.pass_counts),
        [s.objective for s in st.stats],
        st.stats,
        recipe,
        st.progress.nsplits,
        st.spherical,
        repair_statistics,
    )
    display === :none || print_summary(result)
    return result
end

"""
The points of one pass in a fresh random order: a permutation of
`1:number_of_trained_points`, or of the columns in `subset` when training on
a subset of the data.
"""
function shuffled_visiting_order(
        rng::AbstractRNG, number_of_trained_points::Integer, subset::Union{Nothing, Vector{Int}}
    )
    order = Random.randperm(rng, number_of_trained_points)
    return subset === nothing ? order : subset[order]
end

"""
    write_batch_labels_at_point_positions!(dest, index, labels)

Write the labels of one batch to the positions `index` of `dest`.
"""
function write_batch_labels_at_point_positions!(dest::AbstractVector, index, labels::AbstractVector)
    @inbounds for i in eachindex(index)
        dest[index[i]] = labels[i]
    end
    return dest
end

"""
Sorted columns to train on when `max_points_per_centroid` binds, or `nothing`
to train on all of them.
"""
function training_subset(X, k, max_points_per_centroid, rng)
    max_points_per_centroid === nothing && return nothing
    max_points_per_centroid >= 1 || throw(
        ArgumentError(
            "max_points_per_centroid must be positive, got $max_points_per_centroid"
        ),
    )
    limit = max_points_per_centroid * k
    size(X, 2) > limit || return nothing
    return sort!(initseeds(:rand, X, limit; rng))
end

function initial_centers(init::AbstractMatrix{<:Real}, X, k, rng)
    init = one_based(init)
    size(init) == (size(X, 1), k) || throw(
        DimensionMismatch(
            "initial centroids have size $(size(init)), expected $((size(X, 1), k))"
        ),
    )
    return init
end

function initial_centers(init::AbstractVector{<:Integer}, X, k, rng)
    length(init) == k ||
        throw(ArgumentError("init holds $(length(init)) indices, expected $k"))
    checkbounds(X, :, init)
    return X[:, init]
end

function initial_centers(init::Union{Symbol, SeedingAlgorithm}, X, k, rng)
    return X[:, initseeds(init, X, k; rng)]
end

function print_header(recipe::Recipe)
    law = recipe.batch_law === nothing ? "batch given" : "$(recipe.batch_law) batch law"
    println(
        "e-means: $(recipe.n) points in dimension $(recipe.d), $(recipe.k) clusters, ",
        "$(recipe.nepochs) passes (batch $(recipe.batch_size), ",
        "alpha0 $(round(recipe.alpha0; sigdigits = 3)), $law)",
    )
    return nothing
end

function print_epoch(recipe::Recipe, epoch::Integer, stat::EpochStats)
    println(
        "  pass $epoch / $(length(recipe.epoch_rows)) ",
        "($(recipe.epoch_rows[epoch]) points, $(round(stat.time; digits = 2)) s): ",
        "objective=$(stat.objective), imbalance=$(round(stat.imbalance; digits = 3)), ",
        "splits=$(stat.nsplits)",
    )
    return nothing
end

function print_summary(result::EmeansResult)
    stat = last(result.stats)
    println(
        "e-means finished in $(round(stat.time; digits = 2)) s: last-pass objective ",
        "$(stat.objective), $(result.nsplits) revivals",
    )
    return nothing
end
