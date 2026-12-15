# Training state and the caller-driven loop.

"""
    EpochStats

Statistics of one pass over the data.

# Fields
- `objective`: sum of squared distances, measured while the centroids move.
- `time`: seconds since the start of training.
- `imbalance`: `k · Σ counts² / rows²`; 1 for perfectly even clusters.
- `nsplits`: clusters revived during the pass.
"""
struct EpochStats
    objective::Float64
    time::Float64
    imbalance::Float64
    nsplits::Int
end

"""
    BatchStats

What [`assign_batch_and_accumulate_statistics!`](@ref) returns: the number of points accumulated so far
for the current batch, their objective, and the labels of the points of the
last call. The sums and counts stay in the [`EmeansState`](@ref).
"""
struct BatchStats{L <: Union{Nothing, Vector{Int}}}
    n::Int
    objective::Float64
    labels::L
end

"""
The part of an [`EmeansState`](@ref) that is reassigned as a run advances:
counters, running totals and the records of the last pass. Everything else in
the state is bound once; its arrays are updated in place.
"""
mutable struct EmeansProgress{M}
    phase::Symbol                        # :new, :running or :done
    step::Int
    epoch::Int                           # 1-based; length + 1 when all are done
    epoch_points::Int
    start_time::Float64
    # The batch being accumulated.
    pending::Int
    batch_objective::Float64
    # Totals of the current pass.
    objective::Float64
    pass_sums::Union{Nothing, M}         # last pass only, for the closing mean
    # Revivals.
    nsplits::Int
    splits_before::Int
    axis_scale::Float64                  # the accumulator U is axis_scale * axis_stats
    # Whether the batch just applied is one after which underused clusters are
    # revived, and `revive_underused_clusters_when_due!` has not run yet.
    revival_check_due::Bool
    # Set by `emeans` for the last pass, when it repairs labels after revivals.
    handover::Union{Nothing, Handover}
    # Spherical mode: whether `unit_centers` matches `centers`.
    unit_valid::Bool
    # The only constructor: a run that has not begun.
    function EmeansProgress{M}() where {M}
        return new{M}(:new, 0, 1, 0, 0.0, 0, 0.0, 0.0, nothing, 0, 0, 1.0, false, nothing, false)
    end
end

"""
    EmeansState(d, k, n; kwargs...)

State of one e-means run over `n` points of dimension `d` and `k` clusters,
for the caller-driven loop. Use [`emeans`](@ref) when the data fits in memory.

```julia
st = EmeansState(d, k, n)
start_training!(st, initial_centers)                # d×k
for rows in st.recipe.epoch_rows           # points to supply in each pass
    # supply `rows` points in batches of st.recipe.batch_size (the last one
    # of a pass may be smaller), each point at most once per pass
    train_on_batch!(st, batch)             # batch is d×m
    finish_pass!(st)
end
centers = finish_training!(st)
```

`train_on_batch!` runs the four steps of the algorithm on one batch:

```julia
statistics = assign_batch_and_accumulate_statistics!(st, batch)   # steps 1 and 2
move_centroids_toward_batch_means!(st, statistics)                # step 3
revive_underused_clusters_when_due!(st)                           # step 4
```

A batch too large for memory may be supplied in several
`assign_batch_and_accumulate_statistics!` calls; pass the statistics of the
last call to `move_centroids_toward_batch_means!`. The caller loads and shuffles the points.

# Keywords
- `nepochs`, `batch_law`, `batch_size`, `alpha0`: see [`Recipe`](@ref).
- `revival`: `:cost` (default), `:none`, or a mass threshold; see
  [`emeans`](@ref).
- `chunk_size`: points assigned at once; affects memory and speed only.
- `centroid_block=$CENTROID_BLOCK`: centroids scored in one BLAS call; tiles
  the inner-product buffer on CPU and GPU for large `k`.
- `spherical`: cluster by direction; see [`emeans`](@ref).
- `eltype`: float type of the model, `Float32` (default) or `Float64`.
- `backend`: the KernelAbstractions.jl backend holding the model, by default
  the CPU. Batches must live on the same backend; use
  `KernelAbstractions.get_backend(X)` for the backend of an array.
- `kernels`: run the KernelAbstractions.jl kernels on the CPU too, in place of
  the threaded host code. For testing.
- `rng`: random number generator for revivals.
"""
struct EmeansState{
        T <: AbstractFloat,
        A <: AbstractFloat,
        R <: AbstractRNG,
        B,
        M <: AbstractMatrix{T},
        V <: AbstractVector{T},
        MA <: AbstractMatrix{A},
        VA <: AbstractVector{A},
        W <: AbstractWorkspace{T},
        AX <: Union{Nothing, M},
        RM <: Union{Nothing, V},
        UC <: Union{Nothing, M},
    }
    recipe::Recipe
    revival::Symbol                # :cost, :mass or :none
    unused_threshold::Float64      # mass rule only
    rng::R
    backend::B                     # where the arrays below live
    # Model: positions c_j and masses N_j.
    centers::M
    usage::V
    # Long-axis statistics: the accumulator U is progress.axis_scale * axis_stats.
    # Present (type `M`) unless revival is off, then all three are `nothing`.
    axis_stats::AX
    cluster_axes::AX
    batch_axis::AX
    # Removal costs R (cost-based revival only) and their batch sums.
    removal::RM
    batch_removal::RM
    # Statistics of the batch being accumulated (Float64 for very large batches).
    batch_sums::MA
    batch_counts::VA
    center_norms::V
    # Totals of the current pass. The counts live on the host.
    pass_counts::Vector{Float64}
    stats::Vector{EpochStats}
    workspace::W
    # Spherical mode: unit directions of the centroids, refreshed on demand.
    spherical::Bool
    unit_centers::UC
    # Counters and totals: the only part that is reassigned.
    progress::EmeansProgress{M}
end

function EmeansState(
        d::Integer,
        k::Integer,
        n::Integer;
        nepochs::Real = 5,
        batch_law::Symbol = :auto,
        batch_size::Union{Nothing, Integer} = nothing,
        alpha0::Union{Nothing, Real} = nothing,
        revival::Union{Symbol, Real} = :cost,
        chunk_size::Union{Nothing, Integer} = nothing,
        centroid_block::Integer = CENTROID_BLOCK,
        eltype::Type{<:AbstractFloat} = Float32,
        rng::AbstractRNG = Random.default_rng(),
        backend = KA.CPU(),
        kernels::Bool = false,
        spherical::Bool = false,
    )
    T = eltype
    T in (Float32, Float64) || throw(ArgumentError("eltype must be Float32 or Float64"))
    recipe = Recipe(n, d, k; nepochs, batch_law, batch_size, alpha0)
    mode, threshold = resolve_revival(revival, k)
    A = recipe.batch_size > FLOAT32_COUNT_LIMIT ? Float64 : T
    track = mode !== :none
    cost = mode === :cost
    zeros_like(S, dims...) = KA.zeros(backend, S, dims...)
    centers = zeros_like(T, d, k)
    usage = fill!(zeros_like(T, k), T(INIT_USAGE))
    batch_sums = zeros_like(A, d, k)
    batch_counts = zeros_like(A, k)
    workspace = make_workspace(
        T, backend, kernels, d, k, chunk_size; centroid_block, max_points = recipe.batch_size
    )
    cluster_axes = track ? to_backend(backend, random_unit_columns(rng, T, d, k)) : nothing
    removal = cost ? zeros_like(T, k) : nothing
    unit_centers = spherical ? zeros_like(T, d, k) : nothing
    return EmeansState{
        T,
        A,
        typeof(rng),
        typeof(backend),
        typeof(centers),
        typeof(usage),
        typeof(batch_sums),
        typeof(batch_counts),
        typeof(workspace),
        typeof(cluster_axes),
        typeof(removal),
        typeof(unit_centers),
    }(
        recipe,
        mode,
        threshold,
        rng,
        backend,
        centers,
        usage,
        track ? zeros_like(T, d, k) : nothing,
        cluster_axes,
        track ? zeros_like(T, d, k) : nothing,
        removal,
        cost ? zeros_like(T, k) : nothing,
        batch_sums,
        batch_counts,
        zeros_like(T, k),
        zeros(Float64, k),
        EpochStats[],
        workspace,
        spherical,
        unit_centers,
        EmeansProgress{typeof(centers)}(),
    )
end

"""
Resolve the `revival` keyword to `(mode, mass_threshold)`. Cost-based revival
needs a second-nearest centroid, so a single cluster has no revival.
"""
function resolve_revival(revival::Symbol, k::Integer)
    revival === :none && return :none, 0.0
    revival === :cost && return (k > 1 ? :cost : :none), 0.0
    return throw(
        ArgumentError(
            "revival must be :cost, :none or a non-negative number, got :$revival"
        ),
    )
end

function resolve_revival(revival::Real, k::Integer)
    (!(revival isa Bool) && isfinite(revival) && revival >= 0) || throw(
        ArgumentError(
            "revival must be :cost, :none or a non-negative number, got $revival"
        ),
    )
    return (revival > 0 ? :mass : :none), Float64(revival)
end

function random_unit_columns(rng::AbstractRNG, ::Type{T}, d::Integer, k::Integer) where {T}
    A = randn(rng, Float64, d, k)
    for col in eachcol(A)
        col ./= norm(col)
    end
    return convert(Matrix{T}, A)
end

Base.eltype(::EmeansState{T}) where {T} = T

function Base.show(io::IO, st::EmeansState{T}) where {T}
    r = st.recipe
    return print(io, "EmeansState{$T}(d=$(r.d), k=$(r.k), n=$(r.n), phase=:$(st.progress.phase))")
end

is_last_epoch(st::EmeansState) = st.progress.epoch == length(st.recipe.epoch_rows)

"Points the next update expects: the batch size, or what is left of the pass."
function logical_batch_size(st::EmeansState)
    return min(st.recipe.batch_size, st.recipe.epoch_rows[st.progress.epoch] - st.progress.epoch_points)
end

function require_running(st::EmeansState)
    st.progress.phase === :running && return nothing
    st.progress.phase === :new && throw(ArgumentError("call start_training! before training"))
    return throw(ArgumentError("this run is finished; create a new EmeansState"))
end

"Zero the totals of the pass; in the last pass, start the sums of the closing mean."
function reset_totals_for_new_pass!(st::EmeansState{T}) where {T}
    st.progress.epoch_points = 0
    st.progress.splits_before = st.progress.nsplits
    fill!(st.pass_counts, 0)
    st.progress.objective = 0.0
    st.progress.pass_sums =
        is_last_epoch(st) ? KA.zeros(st.backend, T, size(st.centers)...) : nothing
    return nothing
end

"""
    start_training!(st::EmeansState, initial_centers)

Copy the `d×k` initial centroids into `st` and start the run.
"""
function start_training!(st::EmeansState, initial_centers::AbstractMatrix{<:Real})
    st.progress.phase === :new ||
        throw(ArgumentError("start_training! was already called; create a new EmeansState"))
    size(initial_centers) == size(st.centers) || throw(
        DimensionMismatch(
            "initial centroids have size $(size(initial_centers)), " *
                "expected $(size(st.centers))",
        ),
    )
    copyto!(st.centers, centers_on(st.backend, eltype(st), initial_centers))
    st.spherical && normalize_columns!(st.centers, st.centers)
    st.progress.phase = :running
    reset_totals_for_new_pass!(st)
    st.progress.start_time = time()
    return st
end

"""
    assign_batch_and_accumulate_statistics!(st::EmeansState, X) -> BatchStats

Assign the columns of `X` to the current centroids and add them to the
statistics of the current batch (steps 1 and 2 of the algorithm). Call
[`move_centroids_toward_batch_means!`](@ref) once the batch holds
`st.recipe.batch_size` points (or the remainder of the pass).

The returned `labels` are those of the columns of `X`.
"""
function assign_batch_and_accumulate_statistics!(st::EmeansState, X::AbstractMatrix{<:Real})
    require_running(st)
    X = one_based(X)
    size(X, 1) == st.recipe.d ||
        throw(DimensionMismatch("X has dimension $(size(X, 1)), expected $(st.recipe.d)"))
    KA.get_backend(X) == st.backend || throw(
        ArgumentError(
            "the batch is on $(KA.get_backend(X)), the model on $(st.backend); " *
                "move the batch first",
        ),
    )
    labels = Vector{Int}(undef, size(X, 2))
    assign_batch_and_accumulate_statistics!(st, X, axes(X, 2), labels)
    return BatchStats(st.progress.pending, st.progress.batch_objective, labels)
end

"""
Steps 1 and 2 of the training loop, for the columns `index` of `X`: assign
each point to its nearest centroid, then add it to the sum and count of that
cluster and to the statistics the revival needs. With `labels_out`, write the label of
`X[:, index[i]]` to `labels_out[i]`; with `second_out`, its second-nearest
centroid (cost-based revival only).
"""
function assign_batch_and_accumulate_statistics!(
        st::EmeansState,
        X::AbstractMatrix,
        index,
        labels_out::Union{Nothing, AbstractVector},
        second_out::Union{Nothing, AbstractVector} = nothing,
    )
    st.progress.epoch <= length(st.recipe.epoch_rows) ||
        throw(ArgumentError("all passes are complete; call finish_training!"))
    require_revival_check_done(st)
    m = length(index)
    expected = logical_batch_size(st)
    expected > 0 || throw(ArgumentError("the pass is complete; call finish_pass!"))
    st.progress.pending + m <= expected || throw(
        ArgumentError(
            "the batch would hold $(st.progress.pending + m) points, more than the " *
                "$expected expected",
        ),
    )
    if st.progress.pending == 0
        if st.workspace isa KernelWorkspace
            fill!(st.workspace.host_batch_counts, 0)
        end
        st.progress.batch_objective = 0.0
        # Spherical scores are −2⟨x, c⟩: no centroid norm.
        st.spherical || column_norms!(st.center_norms, st.centers)
    end
    centers = readout(st)
    ws = st.workspace
    chunk = chunk_length(ws)
    cost = st.revival === :cost
    try
        for first in 1:chunk:m
            len = min(chunk, m - first + 1)
            load_points!(ws, X, index, first, len)
            assign_block!(ws, len, centers, st.center_norms; second = cost, raw = st.spherical)
            # In spherical mode the objective is Σ (2 − 2⟨x, c⟩).
            st.progress.batch_objective +=
                block_objective(ws, len) + (st.spherical ? 2.0 * len : 0.0)
            labels_out === nothing || copyto!(labels_out, first, labels_host(ws), 1, len)
            second_out === nothing || copyto!(second_out, first, ws.second_labels, 1, len)
            accumulate_loaded!(
                ws,
                len,
                st.batch_sums,
                st.batch_counts,
                st.batch_axis,
                st.centers,
                st.cluster_axes,
                st.batch_removal,
            )
        end
    catch
        # A later chunk threw after earlier chunks already wrote to the batch
        # buffers; reset them if this call started a fresh batch so partial
        # sums never leak into a subsequent batch.
        if st.progress.pending == 0
            fill!(st.batch_sums, 0)
            fill!(st.batch_counts, 0)
            ws isa KernelWorkspace && fill!(ws.host_batch_counts, 0)
            st.batch_axis === nothing || fill!(st.batch_axis, 0)
            st.batch_removal === nothing || fill!(st.batch_removal, 0)
            st.progress.batch_objective = 0.0
        end
        rethrow()
    end
    st.progress.pending += m
    return nothing
end

"""
    move_centroids_toward_batch_means!(st::EmeansState, stats::BatchStats)

Step 3 of the algorithm: move each centroid toward the mean of the points it
received in the batch. A centroid with more mass moves less, and the step
size shrinks as training advances. The batch must be complete.

Call [`revive_underused_clusters_when_due!`](@ref) next.
"""
function move_centroids_toward_batch_means!(st::EmeansState, stats::BatchStats)
    require_running(st)
    stats.n == st.progress.pending ||
        throw(ArgumentError("these statistics are not those of the current batch"))
    return move_centroids_toward_batch_means!(st)
end

function move_centroids_toward_batch_means!(st::EmeansState)
    expected = logical_batch_size(st)
    st.progress.pending == expected || throw(
        ArgumentError("the batch holds $(st.progress.pending) points, expected $expected")
    )
    step_size = scheduled_alpha(st.recipe, st.progress.step)
    apply_moving_average_update_to_centroids!(st, step_size)
    # Underused clusters are looked for every `CHECK_UNUSED_EVERY` batches.
    st.progress.revival_check_due =
        st.revival !== :none && (st.progress.step + 1) % CHECK_UNUSED_EVERY == 0
    # The batch is consumed: the next points start a new one.
    st.progress.unit_valid = false
    st.progress.step += 1
    st.progress.epoch_points += expected
    st.progress.pending = 0
    return st
end

"""
    revive_underused_clusters_when_due!(st::EmeansState) -> Int

Step 4 of the algorithm, to call after every
[`move_centroids_toward_batch_means!`](@ref): every few batches, give the
clusters that are underused a new position, by splitting busy clusters in
two. Returns the number of clusters revived, 0 when no check was due.
"""
function revive_underused_clusters_when_due!(st::EmeansState)
    require_running(st)
    st.progress.revival_check_due || return 0
    st.progress.revival_check_due = false
    revived = revive_underused_clusters_by_splitting!(st)
    st.progress.unit_valid = false
    return revived
end

function require_revival_check_done(st::EmeansState)
    st.progress.revival_check_due && throw(
        ArgumentError("call revive_underused_clusters_when_due! after updating the centroids")
    )
    return nothing
end

"""
    train_on_batch!(st::EmeansState, X) -> labels

Train on one complete batch, the columns of `X`: assign the points and
accumulate the statistics of each cluster, move the centroids, and revive
underused clusters when a check is due. Returns the labels of the columns of
`X`.
"""
function train_on_batch!(st::EmeansState, X::AbstractMatrix{<:Real})
    statistics = assign_batch_and_accumulate_statistics!(st, X)    # steps 1 and 2
    move_centroids_toward_batch_means!(st, statistics)             # step 3
    revive_underused_clusters_when_due!(st)                        # step 4
    return statistics.labels
end

"""
    finish_pass!(st::EmeansState) -> EpochStats

Finish a pass once all its points were supplied, and record its statistics.
"""
function finish_pass!(st::EmeansState)
    require_running(st)
    require_revival_check_done(st)
    st.progress.epoch <= length(st.recipe.epoch_rows) ||
        throw(ArgumentError("all passes are complete; call finish_training!"))
    rows = st.recipe.epoch_rows[st.progress.epoch]
    (st.progress.epoch_points == rows && st.progress.pending == 0) || throw(
        ArgumentError(
            "the pass received $(st.progress.epoch_points + st.progress.pending) updated or " *
                "pending points, expected $rows updated",
        ),
    )
    imbalance = st.recipe.k * sum(abs2, st.pass_counts) / (Float64(rows)^2)
    stat = EpochStats(
        st.progress.objective, time() - st.progress.start_time, imbalance, st.progress.nsplits - st.progress.splits_before
    )
    push!(st.stats, stat)
    if is_last_epoch(st)
        st.progress.epoch += 1
    else
        st.progress.epoch += 1
        reset_totals_for_new_pass!(st)
    end
    return stat
end

"""
    finish_training!(st::EmeansState) -> AbstractMatrix

Finish the run and return the `d×k` centroids. Each centroid that received
points in the last pass becomes their exact mean; the others keep their
running position. In spherical mode the result is rescaled to unit norm.
"""
function finish_training!(st::EmeansState{T}) where {T}
    st.progress.phase === :done && return st.centers
    require_running(st)
    st.progress.epoch > length(st.recipe.epoch_rows) ||
        throw(ArgumentError("finish_training! needs every pass finished by finish_pass!"))
    set_centroids_to_mean_of_last_pass_points!(st)
    st.spherical && normalize_columns!(st.centers, st.centers)
    st.progress.phase = :done
    return st.centers
end

"""
The closing step: each centroid that received points in the last pass becomes
their exact mean, in place of its running average. The others keep their
position.
"""
function set_centroids_to_mean_of_last_pass_points!(st::EmeansState{T}) where {T}
    counts = reshape(to_backend(st.backend, T.(st.pass_counts)), 1, :)
    sums = something(st.progress.pass_sums)
    st.centers .= ifelse.(counts .> 0, sums ./ max.(counts, one(T)), st.centers)
    return st.centers
end
