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

What [`accumulate!`](@ref) returns: the number of points accumulated so far
for the current batch, their objective, and the labels of the points of the
last call. The sums and counts stay in the [`EmeansState`](@ref).
"""
struct BatchStats{L <: Union{Nothing, Vector{Int}}}
    n::Int
    objective::Float64
    labels::L
end

"""
    EmeansState(d, k, n; kwargs...)

State of one e-means run over `n` points of dimension `d` and `k` clusters,
for the caller-driven loop. Use [`emeans`](@ref) when the data fits in memory.

```julia
st = EmeansState(d, k, n)
begin!(st, initial_centers)                # d×k
for rows in st.recipe.epoch_rows           # points to supply in each pass
    # supply `rows` points in batches of st.recipe.batch_size (the last one
    # of a pass may be smaller), each point at most once per pass
    update!(st, accumulate!(st, batch))    # batch is d×m
    end_epoch!(st)
end
centers = finalize!(st)
```

A batch may be supplied in several `accumulate!` calls; pass the statistics of
the last call to `update!`. The caller loads and shuffles the points.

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
mutable struct EmeansState{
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
    const recipe::Recipe
    const revival::Symbol                # :cost, :mass or :none
    const unused_threshold::Float64      # mass rule only
    const rng::R
    const backend::B                     # where the arrays below live
    # Model: positions c_j and masses N_j.
    const centers::M
    const usage::V
    # Long-axis statistics: the accumulator U is axis_scale * axis_stats.
    # Present (type `M`) unless revival is off, then all three are `nothing`.
    const axis_stats::AX
    const cluster_axes::AX
    const batch_axis::AX
    axis_scale::Float64
    # Removal costs R (cost-based revival only) and their batch sums.
    const removal::RM
    const batch_removal::RM
    # Statistics of the batch being accumulated (Float64 for very large batches).
    const batch_sums::MA
    const batch_counts::VA
    const center_norms::V
    batch_objective::Float64
    pending::Int
    # Totals of the current pass. The counts live on the host.
    const pass_counts::Vector{Float64}
    pass_sums::Union{Nothing, M}          # last pass only, for the closing mean
    objective::Float64
    # Progress.
    phase::Symbol                        # :new, :running or :done
    step::Int
    epoch::Int                           # 1-based; length + 1 when all are done
    epoch_points::Int
    nsplits::Int
    splits_before::Int
    start_time::Float64
    const stats::Vector{EpochStats}
    const workspace::W
    # Set by `emeans` for the last pass, when it repairs labels after revivals.
    handover::Union{Nothing, Handover}
    # Spherical mode: unit directions of the centroids, refreshed on demand.
    const spherical::Bool
    const unit_centers::UC
    unit_valid::Bool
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
        1.0,
        removal,
        cost ? zeros_like(T, k) : nothing,
        batch_sums,
        batch_counts,
        zeros_like(T, k),
        0.0,
        0,
        zeros(Float64, k),
        nothing,
        0.0,
        :new,
        0,
        1,
        0,
        0,
        0,
        0.0,
        EpochStats[],
        workspace,
        nothing,
        spherical,
        unit_centers,
        false,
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
    return print(io, "EmeansState{$T}(d=$(r.d), k=$(r.k), n=$(r.n), phase=:$(st.phase))")
end

is_last_epoch(st::EmeansState) = st.epoch == length(st.recipe.epoch_rows)

"Points the next update expects: the batch size, or what is left of the pass."
function logical_batch_size(st::EmeansState)
    return min(st.recipe.batch_size, st.recipe.epoch_rows[st.epoch] - st.epoch_points)
end

function require_running(st::EmeansState)
    st.phase === :running && return nothing
    st.phase === :new && throw(ArgumentError("call begin! before training"))
    return throw(ArgumentError("this run is finished; create a new EmeansState"))
end

function start_epoch!(st::EmeansState{T}) where {T}
    st.epoch_points = 0
    st.splits_before = st.nsplits
    fill!(st.pass_counts, 0)
    st.objective = 0.0
    st.pass_sums =
        is_last_epoch(st) ? KA.zeros(st.backend, T, size(st.centers)...) : nothing
    return nothing
end

"""
    begin!(st::EmeansState, initial_centers)

Copy the `d×k` initial centroids into `st` and start the run.
"""
function begin!(st::EmeansState, initial_centers::AbstractMatrix{<:Real})
    st.phase === :new ||
        throw(ArgumentError("begin! was already called; create a new EmeansState"))
    size(initial_centers) == size(st.centers) || throw(
        DimensionMismatch(
            "initial centroids have size $(size(initial_centers)), " *
                "expected $(size(st.centers))",
        ),
    )
    copyto!(st.centers, centers_on(st.backend, eltype(st), initial_centers))
    st.spherical && normalize_columns!(st.centers, st.centers)
    st.phase = :running
    start_epoch!(st)
    st.start_time = time()
    return st
end

"""
    accumulate!(st::EmeansState, X) -> BatchStats

Assign the columns of `X` to the current centroids and add them to the
statistics of the current batch. Call [`update!`](@ref) once the batch holds
`st.recipe.batch_size` points (or the remainder of the pass).

The returned `labels` are those of the columns of `X`.
"""
function Base.accumulate!(st::EmeansState, X::AbstractMatrix{<:Real})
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
    accumulate_points!(st, X, axes(X, 2), labels)
    return BatchStats(st.pending, st.batch_objective, labels)
end

"""
Accumulate the columns `index` of `X`. With `labels_out`, write the label of
`X[:, index[i]]` to `labels_out[i]`; with `second_out`, its second-nearest
centroid (cost-based revival only).
"""
function accumulate_points!(
        st::EmeansState,
        X::AbstractMatrix,
        index,
        labels_out::Union{Nothing, AbstractVector},
        second_out::Union{Nothing, AbstractVector} = nothing,
    )
    st.epoch <= length(st.recipe.epoch_rows) ||
        throw(ArgumentError("all passes are complete; call finalize!"))
    m = length(index)
    expected = logical_batch_size(st)
    expected > 0 || throw(ArgumentError("the pass is complete; call end_epoch!"))
    st.pending + m <= expected || throw(
        ArgumentError(
            "the batch would hold $(st.pending + m) points, more than the " *
                "$expected expected",
        ),
    )
    if st.pending == 0
        if st.workspace isa KernelWorkspace
            fill!(st.workspace.host_batch_counts, 0)
        end
        st.batch_objective = 0.0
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
            st.batch_objective +=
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
        if st.pending == 0
            fill!(st.batch_sums, 0)
            fill!(st.batch_counts, 0)
            ws isa KernelWorkspace && fill!(ws.host_batch_counts, 0)
            st.batch_axis === nothing || fill!(st.batch_axis, 0)
            st.batch_removal === nothing || fill!(st.batch_removal, 0)
            st.batch_objective = 0.0
        end
        rethrow()
    end
    st.pending += m
    return nothing
end

"""
    update!(st::EmeansState, stats::BatchStats)

Apply the statistics of one complete batch to the centroids, then revive
unused clusters when a check is due.
"""
function update!(st::EmeansState, stats::BatchStats)
    require_running(st)
    stats.n == st.pending ||
        throw(ArgumentError("these statistics are not those of the current batch"))
    return update!(st)
end

function update!(st::EmeansState)
    expected = logical_batch_size(st)
    st.pending == expected ||
        throw(ArgumentError("the batch holds $(st.pending) points, expected $expected"))
    alpha = scheduled_alpha(st.recipe, st.step)
    apply_statistics!(st, alpha)
    if st.revival !== :none && (st.step + 1) % CHECK_UNUSED_EVERY == 0
        revive_unused!(st)
    end
    st.unit_valid = false
    st.step += 1
    st.epoch_points += expected
    st.pending = 0
    return st
end

"""
    step!(st::EmeansState, X) -> labels

Train on one complete batch: `update!(st, accumulate!(st, X))`. Returns the
labels of the columns of `X`.
"""
function step!(st::EmeansState, X::AbstractMatrix{<:Real})
    stats = accumulate!(st, X)
    update!(st, stats)
    return stats.labels
end

"""
    end_epoch!(st::EmeansState) -> EpochStats

Finish a pass once all its points were supplied, and record its statistics.
"""
function end_epoch!(st::EmeansState)
    require_running(st)
    st.epoch <= length(st.recipe.epoch_rows) ||
        throw(ArgumentError("all passes are complete; call finalize!"))
    rows = st.recipe.epoch_rows[st.epoch]
    (st.epoch_points == rows && st.pending == 0) || throw(
        ArgumentError(
            "the pass received $(st.epoch_points + st.pending) updated or " *
                "pending points, expected $rows updated",
        ),
    )
    imbalance = st.recipe.k * sum(abs2, st.pass_counts) / (Float64(rows)^2)
    stat = EpochStats(
        st.objective, time() - st.start_time, imbalance, st.nsplits - st.splits_before
    )
    push!(st.stats, stat)
    if is_last_epoch(st)
        st.epoch += 1
    else
        st.epoch += 1
        start_epoch!(st)
    end
    return stat
end

"""
    finalize!(st::EmeansState) -> AbstractMatrix

Finish the run and return the `d×k` centroids. Each centroid that received
points in the last pass becomes their exact mean; the others keep their
running position. In spherical mode the result is rescaled to unit norm.
"""
function finalize!(st::EmeansState{T}) where {T}
    st.phase === :done && return st.centers
    require_running(st)
    st.epoch > length(st.recipe.epoch_rows) ||
        throw(ArgumentError("finalize! needs every pass finished by end_epoch!"))
    counts = reshape(to_backend(st.backend, T.(st.pass_counts)), 1, :)
    sums = something(st.pass_sums)
    st.centers .= ifelse.(counts .> 0, sums ./ max.(counts, one(T)), st.centers)
    st.spherical && normalize_columns!(st.centers, st.centers)
    st.phase = :done
    return st.centers
end
