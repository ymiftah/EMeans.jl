# Training state of balanced e-means.

"""
    BalancedEpochStats

Statistics of one pass of balanced training.

# Fields
- `objective`: sum of squared distances (bias not included) of the points of
  the pass to the centroids they were given to.
- `time`: seconds since the start of training.
- `imbalance`: `k · Σ counts² / rows²`; 1 for perfectly even clusters.
- `nsplits`: clusters revived by a split during the pass.
- `ninplace`: clusters revived in place during the pass.
- `phase`: `:train` or `:polish`.
"""
struct BalancedEpochStats
    objective::Float64
    time::Float64
    imbalance::Float64
    nsplits::Int
    ninplace::Int
    phase::Symbol
end

"""
    CapStats

Counters of the capacity cap over a run.

# Fields
- `steps`: batches where the cap was active and below the batch size.
- `moved`: points sent to their runner-up by the first pass.
- `evicted`: points moved again by a repair round.
- `rounds`: repair rounds that moved a point.
- `left_over`: batches that ended with a cluster above the cap.
"""
mutable struct CapStats
    steps::Int
    moved::Int
    evicted::Int
    rounds::Int
    left_over::Int
end

"""
The part of a [`BalancedEmeansState`](@ref) that is reassigned as a run
advances. Everything else in the state is bound once; its arrays are updated
in place.
"""
mutable struct BalancedProgress
    phase::Symbol                   # :new, :running or :done
    step::Int
    epoch::Int
    epoch_points::Int
    start_time::Float64
    objective::Float64              # total of the current pass
    distance_scale::Float64         # NaN until the first batch sets the scale
    # Revivals.
    nsplits::Int
    ninplace::Int
    splits_before::Int
    inplace_before::Int
end

BalancedProgress() = BalancedProgress(:new, 0, 1, 0, 0.0, 0.0, NaN, 0, 0, 0, 0)

"""
    BalancedEmeansState(d, k, n; kwargs...)

State of one balanced e-means run over `n` points of dimension `d` and `k`
clusters, for the caller-driven loop. Use [`emeans_balanced`](@ref) when the
data fits in memory.

```julia
st = BalancedEmeansState(d, k, n)
start_training!(st, initial_centers)                 # d×k
for pass in 1:st.recipe.nepochs
    for _ in 1:st.recipe.steps_per_pass
        labels = train_on_batch!(st, batch)           # d×batch_size, a fresh batch
    end
    finish_pass!(st)
end
centers = finish_training!(st)
st.bias                                     # the bias of each cluster
```

Every batch holds exactly `st.recipe.batch_size` points: the capacity cap
ranks the points of a whole batch. A pass supplies
`st.recipe.steps_per_pass` batches of points drawn without repetition, in a
fresh random order; the points left over are skipped.

The keywords are the settings of [`emeans_balanced`](@ref), plus `eltype`,
`backend` and `kernels` as in [`EmeansState`](@ref).
"""
struct BalancedEmeansState{
        T <: AbstractFloat,
        A <: AbstractFloat,
        R <: AbstractRNG,
        B,
        M <: AbstractMatrix{T},
        V <: AbstractVector{T},
        MA <: AbstractMatrix{A},
        VA <: AbstractVector{A},
        W <: AbstractWorkspace{T},
    }
    recipe::BalancedRecipe
    rng::R
    backend::B
    # Model: positions and masses on the backend, bias on the host.
    centers::M
    usage::V
    bias::Vector{T}
    lam::Vector{T}
    mu::Vector{T}
    # Statistics of the batch.
    batch_sums::MA
    batch_counts::VA
    center_norms::V           # ‖c_j‖² + max(b) − b_j, or +Inf when masked
    host_norms::Vector{T}
    # Labels and scores of the batch, on the host.
    codes::Vector{Int}
    second::Vector{Int}
    score::Vector{T}
    second_score::Vector{T}
    arrived::Vector{Bool}
    full::Vector{Bool}
    # Totals of the current pass.
    pass_counts::Vector{Int}
    stats::Vector{BalancedEpochStats}
    cap_stats::CapStats
    cap_ws::CapWorkspace{T}
    workspace::W
    # The repair rounds search here, so `workspace` keeps the batch loaded;
    # `nothing` when the cap has no repair round.
    repair_workspace::Union{Nothing, W}
    # Counters and totals: the only part that is reassigned.
    progress::BalancedProgress
end

"""
Largest chunk of the repair workspace: the repair rounds search only the
points evicted by the cap, usually a small part of the batch.
"""
const REPAIR_CHUNK = 4096

"Largest inner-product buffer of the repair workspace, in elements."
const REPAIR_GRAM_BUDGET = GRAM_BUDGET ÷ 16

"""
Chunk of the repair workspace: at most `REPAIR_CHUNK` points, the batch, the
`chunk_size` given, and what keeps its inner products within
`REPAIR_GRAM_BUDGET` elements.
"""
function repair_chunk(batch, k, centroid_block, chunk_size)
    limit = chunk_size === nothing ? Int(batch) : min(Int(batch), Int(chunk_size))
    block = min(Int(k), Int(centroid_block))
    return max(1, min(limit, REPAIR_CHUNK, REPAIR_GRAM_BUDGET ÷ block))
end

function BalancedEmeansState(
        d::Integer,
        k::Integer,
        n::Integer;
        chunk_size::Union{Nothing, Integer} = nothing,
        centroid_block::Integer = CENTROID_BLOCK,
        eltype::Type{<:AbstractFloat} = Float32,
        rng::AbstractRNG = Random.default_rng(),
        backend = KA.CPU(),
        kernels::Bool = false,
        kwargs...,
    )
    T = eltype
    T in (Float32, Float64) || throw(ArgumentError("eltype must be Float32 or Float64"))
    recipe = BalancedRecipe(n, d, k; kwargs...)
    batch = recipe.batch_size
    A = batch > FLOAT32_COUNT_LIMIT ? Float64 : T
    centers = KA.zeros(backend, T, d, k)
    usage = fill!(KA.zeros(backend, T, k), T(INIT_USAGE))
    batch_sums = KA.zeros(backend, A, d, k)
    batch_counts = KA.zeros(backend, A, k)
    workspace = make_workspace(
        T, backend, kernels, d, k, chunk_size; centroid_block, max_points = batch
    )
    repair_workspace = if recipe.cap && recipe.cap_rounds > 0
        make_workspace(
            T, backend, kernels, d, k, repair_chunk(batch, k, centroid_block, chunk_size);
            centroid_block,
        )
    else
        nothing
    end
    return BalancedEmeansState{
        T,
        A,
        typeof(rng),
        typeof(backend),
        typeof(centers),
        typeof(usage),
        typeof(batch_sums),
        typeof(batch_counts),
        typeof(workspace),
    }(
        recipe,
        rng,
        backend,
        centers,
        usage,
        zeros(T, k),
        zeros(T, k),
        zeros(T, k),
        batch_sums,
        batch_counts,
        KA.zeros(backend, T, k),
        zeros(T, k),
        zeros(Int, batch),
        zeros(Int, batch),
        zeros(T, batch),
        zeros(T, batch),
        zeros(Bool, batch),
        zeros(Bool, k),
        zeros(Int, k),
        BalancedEpochStats[],
        CapStats(0, 0, 0, 0, 0),
        CapWorkspace{T}(
            k, batch, repair_workspace === nothing ? 0 : chunk_length(repair_workspace)
        ),
        workspace,
        repair_workspace,
        BalancedProgress(),
    )
end

Base.eltype(::BalancedEmeansState{T}) where {T} = T

function Base.show(io::IO, st::BalancedEmeansState{T}) where {T}
    r = st.recipe
    return print(
        io, "BalancedEmeansState{$T}(d=$(r.d), k=$(r.k), n=$(r.n), phase=:$(st.progress.phase))"
    )
end

function require_running(st::BalancedEmeansState)
    st.progress.phase === :running && return nothing
    st.progress.phase === :new && throw(ArgumentError("call start_training! before training"))
    return throw(ArgumentError("this run is finished; create a new BalancedEmeansState"))
end

function reset_totals_for_new_pass!(st::BalancedEmeansState)
    st.progress.epoch_points = 0
    st.progress.splits_before = st.progress.nsplits
    st.progress.inplace_before = st.progress.ninplace
    fill!(st.pass_counts, 0)
    st.progress.objective = 0.0
    return nothing
end

"""
    start_training!(st::BalancedEmeansState, initial_centers)

Copy the `d×k` initial centroids into `st` and start the run.
"""
function start_training!(st::BalancedEmeansState, initial_centers::AbstractMatrix{<:Real})
    st.progress.phase === :new ||
        throw(ArgumentError("start_training! was already called; create a new BalancedEmeansState"))
    size(initial_centers) == size(st.centers) || throw(
        DimensionMismatch(
            "initial centroids have size $(size(initial_centers)), " *
                "expected $(size(st.centers))",
        ),
    )
    copyto!(st.centers, centers_on(st.backend, eltype(st), initial_centers))
    st.progress.phase = :running
    reset_totals_for_new_pass!(st)
    st.progress.start_time = time()
    return st
end

"""
Sum of the squared norms of the first `len` points of `ws.rows`. On the host
they come from the last `assign_block!(...; energy=true)` when it scored
exactly these points, and are computed afresh otherwise.
"""
function rows_energy(ws::AssignWorkspace, len::Integer)
    ws.energy_points == len && return sum(view(ws.row_energy, 1:len); init = 0.0)
    return sum(x -> abs2(Float64(x)), view(ws.rows, :, 1:len); init = 0.0)
end
rows_energy(ws::KernelWorkspace, len::Integer) = Float64(sum(abs2, view(ws.rows, :, 1:len)))

"Overwrite the workspace labels with `labels[first:first+len-1]`."
function set_labels!(ws::AssignWorkspace, labels::Vector{Int}, first::Integer, len::Integer)
    copyto!(ws.labels, 1, labels, first, len)
    return nothing
end

"""
Write the biased norms `‖c_j‖² + max(b) − b_j` to `st.center_norms` and return
the shift `max(b)`. The shift leaves the ranking and the margins unchanged
and keeps every biased distance above the true one.
"""
function biased_norms!(st::BalancedEmeansState{T}) where {T}
    column_norms!(st.center_norms, st.centers)
    copyto!(st.host_norms, st.center_norms)
    shift = maximum(st.bias)
    st.host_norms .+= shift .- st.bias
    copyto!(st.center_norms, st.host_norms)
    return shift
end

"""
    train_on_batch!(st::BalancedEmeansState, X) -> labels

Train on one batch of exactly `st.recipe.batch_size` points, the columns of
`X`. Returns the cluster each point was given to, after the capacity cap.
"""
function train_on_batch!(st::BalancedEmeansState, X::AbstractMatrix{<:Real})
    X = one_based(X)
    size(X, 1) == st.recipe.d ||
        throw(DimensionMismatch("X has dimension $(size(X, 1)), expected $(st.recipe.d)"))
    KA.get_backend(X) == st.backend || throw(
        ArgumentError(
            "the batch is on $(KA.get_backend(X)), the model on $(st.backend); " *
                "move the batch first",
        ),
    )
    return copy(train_batch!(st, X, axes(X, 2)))
end

"""
Train on the columns `index` of `X`, one whole batch. Returns `st.codes`, the
cluster of each point, valid until the next batch.

In this order: biased assignment with runner-up; capacity cap; sums and
counts; every fifth training step, revival; bias step; centroid EMA.
"""
function train_batch!(st::BalancedEmeansState{T}, X::AbstractMatrix, index) where {T}
    require_running(st)
    recipe = st.recipe
    batch, k = recipe.batch_size, recipe.k
    st.progress.epoch <= recipe.nepochs ||
        throw(ArgumentError("all passes are complete; call finish_training!"))
    st.progress.epoch_points < recipe.pass_rows ||
        throw(ArgumentError("the pass is complete; call finish_pass!"))
    length(index) == batch || throw(
        ArgumentError(
            "a batch needs exactly $batch points, got $(length(index)): the " *
                "capacity cap ranks whole batches",
        ),
    )
    training, scale, alpha = balanced_schedule(recipe, st.progress.step)
    shift = biased_norms!(st)
    capping = cap_active(recipe, training)
    cap = if capping
        cap_rows(
            batch,
            k,
            recipe.cap_factor * recipe.upper_factor,
            scale;
            anneal = recipe.cap_anneal,
        )
    else
        batch
    end
    capping &= cap < batch
    ws = st.workspace
    chunk = chunk_length(ws)
    codes, score = st.codes, st.score
    # Scores are biased distances without ‖x‖², which the ranking never needs.
    energy = 0.0
    for first in 1:chunk:batch
        len = min(chunk, batch - first + 1)
        load_points!(ws, X, index, first, len)
        assign_block!(
            ws,
            len,
            st.centers,
            st.center_norms;
            second = capping,
            raw = true,
            need_objective = false,
            energy = true,
        )
        energy += rows_energy(ws, len)
        copyto!(codes, first, ws.labels, 1, len)
        copyto!(score, first, ws.distances, 1, len)
        if capping
            copyto!(st.second, first, ws.second_labels, 1, len)
            copyto!(st.second_score, first, ws.second_distances, 1, len)
        end
    end
    loaded = batch <= chunk          # the workspace still holds the batch
    capping && cap_batch!(st, X, index, cap)
    # Statistics from the capped labels; distances without the bias.
    objective = energy
    bias = st.bias
    @inbounds for i in 1:batch
        objective += Float64(score[i]) - (Float64(shift) - Float64(bias[codes[i]]))
    end
    counts = label_counts!(st.cap_ws.counts, codes)
    if training
        for first in 1:chunk:batch
            len = min(chunk, batch - first + 1)
            loaded || load_points!(ws, X, index, first, len)
            set_labels_host!(ws, codes, first, len)
            accumulate_loaded!(
                ws,
                len,
                st.batch_sums,
                st.batch_counts,
                nothing,
                st.centers,
                nothing,
                nothing;
                tally = false,
            )
        end
        if recipe.unused_threshold > 0 && (st.progress.step + 1) % CHECK_UNUSED_EVERY == 0
            revive!(st)
        end
    end
    bias_step!(st, counts, objective / batch, scale, training)
    st.progress.objective += objective
    st.pass_counts .+= counts
    if training
        ema_update!(
            ws, st.centers, st.usage, st.batch_sums, st.batch_counts, alpha; zero_batch = true
        )
    end
    st.progress.step += 1
    st.progress.epoch_points += batch
    return codes
end

"""
Apply the capacity cap to the labels of the batch in `st.codes`: the first
pass, then up to `cap_rounds` repair rounds, which search the evicted points
again among the clusters that are not full, in `st.repair_workspace`.
"""
function cap_batch!(
        st::BalancedEmeansState{T}, X::AbstractMatrix, index, cap::Int
    ) where {T}
    recipe = st.recipe
    k = recipe.k
    cws = st.cap_ws
    codes, score, arrived = st.codes, st.score, st.arrived
    margin = cws.margin
    margin .= st.second_score .- score
    moved = cap_first_pass!(codes, arrived, margin, st.second, cap, k, cws)
    @inbounds for i in eachindex(codes)
        arrived[i] && (score[i] = st.second_score[i])
    end
    stats = st.cap_stats
    stats.steps += 1
    stats.moved += moved
    for _ in 1:(recipe.cap_rounds)
        evicted = cap_round_evict!(st.full, codes, arrived, score, cap, k, cws)
        isempty(evicted) && break
        stats.rounds += 1
        stats.evicted += length(evicted)
        masked_search!(st, X, index, evicted)
    end
    if recipe.cap_rounds > 0 && maximum(label_counts!(cws.counts, codes)) > cap
        stats.left_over += 1
    end
    return nothing
end

"Give the points at `positions` of the batch their best cluster that is not full."
function masked_search!(
        st::BalancedEmeansState{T}, X::AbstractMatrix, index, positions::Vector{Int}
    ) where {T}
    ws = something(st.repair_workspace)   # built whenever the cap has repair rounds
    cws = st.cap_ws
    masked = cws.masked_norms
    masked .= ifelse.(st.full, T(Inf), st.host_norms)
    copyto!(st.center_norms, masked)
    columns = view(index, positions)
    chunk = chunk_length(ws)
    labels, scores = cws.tmp_labels, cws.tmp_scores
    for first in 1:chunk:length(positions)
        len = min(chunk, length(positions) - first + 1)
        load_points!(ws, X, columns, first, len)
        assign_block!(ws, len, st.centers, st.center_norms; raw = true, need_objective = false)
        copyto!(labels, 1, ws.labels, 1, len)
        copyto!(scores, 1, ws.distances, 1, len)
        @inbounds for i in 1:len
            p = positions[first + i - 1]
            st.codes[p] = labels[i]
            st.score[p] = scores[i]
            st.arrived[p] = true
        end
    end
    copyto!(st.center_norms, st.host_norms)
    return nothing
end

"""
Update the running distance scale `D` with the batch's mean squared distance,
then move the bias with step `η = u · D · scale`.
"""
function bias_step!(
        st::BalancedEmeansState,
        counts::Vector{Int},
        batch_mean::Float64,
        scale::Float64,
        training::Bool,
    )
    recipe = st.recipe
    previous = st.progress.distance_scale
    distance_scale = if isnan(previous)
        batch_mean
    else
        previous * (1 - DISTANCE_SCALE_RATE) + batch_mean * DISTANCE_SCALE_RATE
    end
    st.progress.distance_scale = distance_scale
    u = training ? recipe.u : recipe.polish_u
    eta = u * distance_scale * scale
    band_step!(
        st.lam, st.mu, st.bias, counts, eta, recipe.lower_factor, recipe.upper_factor
    )
    return nothing
end

"Revive the dead clusters of `st`; returns the number of clusters revived."
function revive!(st::BalancedEmeansState{T}) where {T}
    recipe = st.recipe
    usage = host_array(st.usage)
    plan = balanced_revival_plan(
        usage,
        st.bias,
        recipe.unused_threshold,
        recipe.inplace_quantile,
        recipe.donor_rule,
        st.rng,
    )
    plan === nothing && return 0
    for j in plan.inplace
        usage[j] = plan.mean
        st.lam[j] = max(-plan.reference, zero(T))
        st.mu[j] = max(plan.reference, zero(T))
        st.bias[j] = plan.reference
    end
    st.progress.ninplace += length(plan.inplace)
    donors, targets = plan.donors, plan.targets
    if !isempty(donors)
        columns = convert(Matrix{T}, host_array(st.centers[:, donors]))
        donor_columns, child_columns = multiplicative_split(columns, recipe.split_eps)
        st.centers[:, donors] = to_backend(st.backend, donor_columns)
        st.centers[:, targets] = to_backend(st.backend, child_columns)
        for (l, j) in zip(donors, targets)
            half = usage[l] / T(2)
            usage[l] = half
            usage[j] = half
            st.bias[j], st.lam[j], st.mu[j] = st.bias[l], st.lam[l], st.mu[l]
        end
        st.progress.nsplits += length(donors)
    end
    usage === st.usage || copyto!(st.usage, usage)
    return length(plan.inplace) + length(donors)
end

"""
    finish_pass!(st::BalancedEmeansState) -> BalancedEpochStats

Finish a pass once all its batches were supplied, and record its statistics.
"""
function finish_pass!(st::BalancedEmeansState)
    require_running(st)
    recipe = st.recipe
    st.progress.epoch <= recipe.nepochs ||
        throw(ArgumentError("all passes are complete; call finish_training!"))
    rows = recipe.pass_rows
    st.progress.epoch_points == rows ||
        throw(ArgumentError("the pass received $(st.progress.epoch_points) points, expected $rows"))
    imbalance = recipe.k * sum(abs2 ∘ Float64, st.pass_counts) / Float64(rows)^2
    stat = BalancedEpochStats(
        st.progress.objective,
        time() - st.progress.start_time,
        imbalance,
        st.progress.nsplits - st.progress.splits_before,
        st.progress.ninplace - st.progress.inplace_before,
        st.progress.epoch <= recipe.train_epochs ? :train : :polish,
    )
    push!(st.stats, stat)
    st.progress.epoch += 1
    st.progress.epoch <= recipe.nepochs && reset_totals_for_new_pass!(st)
    return stat
end

"""
    finish_training!(st::BalancedEmeansState) -> AbstractMatrix

Finish the run and return the `d×k` centroids: the moving averages as they
are (balanced training takes no closing mean).
"""
function finish_training!(st::BalancedEmeansState)
    st.progress.phase === :done && return st.centers
    require_running(st)
    st.progress.epoch > st.recipe.nepochs ||
        throw(ArgumentError("finish_training! needs every pass finished by finish_pass!"))
    st.progress.phase = :done
    return st.centers
end
