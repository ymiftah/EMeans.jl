# Recipe: the training plan resolved from the problem size.
#
# Equations and "Algorithm 1" refer to the e-means paper,
# https://arxiv.org/abs/2611.09501. Constants are those shipped in the faiss
# reference (contrib/e_means/base.py), which differ from the paper's Table 2.

"Cosine schedule floor: minimum step / initial step (Equation 5)."
const ALPHA_MIN_FACTOR = 0.1

"Number of updates between revival checks (Algorithm 1, line 9)."
const CHECK_UNUSED_EVERY = 5

"Above this batch size, sums and counts are accumulated in Float64."
const FLOAT32_COUNT_LIMIT = 2^24

"Initial EMA mass of every cluster (Algorithm 1, line 1)."
const INIT_USAGE = 2.0^-16

"Mass-based revival: a cluster is dead below this fraction of the mean mass."
const UNUSED_THRESHOLD = 0.1

"Cost-based revival: a cluster may move below this fraction of the median removal cost."
const REMOVAL_THRESHOLD = 0.3

"Cost-based revival: a split gains `SPLIT_GAIN * ‖U‖`."
const SPLIT_GAIN = 2 / π

"`batch_law = :auto` picks `:quality` at or below this dimension."
const AUTO_QUALITY_MAX_D = 16

# Batch law B = C * k^b_k * n^b_n * T^b_T (Equation 7), as (C, b_k, b_n, b_T).
const BATCH_LAWS = (
    throughput = (0.014486, -0.023788, 1.028066, 0.90022),
    quality = (0.00181075, -0.023788, 1.028066, 0.90022),
)

# Step law alpha0 = C * k^a_k * B^a_B * n^a_n * T^a_T (Equation 6),
# as (C, a_k, a_B, a_n, a_T).
const ALPHA_LAW = (1.1171, -0.5596, 0.9644, -0.431, -0.1379)

"""
    round_power_of_two(value) -> Int

Round a positive value to the nearest power of two, comparing ratios. Values
at or below 1 give 1.
"""
function round_power_of_two(value::Real)
    value <= 1 && return 1
    low = 2^floor(Int, log2(value))
    high = 2 * low
    return value / low < high / value ? low : high
end

"""
    step_law(n, k, nepochs, batch_size) -> Float64

Initial EMA step for a batch size, clamped to `[1e-4, 1]`.
"""
function step_law(n::Integer, k::Integer, nepochs::Real, batch_size::Integer)
    c, a_k, a_b, a_n, a_t = ALPHA_LAW
    alpha0 = c * float(k)^a_k * float(batch_size)^a_b * float(n)^a_n * float(nepochs)^a_t
    return clamp(alpha0, 1.0e-4, 1.0)
end

"""
    resolve_batch_law(batch_law, d) -> Symbol

Resolve `:auto` to `:quality` when `d ≤ $AUTO_QUALITY_MAX_D` and to
`:throughput` otherwise. Other laws are checked and returned unchanged.
"""
function resolve_batch_law(batch_law::Symbol, d::Integer)
    if batch_law === :auto
        return d <= AUTO_QUALITY_MAX_D ? :quality : :throughput
    end
    haskey(BATCH_LAWS, batch_law) || throw(
        ArgumentError("batch_law must be :auto, :throughput or :quality, got :$batch_law"),
    )
    return batch_law
end

"""
    batch_law_size(n, k, nepochs, law) -> Int

Batch size chosen by the resolved batch law `law` (`:throughput` or
`:quality`): rounded to a power of two, capped near `n / 2`, within `[1, n]`.
"""
function batch_law_size(n::Integer, k::Integer, nepochs::Real, law::Symbol)
    c, b_k, b_n, b_t = BATCH_LAWS[law]
    raw = c * float(k)^b_k * float(n)^b_n * float(nepochs)^b_t
    batch = round_power_of_two(raw)
    # The two caps intentionally differ: they reproduce the two fitted recipes.
    cap = law === :throughput ? round_power_of_two(n / 2) : n ÷ 2
    return clamp(min(batch, cap), 1, n)
end

"""
    epoch_rows(n, nepochs) -> Vector{Int}

Points visited by each pass. Whole passes visit all `n` points. A fractional
budget adds one partial pass, placed before the last full pass so that the
closing mean is taken over a complete pass. Below one pass there is a single
partial pass.
"""
function epoch_rows(n::Integer, nepochs::Real)
    whole = floor(Int, nepochs)
    remainder = round(Int, (nepochs - whole) * n)  # ties to even
    whole == 0 && return [remainder]
    rows = fill(Int(n), whole - 1)
    remainder > 0 && push!(rows, remainder)
    return push!(rows, Int(n))
end

"""
    scheduled_alpha(alpha0, step, total_steps; min_factor=$ALPHA_MIN_FACTOR)

EMA step at 0-based `step`: a cosine from `alpha0` down to
`min_factor * alpha0` at `total_steps`.
"""
function scheduled_alpha(
        alpha0::Real, step::Integer, total_steps::Integer; min_factor::Real = ALPHA_MIN_FACTOR
    )
    fraction = min(step, total_steps) / max(1, total_steps)
    cosine = 0.5 * (1.0 + cos(π * fraction))
    return alpha0 * (min_factor + (1.0 - min_factor) * cosine)
end

"""
    Recipe

The resolved training plan of one run. Build it with
[`Recipe(n, d, k; kwargs...)`](@ref Recipe(::Integer, ::Integer, ::Integer)).

# Fields
- `n`, `d`, `k`: number of points, dimension, number of clusters.
- `nepochs`: pass budget, possibly fractional.
- `batch_law`: resolved law, or `nothing` when `batch_size` was given.
- `batch_size`: points per update.
- `alpha0`: initial EMA step.
- `alpha0_given`: whether `alpha0` was given, not derived from the step law.
- `alpha_min_factor`: floor of the cosine schedule, as a fraction of `alpha0`.
- `epoch_rows`: points visited by each pass.
- `epoch_steps`: updates in each pass; the last batch of a pass is the remainder.
- `steps_per_pass`: updates in one full pass.
- `total_steps`: updates in the whole run.
"""
struct Recipe
    n::Int
    d::Int
    k::Int
    nepochs::Float64
    batch_law::Union{Symbol, Nothing}
    batch_size::Int
    alpha0::Float64
    alpha0_given::Bool
    alpha_min_factor::Float64
    epoch_rows::Vector{Int}
    epoch_steps::Vector{Int}
    steps_per_pass::Int
    total_steps::Int
end

"""
    Recipe(n, d, k; nepochs=5, batch_law=:auto, batch_size=nothing, alpha0=nothing)

Resolve the plan for clustering `n` points of dimension `d` into `k` clusters.

The batch size comes from `batch_law` unless `batch_size` is given (it is then
only capped at `n`). The initial step comes from the step law at that batch
size unless `alpha0` is given.
"""
function Recipe(
        n::Integer,
        d::Integer,
        k::Integer;
        nepochs::Real = 5,
        batch_law::Symbol = :auto,
        batch_size::Union{Nothing, Integer} = nothing,
        alpha0::Union{Nothing, Real} = nothing,
    )
    n >= 1 || throw(ArgumentError("n must be positive, got $n"))
    d >= 1 || throw(ArgumentError("d must be positive, got $d"))
    k >= 1 || throw(ArgumentError("k must be positive, got $k"))
    (isfinite(nepochs) && nepochs > 0) ||
        throw(ArgumentError("nepochs must be positive and finite, got $nepochs"))
    law = resolve_batch_law(batch_law, d)  # validates even when unused
    if batch_size === nothing
        batch = batch_law_size(n, k, nepochs, law)
    else
        batch_size >= 1 ||
            throw(ArgumentError("batch_size must be positive, got $batch_size"))
        batch = min(Int(batch_size), Int(n))
        law = nothing
    end
    if alpha0 === nothing
        step = step_law(n, k, nepochs, batch)
    else
        0 < alpha0 <= 1 || throw(ArgumentError("alpha0 must be in (0, 1], got $alpha0"))
        step = Float64(alpha0)
    end
    rows = epoch_rows(n, nepochs)
    sum(rows) > 0 ||
        throw(ArgumentError("nepochs=$nepochs visits no point of the $n given"))
    steps = cld.(rows, batch)
    return Recipe(
        n,
        d,
        k,
        nepochs,
        law,
        batch,
        step,
        alpha0 !== nothing,
        ALPHA_MIN_FACTOR,
        rows,
        steps,
        cld(n, batch),
        sum(steps),
    )
end

"""
    scheduled_alpha(recipe::Recipe, step)

EMA step of `recipe` at 0-based `step`.
"""
function scheduled_alpha(recipe::Recipe, step::Integer)
    return scheduled_alpha(
        recipe.alpha0, step, recipe.total_steps; min_factor = recipe.alpha_min_factor
    )
end
