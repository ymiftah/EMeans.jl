# Training plan of balanced e-means.

"Rate of the running mean `D` of the squared distance of a point to its centroid."
const DISTANCE_SCALE_RATE = 0.1

"Default largest balancing rate of the polish passes."
const POLISH_U_CAP = 0.02

"Default share of the passes spent on the polish."
const POLISH_FRACTION = 0.4

"Default relative size of the perturbation that splits a centroid."
const SPLIT_EPS = 1.0e-4

"Floor of the schedule when it widens the capacity cap."
const CAP_SCALE_FLOOR = 1.0e-6

"`0.5 (1 + cos(π step / total))`: 1 at step 0, down to 0 at `total`."
function cosine_scale(step::Integer, total::Integer)
    return 0.5 * (1.0 + cos(π * min(step, total) / max(1, total)))
end

"""
    cap_rows(batch, k, factor, scale=1.0; anneal=true) -> Int

Points one cluster may keep from a batch of `batch` points:
`ceil(factor / scale · batch / k)`, at least 1. With `anneal`, `scale` is the
bias schedule (floored at `$CAP_SCALE_FLOOR`), so the cap widens as the bias
step shrinks. Without it the cap is `ceil(factor · batch / k)` throughout.
"""
function cap_rows(
        batch::Integer, k::Integer, factor::Real, scale::Real = 1.0; anneal::Bool = true
    )
    anneal && (factor = factor / max(scale, CAP_SCALE_FLOOR))
    return max(1, ceil(Int, min(factor, 1.0e9) * batch / k))
end

"""
    split_epochs(nepochs, polish_epochs=nothing) -> (train_epochs, polish_epochs)

Split the pass budget into training passes and polish passes. By default
`round($POLISH_FRACTION · nepochs)` passes are polish passes.
"""
function split_epochs(nepochs::Integer, polish_epochs::Union{Nothing, Integer} = nothing)
    nepochs >= 1 || throw(ArgumentError("nepochs must be positive, got $nepochs"))
    polish = if polish_epochs === nothing
        floor(Int, POLISH_FRACTION * nepochs + 0.5)
    else
        Int(polish_epochs)
    end
    0 <= polish < nepochs || throw(
        ArgumentError("polish_epochs must be in [0, nepochs), got $polish of $nepochs")
    )
    return Int(nepochs) - polish, polish
end

"""
    BalancedRecipe

The resolved training plan of one balanced run; see [`emeans_balanced`](@ref)
for the meaning of the settings.

# Fields
- `n`, `d`, `k`: number of points, dimension, number of clusters.
- `nepochs`, `train_epochs`, `polish_epochs`: passes in total, with moving
  centroids, and with frozen centroids.
- `batch_law`: resolved law, or `nothing` when `batch_size` was given.
- `batch_size`, `alpha0`, `alpha0_given`, `alpha_min_factor`: as in
  [`Recipe`](@ref), resolved at `train_epochs` passes.
- `steps_per_pass`: updates in a pass, `n ÷ batch_size`.
- `pass_rows`: points visited by a pass, `steps_per_pass · batch_size`. The
  other points of the pass are skipped.
- `train_steps`, `polish_steps`, `total_steps`: updates of each kind.
- `u`, `polish_u`: balancing rate while training and during the polish.
- `lower_factor`, `upper_factor`: the size band, as factors of the fair share.
- `cap`, `cap_factor`, `cap_rounds`, `cap_anneal`, `cap_phase`: capacity cap.
- `unused_threshold`, `inplace_quantile`, `donor_rule`, `split_eps`: revival.
"""
struct BalancedRecipe
    n::Int
    d::Int
    k::Int
    nepochs::Int
    train_epochs::Int
    polish_epochs::Int
    batch_law::Union{Symbol, Nothing}
    batch_size::Int
    alpha0::Float64
    alpha0_given::Bool
    alpha_min_factor::Float64
    steps_per_pass::Int
    pass_rows::Int
    train_steps::Int
    polish_steps::Int
    total_steps::Int
    u::Float64
    polish_u::Float64
    lower_factor::Float64
    upper_factor::Float64
    cap::Bool
    cap_factor::Float64
    cap_rounds::Int
    cap_anneal::Bool
    cap_phase::Symbol
    unused_threshold::Float64
    inplace_quantile::Union{Nothing, Float64}
    donor_rule::Symbol
    split_eps::Float64
end

"""
    BalancedRecipe(n, d, k; kwargs...)

Resolve the plan of [`emeans_balanced`](@ref), which documents the keywords.
"""
# Keywords of the `BalancedRecipe` constructor, which `emeans_balanced` forwards.
const BALANCED_KEYWORDS = (
    :nepochs,
    :polish_epochs,
    :batch_law,
    :batch_size,
    :alpha0,
    :alpha_min_factor,
    :u,
    :polish_u_cap,
    :lower_factor,
    :upper_factor,
    :cap,
    :cap_factor,
    :cap_rounds,
    :cap_anneal,
    :cap_phase,
    :unused_threshold,
    :inplace_quantile,
    :donor_rule,
    :split_eps,
)

function BalancedRecipe(
        n::Integer,
        d::Integer,
        k::Integer;
        nepochs::Integer = 25,
        polish_epochs::Union{Nothing, Integer} = nothing,
        batch_law::Symbol = :quality,
        batch_size::Union{Nothing, Integer} = nothing,
        alpha0::Union{Nothing, Real} = nothing,
        alpha_min_factor::Real = 0.0,
        u::Real = 0.02,
        polish_u_cap::Union{Nothing, Real} = POLISH_U_CAP,
        lower_factor::Real = 1.0,
        upper_factor::Real = 1.0,
        cap::Bool = true,
        cap_factor::Real = 2.0,
        cap_rounds::Integer = 2,
        cap_anneal::Bool = true,
        cap_phase::Symbol = :both,
        unused_threshold::Real = UNUSED_THRESHOLD,
        inplace_quantile::Union{Nothing, Real} = 0.5,
        donor_rule::Symbol = :proportional,
        split_eps::Real = SPLIT_EPS,
    )
    n >= 1 || throw(ArgumentError("n must be positive, got $n"))
    d >= 1 || throw(ArgumentError("d must be positive, got $d"))
    k >= 1 || throw(ArgumentError("k must be positive, got $k"))
    train_epochs, polish = split_epochs(nepochs, polish_epochs)
    # Balanced training uses the quality law at every dimension.
    law = batch_law === :auto ? :quality : resolve_batch_law(batch_law, d)
    (
        isfinite(lower_factor) &&
            isfinite(upper_factor) &&
            0 < lower_factor <= 1 <= upper_factor
    ) || throw(
        ArgumentError(
            "the size band needs 0 < lower_factor ≤ 1 ≤ upper_factor, got " *
                "$lower_factor and $upper_factor",
        ),
    )
    cap_phase in (:both, :train, :polish) ||
        throw(ArgumentError("cap_phase must be :both, :train or :polish, got :$cap_phase"))
    donor_rule in (:proportional, :largest) || throw(
        ArgumentError("donor_rule must be :proportional or :largest, got :$donor_rule")
    )
    u >= 0 || throw(ArgumentError("u must be non-negative, got $u"))
    (polish_u_cap === nothing || polish_u_cap >= 0) ||
        throw(ArgumentError("polish_u_cap must be non-negative, got $polish_u_cap"))
    0 <= alpha_min_factor < 1 ||
        throw(ArgumentError("alpha_min_factor must be in [0, 1), got $alpha_min_factor"))
    unused_threshold >= 0 ||
        throw(ArgumentError("unused_threshold must be non-negative, got $unused_threshold"))
    (inplace_quantile === nothing || 0 <= inplace_quantile <= 1) ||
        throw(ArgumentError("inplace_quantile must be in [0, 1], got $inplace_quantile"))
    # Below 1 every cluster could be full at once, leaving a point nowhere to go.
    (isfinite(cap_factor) && cap_factor >= 1) ||
        throw(ArgumentError("cap_factor must be at least 1, got $cap_factor"))
    cap_rounds >= 0 ||
        throw(ArgumentError("cap_rounds must be non-negative, got $cap_rounds"))
    if batch_size === nothing
        batch = batch_law_size(n, k, train_epochs, law)
    else
        batch_size >= 1 ||
            throw(ArgumentError("batch_size must be positive, got $batch_size"))
        batch = min(Int(batch_size), Int(n))
        law = nothing
    end
    if alpha0 === nothing
        step = step_law(n, k, train_epochs, batch)
    else
        0 < alpha0 <= 1 || throw(ArgumentError("alpha0 must be in (0, 1], got $alpha0"))
        step = Float64(alpha0)
    end
    steps_per_pass = n ÷ batch
    return BalancedRecipe(
        n,
        d,
        k,
        nepochs,
        train_epochs,
        polish,
        law,
        batch,
        step,
        alpha0 !== nothing,
        alpha_min_factor,
        steps_per_pass,
        steps_per_pass * batch,
        train_epochs * steps_per_pass,
        polish * steps_per_pass,
        nepochs * steps_per_pass,
        u,
        polish_u_cap === nothing ? u : min(u, polish_u_cap),
        lower_factor,
        upper_factor,
        cap,
        cap_factor,
        cap_rounds,
        cap_anneal,
        cap_phase,
        unused_threshold,
        inplace_quantile === nothing ? nothing : Float64(inplace_quantile),
        donor_rule,
        split_eps,
    )
end

"""
    balanced_schedule(recipe, step) -> (training, scale, alpha)

At 0-based `step`: whether the centroids still move, the bias schedule (a
cosine from 1 to 0, restarted for the polish) and the EMA step.
"""
function balanced_schedule(recipe::BalancedRecipe, step::Integer)
    if step < recipe.train_steps
        scale = cosine_scale(step, recipe.train_steps)
        floor = recipe.alpha_min_factor
        return true, scale, recipe.alpha0 * (floor + (1 - floor) * scale)
    end
    return false, cosine_scale(step - recipe.train_steps, recipe.polish_steps), 0.0
end

"Whether the capacity cap applies in the current phase."
function cap_active(recipe::BalancedRecipe, training::Bool)
    recipe.cap || return false
    return recipe.cap_phase === :both || recipe.cap_phase === (training ? :train : :polish)
end
