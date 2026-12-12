# Bias update and cluster revival of balanced e-means, on host vectors.

"""
    band_step!(lam, mu, bias, counts, eta, lower_factor, upper_factor)

Move the bias toward the size band. With `n_j` the points of the batch given
to cluster `j`, `Q` their mean, `lo = lower_factor · Q` and
`hi = upper_factor · Q`:

    λ_j ← max(0, λ_j + η (n_j − hi) / hi)      pushes points out
    μ_j ← max(0, μ_j + η (lo − n_j) / lo)      pulls points in
    b_j = μ_j − λ_j
"""
function band_step!(
        lam::Vector{T},
        mu::Vector{T},
        bias::Vector{T},
        counts::AbstractVector{<:Real},
        eta::Real,
        lower_factor::Real = 1.0,
        upper_factor::Real = 1.0,
    ) where {T}
    share = sum(counts) / length(counts)
    lower = lower_factor * share
    upper = upper_factor * share
    @inbounds for j in eachindex(bias)
        hi = (counts[j] - upper) / max(upper, 1.0e-6)
        lo = (lower - counts[j]) / max(lower, 1.0e-6)
        lam[j] = max(lam[j] + T(eta * hi), zero(T))
        mu[j] = max(mu[j] + T(eta * lo), zero(T))
        bias[j] = mu[j] - lam[j]
    end
    return bias
end

"What a revival check decided; see [`balanced_revival_plan`](@ref)."
struct RevivalPlan{T}
    inplace::Vector{Int}
    reference::T
    mean::T
    donors::Vector{Int}
    targets::Vector{Int}
end

"""
    balanced_revival_plan(usage, bias, threshold, quantile, donor_rule, rng)

Decide the revivals, or return `nothing` when no cluster is dead. A cluster
is dead when its mass is below `threshold` times the mean mass.

- A dead cluster whose bias is below the `quantile` of the biases of the live
  clusters (the lower one: the `floor((m − 1)·quantile) + 1`-th smallest of
  `m`) is revived in place: it is to take that bias and the mean mass, and
  keeps its centroid. `quantile === nothing` turns this off.
- Every other dead cluster, lowest index first, is the target of a split.
  With `donor_rule === :proportional` the donors are drawn without
  replacement in proportion to their mass, among the clusters that are not
  targets (those revived in place count with the mean mass). With `:largest`
  they are the live clusters of largest mass, ties to the lower index.
"""
function balanced_revival_plan(
        usage::Vector{T},
        bias::Vector{T},
        threshold::Real,
        quantile::Union{Nothing, Real},
        donor_rule::Symbol,
        rng::AbstractRNG,
    ) where {T}
    k = length(usage)
    limit = sum(usage) * T(threshold) / T(k)
    dead = usage .< limit
    any(dead) || return nothing
    mean = sum(usage) / T(k)
    reference = zero(T)
    inplace = falses(k)
    if quantile !== nothing
        live = bias[.!dead]
        if !isempty(live)
            reference = partialsort!(live, floor(Int, (length(live) - 1) * quantile) + 1)
        end
        inplace .= dead .& (bias .< reference)
    end
    weights = ifelse.(inplace, mean, usage)
    rest = dead .& .!inplace
    donors, targets = if donor_rule === :largest
        largest_donors(weights, rest, dead)
    else
        proportional_donors(weights, rest, rng)
    end
    return RevivalPlan{T}(findall(inplace), reference, mean, donors, targets)
end

function proportional_donors(weights::Vector, receivers::BitVector, rng::AbstractRNG)
    candidates = findall(j -> !receivers[j] && weights[j] > 0, eachindex(weights))
    nsplit = min(count(receivers), length(candidates))
    nsplit == 0 && return Int[], Int[]
    # Gumbel top-k: a sample without replacement proportional to the weights.
    keys = map(candidates) do j
        uniform = max(rand(rng), floatmin(Float64))
        return log(Float64(weights[j])) - log(-log(uniform))
    end
    chosen = partialsortperm(keys, 1:nsplit; rev = true)
    return candidates[chosen], findall(receivers)[1:nsplit]
end

function largest_donors(weights::Vector, receivers::BitVector, dead::BitVector)
    candidates = findall(j -> !dead[j] && weights[j] > 0, eachindex(weights))
    nsplit = min(count(receivers), length(candidates))
    nsplit == 0 && return Int[], Int[]
    sort!(candidates; by = j -> -weights[j], alg = MergeSort)
    return candidates[1:nsplit], findall(receivers)[1:nsplit]
end

"""
    multiplicative_split(columns, eps) -> (donors, children)

Split each column `c` into `c .* (1 .∓ eps .* s)`, where `s` alternates
`+1, −1, ...` along the coordinates.
"""
function multiplicative_split(columns::Matrix{T}, eps::Real) where {T}
    sign = [isodd(l) ? one(T) : -one(T) for l in axes(columns, 1)]
    return columns .* (1 .- T(eps) .* sign), columns .* (1 .+ T(eps) .* sign)
end
