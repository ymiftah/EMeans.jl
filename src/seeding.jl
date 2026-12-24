# Initial centroids and random subsets of the points.

"`m` distinct indices of `1:n`, drawn uniformly, in random order."
function sample_indices(rng::AbstractRNG, n::Integer, m::Integer)
    # A partial Fisher-Yates shuffle of 1:n that stores only the moved entries.
    moved = Dict{Int, Int}()
    indices = Vector{Int}(undef, m)
    for i in 1:m
        j = rand(rng, i:n)
        indices[i] = get(moved, j, j)
        moved[j] = get(moved, i, i)
    end
    return indices
end

"""
Indices of `k` columns of `X` chosen by k-means++ (Arthur and Vassilvitskii,
2007): the first uniformly, each next one with probability proportional to
its squared distance to the nearest column already chosen. The distances are
computed where `X` lives.
"""
function kmpp_indices(rng::AbstractRNG, X::AbstractMatrix{<:Real}, k::Integer)
    n = size(X, 2)
    indices = Vector{Int}(undef, k)
    indices[1] = rand(rng, 1:n)
    costs = fill(Inf, n)
    for j in 2:k
        last = indices[j - 1]
        lower_costs!(costs, X, last)
        costs[last] = 0
        indices[j] = weighted_index(rng, costs)
    end
    return indices
end

"Lower the cost of each column of `X` to its squared distance to column `j`, when smaller."
function lower_costs!(costs::Vector{Float64}, X::AbstractMatrix{<:Real}, j::Int)
    if !(KA.get_backend(X) isa KA.CPU)
        _, distances = assign(X[:, j:j], X)
        costs .= min.(costs, max.(host_array(distances), 0))
        return costs
    end
    chosen = convert(Vector{state_eltype(eltype(X))}, X[:, j])
    foreach_range(length(costs), length(X) ÷ 8) do range
        lower_costs!(costs, X, chosen, range)
    end
    return costs
end

# Behind a function barrier, which gives the loop the element type of `chosen`.
function lower_costs!(costs::Vector{Float64}, X, chosen::Vector{T}, range) where {T}
    @inbounds for i in range
        distance = zero(T)
        @simd for l in eachindex(chosen)
            distance += abs2(T(X[l, i]) - chosen[l])
        end
        costs[i] = min(costs[i], distance)
    end
    return nothing
end

"An index drawn with probability proportional to `weights`; uniformly when they are all zero."
function weighted_index(rng::AbstractRNG, weights::Vector{Float64})
    total = sum(weights)
    isfinite(total) || throw_no_nearest()
    total > 0 || return rand(rng, eachindex(weights))
    target = rand(rng) * total
    chosen = firstindex(weights)
    for i in eachindex(weights)
        weights[i] > 0 || continue
        chosen = i
        target -= weights[i]
        target < 0 && break
    end
    return chosen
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
    return sort!(sample_indices(rng, size(X, 2), limit))
end

"""
    initial_centers(init, X, k, rng, subset=nothing)

The `k` initial centroids: `init` itself when it is a matrix, the columns of
`X` it lists, or columns drawn by the method it names, among those of `subset`
when training is limited to them.
"""
function initial_centers(init::AbstractMatrix{<:Real}, X, k, rng, subset = nothing)
    init = one_based(init)
    size(init) == (size(X, 1), k) || throw(
        DimensionMismatch(
            "initial centroids have size $(size(init)), expected $((size(X, 1), k))"
        ),
    )
    return init
end

function initial_centers(init::AbstractVector{<:Integer}, X, k, rng, subset = nothing)
    length(init) == k ||
        throw(ArgumentError("init holds $(length(init)) indices, expected $k"))
    checkbounds(X, :, init)
    return X[:, init]
end

function initial_centers(init, X, k, rng, subset = nothing)
    if init === :rand
        subset === nothing && return X[:, sample_indices(rng, size(X, 2), k)]
        return X[:, subset[sample_indices(rng, length(subset), k)]]
    end
    subset === nothing || (X = X[:, subset])
    init === :kmpp && return X[:, kmpp_indices(rng, X, k)]
    return X[:, foreign_seeds(init, X, k, rng)]
end

"""
    foreign_seeds(init, X, k, rng) -> indices

Indices of `k` columns of `X` for an `init` that EMeans does not implement.
The Clustering.jl extension adds the method for its seeding algorithms.
"""
function foreign_seeds(init, X, k, rng)
    return throw(
        ArgumentError(
            "init must be :rand, :kmpp, a vector of $k column indices or a matrix of " *
                "$k columns, got $(repr(init)). The seeding algorithms of Clustering.jl " *
                "are accepted once it is loaded (`using Clustering`).",
        ),
    )
end
