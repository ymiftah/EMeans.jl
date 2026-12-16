"""
The Clustering.jl interface of EMeans, loaded when both packages are:

- `assignments`, `counts`, `nclusters` and `wcounts` work on the results;
- `KmeansResult(r, X)` converts an [`EmeansResult`](@ref);
- `init` accepts the seeding algorithms of Clustering.jl.
"""
module EMeansClusteringExt

using EMeans: EMeans, EmeansResult, BalancedEmeansResult
using Clustering: Clustering, KmeansResult, SeedingAlgorithm, initseeds

const Result = Union{EmeansResult, BalancedEmeansResult}

Clustering.nclusters(r::Result) = size(r.centers, 2)
Clustering.counts(r::Result) = r.counts
Clustering.wcounts(r::Result) = Float64.(r.counts)

function Clustering.assignments(r::Result)
    r.assignments === nothing &&
        throw(ArgumentError("assignments were not captured (capture_assignments=false)"))
    return r.assignments
end

"""
    KmeansResult(r::EmeansResult, X)

Convert to Clustering.jl's `KmeansResult`, for code that dispatches on it. `X`
is the training data; the costs are the squared distances of its points to
the centroids they are labelled with. Every point must have a label.
"""
function Clustering.KmeansResult(r::EmeansResult, X::AbstractMatrix{<:Real})
    labels = Clustering.assignments(r)
    size(X) == (size(r.centers, 1), length(labels)) ||
        throw(DimensionMismatch("X is not the data this result was trained on"))
    all(>(0), labels) ||
        throw(ArgumentError("some points have no label: the last pass did not visit them"))
    X = EMeans.one_based(X)
    centers = Matrix(EMeans.host_array(r.centers))
    costs = label_costs(centers, EMeans.host_array(X), labels)
    return KmeansResult(
        centers,
        Vector{Int}(labels),
        costs,
        copy(r.counts),
        Clustering.wcounts(r),
        sum(costs),
        r.recipe.total_steps,
        true,
    )
end

"Squared distance of each column of `X` to the column of `centers` it is labelled with."
function label_costs(centers::Matrix{D}, X::AbstractMatrix, labels) where {D}
    costs = Vector{D}(undef, length(labels))
    @inbounds for i in eachindex(labels)
        cost = zero(D)
        for l in axes(centers, 1)
            cost += abs2(D(X[l, i]) - centers[l, labels[i]])
        end
        costs[i] = cost
    end
    return costs
end

# `:rand` and `:kmpp` never get here: EMeans draws them itself, so that a run
# does not depend on whether Clustering.jl is loaded.
function EMeans.foreign_seeds(init::Union{Symbol, SeedingAlgorithm}, X, k, rng)
    return initseeds(init, X, k; rng)
end

end # module
