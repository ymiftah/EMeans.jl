# Result type and its Clustering.jl interface.

"""
    EmeansResult <: Clustering.ClusteringResult

The output of [`emeans`](@ref).

# Fields
- `centers`: the `d×k` centroids, on the backend of the training data.
- `assignments`: the label of each point from the last pass, or `nothing` when
  they were not captured. Label 0 marks a point the last pass did not visit.
- `counts`: the number of points behind each centroid's closing mean; with
  the closing handover (the default), the number of points labelled with it.
- `objective`: the sum of squared distances of each pass, measured while the
  centroids move. It is not the error of the final centroids.
- `stats`: one [`EpochStats`](@ref) per pass.
- `recipe`: the [`Recipe`](@ref) that was run.
- `nsplits`: number of cluster revivals.
- `spherical`: whether the clustering is by direction. The centroids then have
  unit norm and the objective is the sum of `2 − 2⟨x, c⟩`.
- `handover_stats`: `(second, searched, twins)` counts from the closing
  handover, or `nothing` when the handover did not run.

The labels are those of the last pass, taken while the centroids still moved,
so a point is not always labelled with its nearest final centroid;
[`assign`](@ref) gives those labels.

Each centroid that has points is the exact mean of the points labelled with
it. The exception is training with `closing_handover=false` or
`capture_assignments=false`: around a cost-based revival of the last pass,
both centroids of the split are then the mean of the points they received
after it, and `counts` counts only those.

`Clustering.assignments`, `counts`, `nclusters` and `wcounts` work on this
type.
"""
struct EmeansResult{
        C <: AbstractMatrix{<:AbstractFloat},
        A <: Union{Nothing, AbstractVector{Int}},
        H <: Union{Nothing, NamedTuple{(:second, :searched, :twins), NTuple{3, Int}}},
    } <: ClusteringResult
    centers::C
    assignments::A
    counts::Vector{Int}
    objective::Vector{Float64}
    stats::Vector{EpochStats}
    recipe::Recipe
    nsplits::Int
    spherical::Bool
    handover_stats::H
end

Clustering.wcounts(r::EmeansResult) = Float64.(r.counts)

function Clustering.assignments(r::EmeansResult)
    r.assignments === nothing &&
        throw(ArgumentError("assignments were not captured (capture_assignments=false)"))
    return r.assignments
end

function Base.show(io::IO, r::EmeansResult)
    d, k = size(r.centers)
    return print(
        io,
        "EmeansResult($k clusters in dimension $d, $(r.recipe.n) points, ",
        "$(length(r.objective)) passes, last objective $(last(r.objective)))",
    )
end

"""
    assign(r::EmeansResult, X; chunk_size=nothing, centroid_block=$CENTROID_BLOCK) -> (labels, distances)

Assign each column of `X` to its nearest centroid of `r`. For a spherical
result, the second output holds inner products, where higher is closer.
"""
function assign(r::EmeansResult, X::AbstractMatrix{<:Real}; kwargs...)
    return assign(r.centers, X; spherical = r.spherical, kwargs...)
end

"""
    KmeansResult(r::EmeansResult, X)

Convert to Clustering.jl's `KmeansResult`, for code that dispatches on it. `X`
is the training data; the costs are the squared distances of its points to
the centroids they are labelled with. Every point must have a label.
"""
function Clustering.KmeansResult(r::EmeansResult, X::AbstractMatrix{<:Real})
    labels = assignments(r)
    size(X) == (size(r.centers, 1), length(labels)) ||
        throw(DimensionMismatch("X is not the data this result was trained on"))
    all(>(0), labels) ||
        throw(ArgumentError("some points have no label: the last pass did not visit them"))
    X = one_based(X)
    centers = Matrix(host_array(r.centers))
    costs = label_costs(centers, host_array(X), labels)
    return KmeansResult(
        centers,
        Vector{Int}(labels),
        costs,
        copy(r.counts),
        wcounts(r),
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
