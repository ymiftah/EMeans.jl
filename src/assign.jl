# Nearest-centroid assignment on the CPU.
#
# Distances come from the expansion ‖x − c‖² = ‖x‖² − 2⟨x, c⟩ + ‖c‖², with the
# inner products computed by BLAS in blocks of points and centroids.

"Largest number of centroids scored in one BLAS call."
const CENTROID_BLOCK = 4096

"Default budget, in elements, of the inner-product buffer."
const GRAM_BUDGET = 2^24

"Scratch memory for assigning blocks of at most `chunk` points."
struct AssignWorkspace{T<:AbstractFloat}
    rows::Matrix{T}        # d × chunk: the points of the block
    gram::Matrix{T}        # centroid_block × chunk: inner products
    distances::Vector{T}
    labels::Vector{Int}
    second_distances::Vector{T}   # runner-up, filled on request
    second_labels::Vector{Int}
end

function AssignWorkspace{T}(
    d::Integer,
    k::Integer,
    chunk_size::Union{Nothing,Integer}=nothing;
    centroid_block::Integer=CENTROID_BLOCK,
) where {T}
    block = min(Int(k), Int(centroid_block))
    chunk = if chunk_size === nothing
        clamp(GRAM_BUDGET ÷ block, 1024, 65536)
    else
        chunk_size >= 1 ||
            throw(ArgumentError("chunk_size must be positive, got $chunk_size"))
        Int(chunk_size)
    end
    return AssignWorkspace{T}(
        Matrix{T}(undef, d, chunk),
        Matrix{T}(undef, block, chunk),
        Vector{T}(undef, chunk),
        Vector{Int}(undef, chunk),
        Vector{T}(undef, chunk),
        Vector{Int}(undef, chunk),
    )
end

chunk_length(ws::AssignWorkspace) = size(ws.rows, 2)

"Squared norm of each column."
function column_norms!(out::AbstractVector, A::AbstractMatrix)
    @inbounds for j in axes(A, 2)
        s = zero(eltype(out))
        @simd for l in axes(A, 1)
            s += abs2(A[l, j])
        end
        out[j] = s
    end
    return out
end

"Copy the columns `index` of `X` into the leading columns of `rows`."
function gather_columns!(rows::Matrix{T}, X::AbstractMatrix, index) where {T}
    d = size(rows, 1)
    Threads.@threads for i in eachindex(index)
        col = index[i]
        @inbounds @simd for l in 1:d
            rows[l, i] = X[l, col]
        end
    end
    return rows
end

"""
    assign_block!(ws, m, centers, cnorm; second=false)

Assign the first `m` points of `ws.rows` to their nearest column of `centers`.
`cnorm` holds the squared norms of the centroids. On return `ws.labels[1:m]`
holds the labels and `ws.distances[1:m]` the squared distances. Equal
distances go to the lowest label.

With `second=true`, `ws.second_labels` and `ws.second_distances` also receive
the second-nearest centroid of each point (label 0 and an infinite distance
when there is a single centroid). Among equal distances the runner-up is the
higher label.
"""
function assign_block!(
    ws::AssignWorkspace{T},
    m::Integer,
    centers::Matrix{T},
    cnorm::Vector{T};
    second::Bool=false,
) where {T}
    k = size(centers, 2)
    block = size(ws.gram, 1)
    rows = view(ws.rows, :, 1:m)
    best, labels = ws.distances, ws.labels
    fill!(view(best, 1:m), T(Inf))
    fill!(view(labels, 1:m), 0)
    next, next_labels = ws.second_distances, ws.second_labels
    if second
        fill!(view(next, 1:m), T(Inf))
        fill!(view(next_labels, 1:m), 0)
    end
    for first in 1:block:k
        width = min(block, k - first + 1)
        gram = view(ws.gram, 1:width, 1:m)
        mul!(gram, view(centers, :, first:(first + width - 1))', rows)
        if second
            Threads.@threads for i in 1:m
                @inbounds begin
                    score, label = best[i], labels[i]
                    score2, label2 = next[i], next_labels[i]
                    for j in 1:width
                        s = cnorm[first + j - 1] - 2 * gram[j, i]
                        if s < score
                            score2, label2 = score, label
                            score, label = s, first + j - 1
                        elseif s < score2
                            score2, label2 = s, first + j - 1
                        end
                    end
                    best[i], labels[i] = score, label
                    next[i], next_labels[i] = score2, label2
                end
            end
        else
            Threads.@threads for i in 1:m
                @inbounds begin
                    score, label = best[i], labels[i]
                    for j in 1:width
                        s = cnorm[first + j - 1] - 2 * gram[j, i]
                        if s < score
                            score, label = s, first + j - 1
                        end
                    end
                    best[i], labels[i] = score, label
                end
            end
        end
    end
    Threads.@threads for i in 1:m
        @inbounds begin
            labels[i] == 0 && continue
            xnorm = zero(T)
            @simd for l in axes(rows, 1)
                xnorm += abs2(rows[l, i])
            end
            dist = best[i] + xnorm
            if isfinite(dist)
                best[i] = max(dist, zero(T))
            else
                labels[i] = 0   # reported below
            end
            second && (next[i] = max(next[i] + xnorm, zero(T)))
        end
    end
    any(iszero, view(labels, 1:m)) && throw(
        ArgumentError(
            "some points have no nearest centroid: the data or the centroids " *
            "contain NaN or infinite values",
        ),
    )
    return nothing
end

"Float type of the model for data of element type `S`: Float64 stays, others become Float32."
state_eltype(::Type{Float64}) = Float64
state_eltype(::Type) = Float32

"""
    assign(centers, X; chunk_size=nothing) -> (labels, distances)

Assign each column of `X` to its nearest column of `centers`. Returns the
1-based labels and the squared Euclidean distances. Equal distances go to the
lowest label.

`chunk_size` is the number of points processed at once. It changes memory use
and speed, not the result.
"""
function assign(
    centers::AbstractMatrix{<:Real},
    X::AbstractMatrix{<:Real};
    chunk_size::Union{Nothing,Integer}=nothing,
)
    d, k = size(centers)
    size(X, 1) == d ||
        throw(DimensionMismatch("X has dimension $(size(X, 1)), the centroids have $d"))
    k >= 1 || throw(ArgumentError("there are no centroids"))
    T = state_eltype(promote_type(eltype(centers), eltype(X)))
    C = convert(Matrix{T}, centers)
    n = size(X, 2)
    labels = Vector{Int}(undef, n)
    distances = Vector{T}(undef, n)
    ws = AssignWorkspace{T}(d, k, chunk_size)
    cnorm = column_norms!(Vector{T}(undef, k), C)
    chunk = chunk_length(ws)
    for first in 1:chunk:n
        m = min(chunk, n - first + 1)
        gather_columns!(ws.rows, X, first:(first + m - 1))
        assign_block!(ws, m, C, cnorm)
        copyto!(labels, first, ws.labels, 1, m)
        copyto!(distances, first, ws.distances, 1, m)
    end
    return labels, distances
end
