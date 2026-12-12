# Nearest-centroid assignment on the CPU.
#
# Distances come from the expansion ‖x − c‖² = ‖x‖² − 2⟨x, c⟩ + ‖c‖², with the
# inner products computed by BLAS in blocks of points and centroids.

"Largest number of centroids scored in one BLAS call."
const CENTROID_BLOCK = 4096

"Default budget, in elements, of the inner-product buffer."
const GRAM_BUDGET = 2^24

"Scratch memory for assigning blocks of points."
abstract type AbstractWorkspace{T <: AbstractFloat} end

"Workspace of the threaded host code, for blocks of at most `chunk` points."
struct AssignWorkspace{T <: AbstractFloat} <: AbstractWorkspace{T}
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
        chunk_size::Union{Nothing, Integer} = nothing;
        centroid_block::Integer = CENTROID_BLOCK,
        max_points::Integer = typemax(Int),
        minimal::Bool = false,
    ) where {T}
    centroid_block >= 1 ||
        throw(ArgumentError("centroid_block must be positive, got $centroid_block"))
    block = min(Int(k), Int(centroid_block))
    chunk = if chunk_size === nothing
        min(clamp(GRAM_BUDGET ÷ block, 1024, 65536), max(Int(max_points), 1))
    else
        chunk_size >= 1 ||
            throw(ArgumentError("chunk_size must be positive, got $chunk_size"))
        Int(chunk_size)
    end
    return AssignWorkspace{T}(
        Matrix{T}(undef, minimal ? 0 : d, minimal ? 0 : chunk),
        Matrix{T}(undef, block, chunk),
        Vector{T}(undef, chunk),
        Vector{Int}(undef, chunk),
        Vector{T}(undef, minimal ? 0 : chunk),
        Vector{Int}(undef, minimal ? 0 : chunk),
    )
end

chunk_length(ws::AssignWorkspace) = size(ws.gram, 2)
chunk_length(ws::AbstractWorkspace) = size(ws.gram, 1)

"Squared norm of each column (host matrix specialization; generic GPU version in kernels.jl)."
function column_norms!(out::Vector, A::Matrix)
    @inbounds for j in axes(A, 2)
        s = zero(eltype(out))
        @simd for l in axes(A, 1)
            s += abs2(A[l, j])
        end
        out[j] = s
    end
    return out
end

"Copy the columns `index[first:first+len-1]` of `X` into the workspace."
function load_points!(
        ws::AssignWorkspace, X::AbstractMatrix, index, first::Integer, len::Integer
    )
    rows = ws.rows
    d = size(rows, 1)
    Threads.@threads for i in 1:len
        col = index[first + i - 1]
        @inbounds @simd for l in 1:d
            rows[l, i] = X[l, col]
        end
    end
    return nothing
end

function throw_no_nearest()
    return throw(
        ArgumentError(
            "some points have no nearest centroid: the data or the centroids " *
                "contain NaN or infinite values",
        ),
    )
end

"Sum of the distances of the first `len` points of the workspace."
function block_objective(ws::AssignWorkspace, len::Integer)
    return sum(Float64, view(ws.distances, 1:len))
end

"The labels of the block on the host, valid after `assign_block!`."
labels_host(ws::AssignWorkspace) = ws.labels

"""
The batch counts on the host. A device workspace tallies them as it groups the
points, so no readback is needed.
"""
batch_counts_host(::AssignWorkspace, batch_counts) = batch_counts

"Overwrite the labels of the first `len` points of the workspace."
function set_labels!(ws::AssignWorkspace, labels::Vector{Int}, len::Integer)
    copyto!(ws.labels, 1, labels, 1, len)
    return nothing
end

function set_labels_host!(ws::AssignWorkspace, labels::Vector{Int}, first::Integer, len::Integer)
    copyto!(ws.labels, 1, labels, first, len)
    return nothing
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

With `raw=true` the scores `cnorm[j] − 2⟨x, c_j⟩` are returned as they are,
without adding `‖x‖²`. Spherical mode uses this with `cnorm` set to zero: the
score is then `−2⟨x, c_j⟩`, smallest for the most similar centroid.
"""
function assign_block!(
        ws::AssignWorkspace{T},
        m::Integer,
        centers::Matrix{T},
        cnorm::Vector{T};
        second::Bool = false,
        raw::Bool = false,
        need_objective::Bool = true,
        rows::AbstractMatrix{T} = view(ws.rows, :, 1:m),
    ) where {T}
    k = size(centers, 2)
    block = size(ws.gram, 1)
    best, labels = ws.distances, ws.labels
    next, next_labels = ws.second_distances, ws.second_labels
    if k <= block
        # Single-block fast path: fuse selection, xnorm, and finiteness check
        # into one threaded pass without pre-filling best/labels.
        gram_all = view(ws.gram, 1:k, 1:m)
        mul!(gram_all, centers', rows, T(-2), T(0))
        d = size(rows, 1)
        if second
            Threads.@threads for i in 1:m
                @inbounds begin
                    score, label = T(Inf), 0
                    score2, label2 = T(Inf), 0
                    for j in 1:k
                        s = cnorm[j] + gram_all[j, i]
                        if s < score2
                            if s < score
                                score2, label2 = score, label
                                score, label = s, j
                            else
                                score2, label2 = s, j
                            end
                        end
                    end
                    if label == 0
                        best[i], labels[i] = T(Inf), 0
                        next[i], next_labels[i] = T(Inf), 0
                    elseif raw
                        best[i] = score
                        labels[i] = isfinite(score) ? label : 0
                        next[i], next_labels[i] = score2, label2
                    else
                        xnorm = zero(T)
                        @simd for l in 1:d
                            xnorm += abs2(rows[l, i])
                        end
                        dist = score + xnorm
                        if isfinite(dist)
                            best[i], labels[i] = max(dist, zero(T)), label
                        else
                            best[i], labels[i] = T(Inf), 0
                        end
                        next[i], next_labels[i] = max(score2 + xnorm, zero(T)), label2
                    end
                end
            end
        else
            Threads.@threads for i in 1:m
                @inbounds begin
                    score, label = T(Inf), 0
                    for j in 1:k
                        s = cnorm[j] + gram_all[j, i]
                        if s < score
                            score, label = s, j
                        end
                    end
                    if label == 0
                        best[i], labels[i] = T(Inf), 0
                    elseif raw
                        best[i] = score
                        labels[i] = isfinite(score) ? label : 0
                    else
                        xnorm = zero(T)
                        @simd for l in 1:d
                            xnorm += abs2(rows[l, i])
                        end
                        dist = score + xnorm
                        if isfinite(dist)
                            best[i], labels[i] = max(dist, zero(T)), label
                        else
                            best[i], labels[i] = T(Inf), 0
                        end
                    end
                end
            end
        end
        any(iszero, view(labels, 1:m)) && throw_no_nearest()
        return nothing
    end
    fill!(view(best, 1:m), T(Inf))
    fill!(view(labels, 1:m), 0)
    if second
        fill!(view(next, 1:m), T(Inf))
        fill!(view(next_labels, 1:m), 0)
    end
    for first in 1:block:k
        width = min(block, k - first + 1)
        gram = view(ws.gram, 1:width, 1:m)
        mul!(gram, view(centers, :, first:(first + width - 1))', rows, T(-2), T(0))
        if second
            Threads.@threads for i in 1:m
                @inbounds begin
                    score, label = best[i], labels[i]
                    score2, label2 = next[i], next_labels[i]
                    for j in 1:width
                        s = cnorm[first + j - 1] + gram[j, i]
                        if s < score2
                            if s < score
                                score2, label2 = score, label
                                score, label = s, first + j - 1
                            else
                                score2, label2 = s, first + j - 1
                            end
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
                        s = cnorm[first + j - 1] + gram[j, i]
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
            if raw
                isfinite(best[i]) || (labels[i] = 0)   # reported below
                continue
            end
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
    any(iszero, view(labels, 1:m)) && throw_no_nearest()
    return nothing
end

"Float type of the model for data of element type `S`: Float64 stays, others become Float32."
state_eltype(::Type{Float64}) = Float64
state_eltype(::Type) = Float32

"The workspace for `backend`: threaded host code on the CPU unless `kernels`."
function make_workspace(
        ::Type{T},
        backend,
        kernels::Bool,
        d,
        k,
        chunk_size;
        centroid_block::Integer = CENTROID_BLOCK,
        max_points = typemax(Int),
        minimal::Bool = false,
    ) where {T}
    if backend isa KA.CPU && !kernels
        return AssignWorkspace{T}(d, k, chunk_size; centroid_block, max_points, minimal)
    end
    return KernelWorkspace{T}(backend, d, k, chunk_size; centroid_block, max_points, minimal)
end

"`centers` as a `T` matrix on `backend`."
function centers_on(backend, ::Type{T}, centers::AbstractMatrix) where {T}
    if KA.get_backend(centers) == backend
        centers isa DenseMatrix{T} && return centers
        # Another element type, or a view or other wrapper: a dense copy.
        return copyto!(similar(centers, T, size(centers)), centers)
    end
    return to_backend(backend, convert(Matrix{T}, host_array(centers)))
end

"""
    one_based(A)

`A` itself, or for an array whose axes do not start at 1 a view of it that is
indexed from 1. The code below addresses points by their position `1:n`, as
the labels, the dense buffers, BLAS and the device kernels do, so arrays with
other axes are translated once, where they enter.
"""
function one_based(A::AbstractArray)
    return Base.has_offset_axes(A) ? view(A, map(UnitRange, axes(A))...) : A
end
one_based(A::Array) = A

"""
    assign(centers, X; spherical=false, chunk_size=nothing, centroid_block=$CENTROID_BLOCK) -> (labels, distances)

Assign each column of `X` to its nearest column of `centers`. Returns the
1-based labels and the squared Euclidean distances. Equal distances go to the
lowest label.

With `spherical=true`, each point goes to the centroid of highest inner
product, and the inner products are returned in place of the distances
(higher is closer). For unit-norm points and centroids these are cosine
similarities.

The computation runs where `X` lives: both outputs are arrays on the backend
of `X` (plain `Vector`s for a CPU matrix).

`chunk_size` is the number of points processed at once, and `centroid_block` is
the number of centroids scored in one BLAS call (tiling the inner-product
buffer on both CPU and GPU). Both change memory use and speed, not the result.
"""
function assign(
        centers::AbstractMatrix{<:Real},
        X::AbstractMatrix{<:Real};
        spherical::Bool = false,
        chunk_size::Union{Nothing, Integer} = nothing,
        centroid_block::Integer = CENTROID_BLOCK,
        kernels::Bool = false,
    )
    centers, X = one_based(centers), one_based(X)
    d, k = size(centers)
    size(X, 1) == d ||
        throw(DimensionMismatch("X has dimension $(size(X, 1)), the centroids have $d"))
    k >= 1 || throw(ArgumentError("there are no centroids"))
    T = state_eltype(promote_type(eltype(centers), eltype(X)))
    backend = KA.get_backend(X)
    C = centers_on(backend, T, centers)
    cnorm = KA.zeros(backend, T, k)
    spherical || column_norms!(cnorm, C)
    labels, distances = assign_scored(
        C, cnorm, X; raw = spherical, chunk_size, centroid_block, kernels
    )
    spherical && (distances .*= T(-0.5))    # scores −2⟨x, c⟩ to similarities
    return labels, distances
end

"""
Assign each column of `X` to the column `j` of `C` of lowest score
`cnorm[j] − 2⟨x, c_j⟩`. Returns the labels and the scores, with `‖x‖²` added
unless `raw`. `C` and `cnorm` are on the backend of `X`.
"""
function assign_scored(
        C::AbstractMatrix{T},
        cnorm::AbstractVector{T},
        X::AbstractMatrix;
        raw::Bool = false,
        chunk_size::Union{Nothing, Integer} = nothing,
        centroid_block::Integer = CENTROID_BLOCK,
        kernels::Bool = false,
    ) where {T}
    d, k = size(C)
    backend = KA.get_backend(X)
    n = size(X, 2)
    labels = KA.zeros(backend, Int, n)
    distances = KA.zeros(backend, T, n)
    direct = X isa DenseMatrix{T}
    ws = make_workspace(
        T, backend, kernels, d, k, chunk_size; centroid_block, max_points = n, minimal = direct
    )
    chunk = chunk_length(ws)
    for first in 1:chunk:n
        m = min(chunk, n - first + 1)
        if direct
            assign_block!(
                ws,
                m,
                C,
                cnorm;
                raw,
                need_objective = false,
                rows = view(X, :, first:(first + m - 1)),
            )
        else
            load_points!(ws, X, 1:n, first, m)
            assign_block!(ws, m, C, cnorm; raw, need_objective = false)
        end
        copyto!(labels, first, ws.labels, 1, m)
        copyto!(distances, first, ws.distances, 1, m)
    end
    return labels, distances
end
