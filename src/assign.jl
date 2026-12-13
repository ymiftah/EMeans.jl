# Nearest-centroid assignment on the CPU.
#
# Distances come from the expansion ‖x − c‖² = ‖x‖² − 2⟨x, c⟩ + ‖c‖², with the
# inner products computed by BLAS in blocks of points and centroids. The
# inner products are stored point-major (points × centroids), so that the
# selection runs, for each centroid, over consecutive points: a branch-free
# loop that vectorises, where a scan over the centroids of one point does not.

"Largest number of centroids scored in one BLAS call."
const CENTROID_BLOCK = 4096

"Default budget, in elements, of the inner-product buffer."
const GRAM_BUDGET = 2^24

"Scratch memory for assigning blocks of points."
abstract type AbstractWorkspace{T <: AbstractFloat} end

"Workspace of the threaded host code, for blocks of at most `chunk` points."
mutable struct AssignWorkspace{T <: AbstractFloat} <: AbstractWorkspace{T}
    const rows::Matrix{T}        # d × chunk: the points of the block
    const gram::Matrix{T}        # chunk × centroid_block: inner products, point-major
    const distances::Vector{T}
    const labels::Vector{Int}
    const second_distances::Vector{T}   # runner-up, filled on request
    const second_labels::Vector{Int}
    const row_energy::Vector{Float64}   # ‖x‖² of each point, filled on request
    energy_points::Int                  # points of `rows` that `row_energy` holds
    # Grouping of the points by label, for `accumulate_block!`.
    const order::Vector{Int}            # chunk
    const offsets::Vector{Int}          # k + 1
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
        Matrix{T}(undef, chunk, block),
        Vector{T}(undef, chunk),
        Vector{Int}(undef, chunk),
        Vector{T}(undef, minimal ? 0 : chunk),
        Vector{Int}(undef, minimal ? 0 : chunk),
        zeros(Float64, minimal ? 0 : chunk),
        0,
        Vector{Int}(undef, minimal ? 0 : chunk),
        Vector{Int}(undef, minimal ? 0 : Int(k) + 1),
    )
end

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
    ws.energy_points = 0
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

"Most points per task in the selection: their running best stays in the L1 cache."
const SELECT_TILE = 1024

"""
Fewest points per task in the selection, so that each task has work to
vectorise. Blocks of at most this many points are selected on one task, which
for a very large `k` can be slower than spreading their few points over the
threads.
"""
const SELECT_TILE_MIN = 64

"""
    assign_block!(ws, m, centers, cnorm; second=false, raw=false, energy=false,
                  rows=view(ws.rows, :, 1:m))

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

With `energy=true`, `ws.row_energy[1:m]` also receives `‖x‖²` of each point,
summed in `Float64`; `rows_energy` reads them back when they are those of
`ws.rows`.

`rows` replaces the points of `ws.rows`, for instance by columns of the data
themselves. `need_objective` is used by the device workspace only.

The centroids are scored in blocks of `size(ws.gram, 2)`: one BLAS call per
block into the point-major `ws.gram`, then a threaded selection over tiles of
at most `$SELECT_TILE` points. Each point's result depends only on its own
scores, so it does not depend on the number of threads or the tiling.
"""
function assign_block!(
        ws::AssignWorkspace{T},
        m::Integer,
        centers::Matrix{T},
        cnorm::Vector{T};
        second::Bool = false,
        raw::Bool = false,
        need_objective::Bool = true,
        energy::Bool = false,
        rows::AbstractMatrix{T} = view(ws.rows, :, 1:m),
    ) where {T}
    k = size(centers, 2)
    k >= 1 || throw(ArgumentError("there are no centroids"))
    block = size(ws.gram, 2)
    # The selection writes the per-point buffers without bounds checks.
    0 <= m <= size(ws.gram, 1) || throw(
        ArgumentError("the workspace holds $(size(ws.gram, 1)) points, not $m")
    )
    size(rows, 2) == m && length(cnorm) == k || throw(
        DimensionMismatch("expected $m points and $k centroid norms")
    )
    second && length(ws.second_labels) < m && throw(
        ArgumentError("this workspace keeps no runner-up; build it with minimal=false")
    )
    energy && length(ws.row_energy) < m && throw(
        ArgumentError("this workspace keeps no row energy; build it with minimal=false")
    )
    ws.energy_points = 0
    for first in 1:block:k
        width = min(block, k - first + 1)
        gram = view(ws.gram, 1:m, 1:width)
        mul!(gram, rows', view(centers, :, first:(first + width - 1)), T(-2), T(0))
        select_block!(
            ws, gram, cnorm, rows, m, first - 1, second, raw, energy,
            first == 1, first + width - 1 == k,
        )
    end
    any(iszero, view(ws.labels, 1:m)) && throw_no_nearest()
    # The energies stand for `ws.rows` only when the points came from its first `m` columns.
    is_ws_rows =
        rows === ws.rows || (
        rows isa SubArray &&
            parent(rows) === ws.rows &&
            parentindices(rows) == (axes(ws.rows, 1), 1:Int(m))
    )
    energy && is_ws_rows && (ws.energy_points = m)
    return nothing
end

# Behind a function barrier, so that the threaded closure captures nothing
# that the loop above rebinds.
function select_block!(
        ws::AssignWorkspace{T}, gram, cnorm, rows, m, offset, second, raw, energy, init, final
    ) where {T}
    raw_tile = clamp(cld(m, Threads.nthreads()), SELECT_TILE_MIN, SELECT_TILE)
    # Round up to 16 elements (64 bytes for Float32) to avoid false sharing at tile ends.
    tile = cld(raw_tile, 16) * 16
    Threads.@threads for lo in 1:tile:m
        hi = min(lo + tile - 1, m)
        if second
            select_tile2!(
                ws.distances, ws.labels, ws.second_distances, ws.second_labels,
                gram, cnorm, offset, lo, hi, init,
            )
        else
            select_tile!(ws.distances, ws.labels, gram, cnorm, offset, lo, hi, init)
        end
        final && finish_tile!(ws, rows, lo, hi, second, raw, energy)
    end
    return nothing
end

"""
Lowest score `cnorm[offset + j] + gram[i, j]` of the points `lo:hi`, merged
into `best` and `labels` (started afresh with `init`). The loop runs over
points for each centroid: strict `<` in increasing label order keeps the
lowest label on ties, and a NaN score never wins.
"""
function select_tile!(best, labels, gram, cnorm, offset, lo, hi, init)
    T = eltype(best)
    @inbounds begin
        if init
            @simd for i in lo:hi
                best[i] = T(Inf)
                labels[i] = 0
            end
        end
        for j in axes(gram, 2)
            c = cnorm[offset + j]
            label = offset + j
            @simd for i in lo:hi
                s = c + gram[i, j]
                better = s < best[i]
                best[i] = ifelse(better, s, best[i])
                labels[i] = ifelse(better, label, labels[i])
            end
        end
    end
    return nothing
end

"As `select_tile!`, keeping the runner-up too: on ties it is the higher label."
function select_tile2!(best, labels, next, next_labels, gram, cnorm, offset, lo, hi, init)
    T = eltype(best)
    @inbounds begin
        if init
            @simd for i in lo:hi
                best[i] = T(Inf)
                labels[i] = 0
                next[i] = T(Inf)
                next_labels[i] = 0
            end
        end
        for j in axes(gram, 2)
            c = cnorm[offset + j]
            label = offset + j
            @simd for i in lo:hi
                s = c + gram[i, j]
                b1, b2 = best[i], next[i]
                l1 = labels[i]
                lt1 = s < b1
                lt2 = s < b2
                next[i] = ifelse(lt1, b1, ifelse(lt2, s, b2))
                next_labels[i] = ifelse(lt1, l1, ifelse(lt2, label, next_labels[i]))
                best[i] = ifelse(lt1, s, b1)
                labels[i] = ifelse(lt1, label, l1)
            end
        end
    end
    return nothing
end

"""
Turn the scores of the points `lo:hi` into results: add `‖x‖²` unless `raw`,
clamp at zero, and give label 0 (reported by the caller) to a point whose
best score is not finite. With `energy`, also store `‖x‖²` in `Float64`.
"""
function finish_tile!(ws::AssignWorkspace{T}, rows, lo, hi, second, raw, energy) where {T}
    best, labels = ws.distances, ws.labels
    next, next_labels = ws.second_distances, ws.second_labels
    @inbounds for i in lo:hi
        if energy
            e = 0.0
            @simd for l in axes(rows, 1)
                e += abs2(Float64(rows[l, i]))
            end
            ws.row_energy[i] = e
        end
        if labels[i] == 0
            best[i] = T(Inf)
            if second
                next[i], next_labels[i] = T(Inf), 0
            end
        elseif raw
            isfinite(best[i]) || (labels[i] = 0)
        else
            xnorm = zero(T)
            @simd for l in axes(rows, 1)
                xnorm += abs2(rows[l, i])
            end
            dist = best[i] + xnorm
            if isfinite(dist)
                best[i] = max(dist, zero(T))
            else
                best[i], labels[i] = T(Inf), 0
            end
            second && (next[i] = max(next[i] + xnorm, zero(T)))
        end
    end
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
