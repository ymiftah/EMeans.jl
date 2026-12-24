# Nearest-centroid assignment on the CPU.
#
# Distances come from the expansion ‖x − c‖² = ‖x‖² − 2⟨x, c⟩ + ‖c‖², with the
# inner products computed by BLAS in blocks of points and centroids. The
# inner products are stored point-major (points × centroids), so that the
# selection runs, for each centroid, over consecutive points: a branch-free
# loop that vectorises, where a scan over the centroids of one point does not.
#
# The work is split into tiles of points and centroids whose inner products
# fit in the cache of one core. Each Julia task computes the products of its
# tile with single-threaded BLAS and selects from them at once, before they
# leave the cache. When BLAS has more threads to offer than Julia, as in a
# session started with one thread, BLAS is given large blocks instead.

"Largest number of centroids scored in one BLAS call."
const CENTROID_BLOCK = 4096

"Most points of a tile: its running best stays in the L1 cache."
const TILE_POINTS = 512

"Most centroids of a tile: with `TILE_POINTS`, the inner products stay in the L2 cache."
const TILE_CENTROIDS = 256

"Fewest points worth giving to a task of their own."
const TILE_POINTS_MIN = 16

"Most points, and most scores, of a block given to threaded BLAS: they stay in the L3 cache."
const THREADED_POINTS = 4096
const THREADED_SCORES = 2^22

"Multiplications worth starting a task for."
const TASK_WORK = 2^18

"Default budget, in elements, of the inner-product buffer."
const GRAM_BUDGET = 2^24

"Scratch memory for assigning blocks of points."
abstract type AbstractWorkspace{T <: AbstractFloat} end

"Workspace of the threaded host code, for blocks of at most `chunk` points."
mutable struct AssignWorkspace{T <: AbstractFloat} <: AbstractWorkspace{T}
    const rows::Matrix{T}        # d × chunk: the points of the block
    const gram::Matrix{T}        # room for chunk × centroid_block inner products, point-major
    const distances::Vector{T}
    const labels::Vector{Int}
    const second_distances::Vector{T}   # runner-up, filled on request
    const second_labels::Vector{Int}
    # Labels during the selection: as wide as a Float32, so that both vectorise alike.
    const running_labels::Vector{Int32}
    const running_second::Vector{Int32}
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
    k <= typemax(Int32) || throw(ArgumentError("at most $(typemax(Int32)) centroids, got $k"))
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
        Vector{Int32}(undef, chunk),
        Vector{Int32}(undef, minimal ? 0 : chunk),
        zeros(Float64, minimal ? 0 : chunk),
        0,
        Vector{Int}(undef, minimal ? 0 : chunk),
        Vector{Int}(undef, minimal ? 0 : Int(k) + 1),
    )
end

chunk_length(ws::AbstractWorkspace) = size(ws.gram, 1)

"Fewest values to update for which `foreach_range` starts tasks."
const PARALLEL_WORK = 32768

"""
    foreach_range(f, n, work)

Call `f(range)` for ranges that cover `1:n`: a single one, or one per task
when `work`, the number of values to update in all, is above
`$PARALLEL_WORK`. `f` must treat the indices independently.
"""
function foreach_range(f::F, n::Int, work::Int) where {F}
    ntasks = work > PARALLEL_WORK ? min(Threads.nthreads(), n) : 1
    ntasks <= 1 && return f(1:n)
    @sync for t in 1:ntasks
        range = ((n * (t - 1)) ÷ ntasks + 1):((n * t) ÷ ntasks)
        Threads.@spawn f(range)
    end
    return nothing
end

"Squared norm of each column (host matrix specialization; generic GPU version in kernels.jl)."
function column_norms!(out::Vector, A::Matrix)
    length(out) == size(A, 2) ||
        throw(DimensionMismatch("$(length(out)) norms for $(size(A, 2)) columns"))
    # Reading a value here costs several times less than updating one.
    foreach_range(size(A, 2), length(A) ÷ 8) do range
        @inbounds for j in range
            s = zero(eltype(out))
            @simd for l in axes(A, 1)
                s += abs2(A[l, j])
            end
            out[j] = s
        end
        return nothing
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

"Users of `with_serial_blas` at the moment, and the BLAS threads to give back after the last."
mutable struct SerialBLAS
    const lock::ReentrantLock
    users::Int
    threads::Int
end
const SERIAL_BLAS = SerialBLAS(ReentrantLock(), 0, 1)

"""
    with_serial_blas(f)

Run `f` with BLAS on one thread, so that Julia tasks can each call it without
competing for the cores. The number of BLAS threads is a setting of the whole
process: it is given back when the last concurrent call returns.
"""
function with_serial_blas(f::F) where {F}
    lock(SERIAL_BLAS.lock) do
        if SERIAL_BLAS.users == 0
            SERIAL_BLAS.threads = BLAS.get_num_threads()
            SERIAL_BLAS.threads > 1 && BLAS.set_num_threads(1)
        end
        SERIAL_BLAS.users += 1
    end
    try
        return f()
    finally
        lock(SERIAL_BLAS.lock) do
            SERIAL_BLAS.users -= 1
            if SERIAL_BLAS.users == 0 && SERIAL_BLAS.threads > 1
                BLAS.set_num_threads(SERIAL_BLAS.threads)
            end
        end
    end
end

"""
    tiling(m, d, k) -> (tile, ntasks)

Points per tile and number of tasks to assign `m` points to `k` centroids in
dimension `d`; `ntasks == 0` when the work is better left to threaded BLAS.
"""
function tiling(m::Int, d::Int, k::Int)
    # In floating point: the product may exceed an Int.
    worthwhile = Float64(m) * d * k / TASK_WORK
    tasks_of(threads) = trunc(Int, clamp(worthwhile, 1, threads))
    tasks = tasks_of(Threads.nthreads())
    # Multiples of 16 points: 64 bytes of Float32, so that no two tasks share a cache line.
    tile = min(cld(max(cld(m, tasks), TILE_POINTS_MIN), 16) * 16, TILE_POINTS)
    ntasks = clamp(cld(m, tile), 1, tasks)
    return tile, ntasks >= tasks_of(BLAS.get_num_threads()) ? ntasks : 0
end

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

The work is divided into tiles of at most `$TILE_POINTS` points and
`$TILE_CENTROIDS` centroids, no more than `size(ws.gram, 2)`: a task computes
the inner products of a tile into its own part of `ws.gram`, then selects from
them. Where BLAS has more threads than Julia can use, larger blocks are scored
instead, with one threaded BLAS call each. Each point's result depends only on
its own scores, so it does not depend on the number of tasks or the tiling.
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
    tile, ntasks = tiling(Int(m), size(centers, 1), k)
    if ntasks == 0
        assign_threaded_blas!(ws, Int(m), centers, cnorm, rows, second, raw, energy)
    else
        assign_tiled!(ws, Int(m), centers, cnorm, rows, second, raw, energy, tile, ntasks)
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

"The first `m * width` elements of `gram` past `offset`, as an `m × width` matrix."
function gram_part(gram::Matrix, offset::Int, m::Int, width::Int)
    return reshape(view(vec(gram), (offset + 1):(offset + m * width)), m, width)
end

"Assign on `ntasks` tasks, each with single-threaded BLAS, tile by tile."
function assign_tiled!(ws, m, centers, cnorm, rows, second, raw, energy, tile, ntasks)
    # Task `s` starts with tile `s`, then takes the next one nobody has.
    next = Threads.Atomic{Int}(ntasks + 1)
    args = (ws, m, centers, cnorm, rows, second, raw, energy, tile, next)
    with_serial_blas() do
        @sync begin
            for s in 2:ntasks
                Threads.@spawn assign_tiles!(args..., s)
            end
            assign_tiles!(args..., 1)
        end
    end
    return nothing
end

function assign_tiles!(
        ws::AssignWorkspace{T}, m::Int, centers, cnorm, rows, second::Bool, raw::Bool,
        energy::Bool, tile::Int, next::Threads.Atomic{Int}, task::Int,
    ) where {T}
    k = size(centers, 2)
    block = min(size(ws.gram, 2), TILE_CENTROIDS)
    # The parts of `gram` do not overlap and fit: with a single tile per task
    # they hold `m` points together, and with more every task has a full tile.
    offset = (task - 1) * tile * block
    t = task
    while (t - 1) * tile < m
        lo = (t - 1) * tile + 1
        hi = min(t * tile, m)
        points = view(rows, :, lo:hi)'
        for first in 1:block:k
            width = min(block, k - first + 1)
            gram = gram_part(ws.gram, offset, hi - lo + 1, width)
            mul!(gram, points, view(centers, :, first:(first + width - 1)), T(-2), T(0))
            select!(ws, gram, cnorm, first - 1, lo, hi, 1 - lo, second, first == 1)
        end
        finish_tile!(ws, rows, lo, hi, second, raw, energy)
        t = Threads.atomic_add!(next, 1)
    end
    return nothing
end

"Assign with threaded BLAS over blocks of points and centroids, and a threaded selection."
function assign_threaded_blas!(
        ws::AssignWorkspace{T}, m::Int, centers, cnorm, rows, second, raw, energy
    ) where {T}
    k = size(centers, 2)
    block = min(size(ws.gram, 2), THREADED_SCORES ÷ min(m, THREADED_POINTS))
    for start in 1:THREADED_POINTS:m
        stop = min(start + THREADED_POINTS - 1, m)
        points = view(rows, :, start:stop)'
        for first in 1:block:k
            width = min(block, k - first + 1)
            gram = gram_part(ws.gram, 0, stop - start + 1, width)
            mul!(gram, points, view(centers, :, first:(first + width - 1)), T(-2), T(0))
            select_block!(
                ws, gram, cnorm, rows, start, stop, first - 1, second, raw, energy,
                first == 1, first + width - 1 == k,
            )
        end
    end
    return nothing
end

# Behind a function barrier, so that the threaded closure captures nothing
# that the loops above rebind.
function select_block!(
        ws::AssignWorkspace, gram, cnorm, rows, start, stop, offset, second, raw, energy,
        init, final,
    )
    share = max(cld(stop - start + 1, Threads.nthreads()), 4 * TILE_POINTS_MIN)
    tile = min(cld(share, 16) * 16, TILE_POINTS)
    Threads.@threads for lo in start:tile:stop
        hi = min(lo + tile - 1, stop)
        select!(ws, gram, cnorm, offset, lo, hi, 1 - start, second, init)
        final && finish_tile!(ws, rows, lo, hi, second, raw, energy)
    end
    return nothing
end

"Select among the scores of `gram` for the points `lo:hi` of `ws`, with or without runner-up."
function select!(ws::AssignWorkspace, gram, cnorm, offset, lo, hi, shift, second, init)
    if second
        select_tile2!(
            ws.distances, ws.running_labels, ws.second_distances, ws.running_second,
            gram, cnorm, offset, lo, hi, shift, init,
        )
    else
        select_tile!(ws.distances, ws.running_labels, gram, cnorm, offset, lo, hi, shift, init)
    end
    return nothing
end

@inline function keep_best(best, label, s, j)
    better = s < best
    return ifelse(better, s, best), ifelse(better, j, label)
end

@inline function keep_best2(best, label, next, next_label, s, j)
    first, second = s < best, s < next
    return (
        ifelse(first, s, best),
        ifelse(first, j, label),
        ifelse(first, best, ifelse(second, s, next)),
        ifelse(first, label, ifelse(second, j, next_label)),
    )
end

"""
Lowest score `cnorm[offset + j] + gram[i + shift, j]` of the points `lo:hi`,
merged into `best` and `labels` (started afresh with `init`). The loop runs
over points for four centroids at a time: strict `<` in increasing label order
keeps the lowest label on ties, and a NaN score never wins.
"""
function select_tile!(best, labels, gram, cnorm, offset, lo, hi, shift, init)
    T = eltype(best)
    width = size(gram, 2)
    fours = width - width % 4
    @inbounds begin
        if init
            @simd for i in lo:hi
                best[i] = T(Inf)
                labels[i] = Int32(0)
            end
        end
        for j in 1:4:fours
            c1, c2 = cnorm[offset + j], cnorm[offset + j + 1]
            c3, c4 = cnorm[offset + j + 2], cnorm[offset + j + 3]
            label = Int32(offset + j)
            @simd for i in lo:hi
                b, l = best[i], labels[i]
                b, l = keep_best(b, l, c1 + gram[i + shift, j], label)
                b, l = keep_best(b, l, c2 + gram[i + shift, j + 1], label + Int32(1))
                b, l = keep_best(b, l, c3 + gram[i + shift, j + 2], label + Int32(2))
                b, l = keep_best(b, l, c4 + gram[i + shift, j + 3], label + Int32(3))
                best[i], labels[i] = b, l
            end
        end
        for j in (fours + 1):width
            c, label = cnorm[offset + j], Int32(offset + j)
            @simd for i in lo:hi
                best[i], labels[i] = keep_best(best[i], labels[i], c + gram[i + shift, j], label)
            end
        end
    end
    return nothing
end

"As `select_tile!`, keeping the runner-up too: on ties it is the higher label."
function select_tile2!(best, labels, next, next_labels, gram, cnorm, offset, lo, hi, shift, init)
    T = eltype(best)
    width = size(gram, 2)
    fours = width - width % 4
    @inbounds begin
        if init
            @simd for i in lo:hi
                best[i] = T(Inf)
                labels[i] = Int32(0)
                next[i] = T(Inf)
                next_labels[i] = Int32(0)
            end
        end
        for j in 1:4:fours
            c1, c2 = cnorm[offset + j], cnorm[offset + j + 1]
            c3, c4 = cnorm[offset + j + 2], cnorm[offset + j + 3]
            label = Int32(offset + j)
            @simd for i in lo:hi
                b, l, n, o = best[i], labels[i], next[i], next_labels[i]
                b, l, n, o = keep_best2(b, l, n, o, c1 + gram[i + shift, j], label)
                b, l, n, o = keep_best2(b, l, n, o, c2 + gram[i + shift, j + 1], label + Int32(1))
                b, l, n, o = keep_best2(b, l, n, o, c3 + gram[i + shift, j + 2], label + Int32(2))
                b, l, n, o = keep_best2(b, l, n, o, c4 + gram[i + shift, j + 3], label + Int32(3))
                best[i], labels[i], next[i], next_labels[i] = b, l, n, o
            end
        end
        for j in (fours + 1):width
            c, label = cnorm[offset + j], Int32(offset + j)
            @simd for i in lo:hi
                best[i], labels[i], next[i], next_labels[i] = keep_best2(
                    best[i], labels[i], next[i], next_labels[i], c + gram[i + shift, j], label
                )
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
        labels[i] = ws.running_labels[i]
        second && (next_labels[i] = ws.running_second[i])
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
