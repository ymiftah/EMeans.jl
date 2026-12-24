# KernelAbstractions.jl kernels: the same operations as the threaded host
# code, for arrays on any backend (CUDA, Metal, AMDGPU, oneAPI, ...).
#
# Every kernel gives each output element a single owner (a point, or a
# cluster), so there are no atomics and results do not depend on scheduling.

"Default budget, in elements, of the inner-product buffer on a device."
const DEVICE_GRAM_BUDGET = 2^26

"Scratch memory on a KernelAbstractions backend; see `AssignWorkspace`."
struct KernelWorkspace{
        T <: AbstractFloat, B, M <: AbstractMatrix{T}, V <: AbstractVector{T}, VI, VI32,
    } <: AbstractWorkspace{T}
    backend::B
    rows::M                 # d × chunk
    gram::M                 # chunk × k (row-major by point for coalesced select)
    distances::V
    labels::VI
    second_distances::V
    second_labels::VI
    index::VI32             # columns to gather, on the device (Int32)
    host_index::Vector{Int32}
    # One readback per block serves the zero check, the labels the caller
    # wants, the grouping and the objective (see `assign_block!`).
    host_labels::Vector{Int}    # chunk + 1: the last slot carries the objective
    host_objective::Vector{Float64}
    host_batch_counts::Vector{Float64}
    # Grouping of the block by label, for `accumulate_loaded!`.
    host_order::Vector{Int32}
    host_offsets::Vector{Int32} # k + 1
    host_cursor::Vector{Int32}  # k
    order::VI32             # points grouped by cluster
    offsets::VI32           # cluster j owns order[offsets[j]:offsets[j+1]-1]
    projection::V           # ⟨x − c_a, u_a⟩ of each point
end

function KernelWorkspace{T}(
        backend,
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
        min(clamp(DEVICE_GRAM_BUDGET ÷ block, 1, 65536), max(Int(max_points), 1))
    else
        chunk_size >= 1 ||
            throw(ArgumentError("chunk_size must be positive, got $chunk_size"))
        Int(chunk_size)
    end
    rows = minimal ? KA.zeros(backend, T, 0, 0) : KA.zeros(backend, T, d, chunk)
    gram = KA.zeros(backend, T, chunk, block)
    distances = KA.zeros(backend, T, chunk)
    labels = KA.zeros(backend, Int, chunk + 1)
    index = KA.zeros(backend, Int32, minimal ? 0 : chunk)
    return KernelWorkspace{
        T, typeof(backend), typeof(gram), typeof(distances), typeof(labels), typeof(index),
    }(
        backend,
        rows,
        gram,
        distances,
        labels,
        KA.zeros(backend, T, minimal ? 0 : chunk),
        KA.zeros(backend, Int, minimal ? 0 : chunk),
        index,
        Vector{Int32}(undef, minimal ? 0 : chunk),
        Vector{Int}(undef, minimal ? 0 : chunk + 1),
        zeros(1),
        zeros(minimal ? 0 : k),
        Vector{Int32}(undef, minimal ? 0 : chunk),
        Vector{Int32}(undef, minimal ? 0 : k + 1),
        Vector{Int32}(undef, minimal ? 0 : k),
        KA.zeros(backend, Int32, minimal ? 0 : chunk),
        KA.zeros(backend, Int32, minimal ? 0 : k + 1),
        KA.zeros(backend, T, minimal ? 0 : chunk),
    )
end

"Copy a host array to `backend`."
function to_backend(backend, host::AbstractArray)
    return copyto!(KA.allocate(backend, eltype(host), size(host)), host)
end
to_backend(::KA.CPU, host::Array) = host

"A host `Array` with the contents of `x`; `x` itself when it already is one."
host_array(x::Array) = x
host_array(x::AbstractArray) = Array(x)

@kernel function colnorms_kernel!(out, @Const(A))
    tid = @index(Local, Linear)
    j = @uniform @index(Group, Linear)
    B = @uniform @groupsize()[1]
    d = @uniform size(A, 1)
    T = eltype(out)
    s = zero(T)
    @inbounds begin
        l = tid
        while l <= d
            s += abs2(A[l, j])
            l += B
        end
    end
    total = @groupreduce(+, s, zero(T))
    if tid == 1
        @inbounds out[j] = total
    end
end

function column_norms!(out::AbstractVector, A::AbstractMatrix)
    backend = KA.get_backend(A)
    d, k = size(A)
    if d <= 32
        colnorms_kernel!(backend, 32)(out, A; ndrange = (32 * k,))
    elseif d <= 64
        colnorms_kernel!(backend, 64)(out, A; ndrange = (64 * k,))
    elseif d <= 128
        colnorms_kernel!(backend, 128)(out, A; ndrange = (128 * k,))
    else
        colnorms_kernel!(backend, 256)(out, A; ndrange = (256 * k,))
    end
    backend isa KA.CPU && KA.synchronize(backend)
    return out
end

@kernel function gather_kernel!(rows, @Const(X), @Const(index))
    l, i = @index(Global, NTuple)
    @inbounds rows[l, i] = X[l, index[i]]
end

# Kernels on a device are queued in order, and reading a result back waits for
# them: a synchronization per kernel is a round trip. Host arrays are read
# directly, so on the CPU backend every kernel is waited for.
sync_host(ws::KernelWorkspace) = ws.backend isa KA.CPU && KA.synchronize(ws.backend)

function load_points!(
        ws::KernelWorkspace, X::AbstractMatrix, index, first::Integer, len::Integer
    )
    if index isa AbstractUnitRange{<:Integer} && eltype(X) === eltype(ws.rows)
        start = index[first]
        copyto!(view(ws.rows, :, 1:len), view(X, :, start:(start + len - 1)))
        sync_host(ws)
        return nothing
    end
    host = ws.host_index
    # Column indices are transferred as Int32 (supports up to 2^31 - 1 points).
    @inbounds for i in 1:len
        host[i] = Int32(index[first + i - 1])
    end
    copyto!(ws.index, 1, host, 1, len)
    gather_kernel!(ws.backend)(ws.rows, X, ws.index; ndrange = (size(ws.rows, 1), len))
    sync_host(ws)
    return nothing
end

@kernel function select_kernel!(
        labels,
        distances,
        second_labels,
        second_distances,
        @Const(gram),
        @Const(cnorm),
        @Const(rows),
        offset::Int32,
        ::Val{SECOND},
        ::Val{RAW},
        ::Val{INIT},
        ::Val{FINAL},
    ) where {SECOND, RAW, INIT, FINAL}
    i = @index(Global, Linear)
    @inbounds begin
        T = eltype(distances)
        width = Int32(size(gram, 2))
        if INIT
            score, label = T(Inf), Int32(0)
            score2, label2 = T(Inf), Int32(0)
        else
            score, label = distances[i], Int32(labels[i])
            score2, label2 = if SECOND
                second_distances[i], Int32(second_labels[i])
            else
                T(Inf), Int32(0)
            end
        end
        j = Int32(1)
        k4 = width - Int32(3)
        while j <= k4
            g0 = offset + j
            g1 = g0 + Int32(1)
            g2 = g0 + Int32(2)
            g3 = g0 + Int32(3)
            s0 = cnorm[g0] + gram[i, j]
            s1 = cnorm[g1] + gram[i, j + Int32(1)]
            s2 = cnorm[g2] + gram[i, j + Int32(2)]
            s3 = cnorm[g3] + gram[i, j + Int32(3)]
            if SECOND
                if s0 < score2
                    if s0 < score
                        score2, label2 = score, label
                        score, label = s0, g0
                    else
                        score2, label2 = s0, g0
                    end
                end
                if s1 < score2
                    if s1 < score
                        score2, label2 = score, label
                        score, label = s1, g1
                    else
                        score2, label2 = s1, g1
                    end
                end
                if s2 < score2
                    if s2 < score
                        score2, label2 = score, label
                        score, label = s2, g2
                    else
                        score2, label2 = s2, g2
                    end
                end
                if s3 < score2
                    if s3 < score
                        score2, label2 = score, label
                        score, label = s3, g3
                    else
                        score2, label2 = s3, g3
                    end
                end
            else
                if s0 < score
                    score, label = s0, g0
                end
                if s1 < score
                    score, label = s1, g1
                end
                if s2 < score
                    score, label = s2, g2
                end
                if s3 < score
                    score, label = s3, g3
                end
            end
            j += Int32(4)
        end
        while j <= width
            g = offset + j
            s = cnorm[g] + gram[i, j]
            if SECOND
                if s < score2
                    if s < score
                        score2, label2 = score, label
                        score, label = s, g
                    else
                        score2, label2 = s, g
                    end
                end
            else
                if s < score
                    score, label = s, g
                end
            end
            j += Int32(1)
        end
        if FINAL
            xnorm = zero(T)
            if !RAW
                for l in axes(rows, 1)
                    xnorm += abs2(rows[l, i])
                end
            end
            dist = score + xnorm
            if label != Int32(0) && isfinite(dist)
                distances[i] = RAW ? dist : max(dist, zero(T))
                labels[i] = Int(label)
            else
                distances[i] = T(Inf)
                labels[i] = 0             # reported by the caller
            end
            if SECOND
                second_distances[i] = RAW ? score2 : max(score2 + xnorm, zero(T))
                second_labels[i] = Int(label2)
            end
        else
            distances[i] = score
            labels[i] = Int(label)
            if SECOND
                second_distances[i] = score2
                second_labels[i] = Int(label2)
            end
        end
    end
end

function launch_select!(
        ws::KernelWorkspace,
        gram,
        cnorm,
        rows,
        offset::Int32,
        m::Integer,
        second::Bool,
        raw::Bool,
        ::Val{INIT},
        ::Val{FINAL},
    ) where {INIT, FINAL}
    if second
        if raw
            select_kernel!(ws.backend, 128)(
                ws.labels,
                ws.distances,
                ws.second_labels,
                ws.second_distances,
                gram,
                cnorm,
                rows,
                offset,
                Val(true),
                Val(true),
                Val(INIT),
                Val(FINAL);
                ndrange = m,
            )
        else
            select_kernel!(ws.backend, 128)(
                ws.labels,
                ws.distances,
                ws.second_labels,
                ws.second_distances,
                gram,
                cnorm,
                rows,
                offset,
                Val(true),
                Val(false),
                Val(INIT),
                Val(FINAL);
                ndrange = m,
            )
        end
    else
        if raw
            select_kernel!(ws.backend, 128)(
                ws.labels,
                ws.distances,
                ws.second_labels,
                ws.second_distances,
                gram,
                cnorm,
                rows,
                offset,
                Val(false),
                Val(true),
                Val(INIT),
                Val(FINAL);
                ndrange = m,
            )
        else
            select_kernel!(ws.backend, 128)(
                ws.labels,
                ws.distances,
                ws.second_labels,
                ws.second_distances,
                gram,
                cnorm,
                rows,
                offset,
                Val(false),
                Val(false),
                Val(INIT),
                Val(FINAL);
                ndrange = m,
            )
        end
    end
    return nothing
end

# The objective of a block rides along with its labels: the sum of the
# distances, as the bits of a float in the slot after the last label, so that
# one readback brings both.
float_bits(x::Float32) = Int(reinterpret(Int32, x))
float_bits(x::Float64) = reinterpret(Int, x)
bits_float(::Type{Float32}, b::Int) = reinterpret(Float32, Int32(b))
bits_float(::Type{Float64}, b::Int) = reinterpret(Float64, b)

@kernel function block_objective_kernel!(labels, @Const(distances), m::Int)
    tid = @index(Local, Linear)
    B = @uniform @groupsize()[1]
    T = eltype(distances)
    s = zero(T)
    @inbounds begin
        i = tid
        while i <= m
            s += distances[i]
            i += B
        end
    end
    total = @groupreduce(+, s, zero(T))
    if tid == 1
        @inbounds labels[m + 1] = float_bits(total)
    end
end

function assign_block!(
        ws::KernelWorkspace{T},
        m::Integer,
        centers::AbstractMatrix{T},
        cnorm::AbstractVector{T};
        second::Bool = false,
        raw::Bool = false,
        need_objective::Bool = true,
        energy::Bool = false,      # host workspaces only; see `rows_energy`
        rows::AbstractMatrix{T} = view(ws.rows, :, 1:m),
    ) where {T}
    need_objective &&
        isempty(ws.host_labels) &&
        throw(ArgumentError("assign_block! with need_objective=true requires a full workspace"))
    # Contiguous m × width view of ws.gram so cuBLAS, MPS, and other BLAS backends
    # always see a dense destination even when m < chunk or k > block.
    k = size(centers, 2)
    block = size(ws.gram, 2)
    if k <= block
        gram = reshape(view(vec(ws.gram), 1:(m * k)), m, k)
        mul!(gram, rows', centers, T(-2), T(0))
        launch_select!(
            ws, gram, cnorm, rows, Int32(0), m, second, raw, Val(true), Val(true)
        )
    else
        for first in 1:block:k
            width = min(block, k - first + 1)
            gram = reshape(view(vec(ws.gram), 1:(m * width)), m, width)
            mul!(gram, rows', view(centers, :, first:(first + width - 1)), T(-2), T(0))
            offset = Int32(first - 1)
            is_first = first == 1
            is_last = first + width - 1 == k
            if is_first
                launch_select!(
                    ws, gram, cnorm, rows, offset, m, second, raw, Val(true), Val(false)
                )
            elseif is_last
                launch_select!(
                    ws, gram, cnorm, rows, offset, m, second, raw, Val(false), Val(true)
                )
            else
                launch_select!(
                    ws, gram, cnorm, rows, offset, m, second, raw, Val(false), Val(false)
                )
            end
        end
    end
    if need_objective
        block_objective_kernel!(ws.backend, 256)(
            ws.labels, ws.distances, Int(m); ndrange = (256,)
        )
        sync_host(ws)
        # The only readback of the block: it waits for the kernels above.
        copyto!(ws.host_labels, 1, ws.labels, 1, m + 1)
        ws.host_objective[1] = Float64(bits_float(T, ws.host_labels[m + 1]))
        any(iszero, view(ws.host_labels, 1:m)) && throw_no_nearest()
    else
        sync_host(ws)
        any(iszero, view(ws.labels, 1:m)) && throw_no_nearest()
    end
    return nothing
end

block_objective(ws::KernelWorkspace, len::Integer) = ws.host_objective[1]

batch_counts_host(ws::KernelWorkspace, _) = ws.host_batch_counts

"""
The labels of the block on the host, valid after `assign_block!(...; need_objective=true)`
or `set_labels!` / `set_labels_host!`. Not refreshed when `need_objective=false`.
"""
labels_host(ws::KernelWorkspace) = ws.host_labels

function set_labels!(ws::KernelWorkspace, labels::Vector{Int}, len::Integer)
    return set_labels!(ws, labels, 1, len)
end

function set_labels!(ws::KernelWorkspace, labels::Vector{Int}, first::Integer, len::Integer)
    copyto!(ws.host_labels, 1, labels, first, len)
    copyto!(ws.labels, 1, ws.host_labels, 1, len)
    return nothing
end

"Update host labels only (sufficient for `accumulate_loaded!` when `axis_sums === nothing`)."
function set_labels_host!(ws::KernelWorkspace, labels::Vector{Int}, first::Integer, len::Integer)
    copyto!(ws.host_labels, 1, labels, first, len)
    return nothing
end

# A scan of all labels per cluster costs O(k·m) reads per block, and is
# slow on a device. Instead the labels are grouped on the host by a stable
# counting sort, and each output element sums over its cluster's segment.
"Group the first `len` points by label: `order` and `offsets` on the host."
function group_by_label!(ws::KernelWorkspace, len::Integer)
    labels, order = ws.host_labels, ws.host_order
    offsets, cursor = ws.host_offsets, ws.host_cursor
    k = length(cursor)
    fill!(offsets, Int32(0))
    for i in 1:len             # checked: a label outside 1:k is a bug upstream
        offsets[labels[i] + 1] += Int32(1)
    end
    offsets[1] = Int32(1)
    @inbounds for j in 1:k
        offsets[j + 1] += offsets[j]
        cursor[j] = offsets[j]
    end
    @inbounds for i in 1:len
        a = labels[i]
        pos = cursor[a]
        order[pos] = Int32(i)
        cursor[a] = pos + Int32(1)
    end
    return nothing
end

@kernel function projection_kernel!(
        projection, @Const(rows), @Const(labels), @Const(centers), @Const(cluster_axes)
    )
    i = @index(Global, Linear)
    @inbounds begin
        j = labels[i]
        p = zero(eltype(projection))
        for l in axes(rows, 1)
            p += (rows[l, i] - centers[l, j]) * cluster_axes[l, j]
        end
        projection[i] = p
    end
end

# One work item per output element, so no two items write the same one. The
# first row of items also owns the cluster's count and removal margin.
@kernel function accumulate_kernel!(
        sums,
        counts,
        axis_sums,
        removal,
        @Const(rows),
        @Const(order),
        @Const(offsets),
        @Const(centers),
        @Const(projection),
        @Const(distances),
        @Const(second_distances),
    )
    l, j = @index(Global, NTuple)
    @inbounds begin
        first, last = offsets[j], offsets[j + 1] - 1
        first > last && return
        T = eltype(rows)
        total = zero(T)
        axis_total = zero(T)
        margin_sum = zero(T)
        c_lj = axis_sums !== nothing ? centers[l, j] : zero(T)
        for t in first:last
            i = order[t]
            x = rows[l, i]
            total += x
            if axis_sums !== nothing
                axis_total += projection[i] * (x - c_lj)
            end
            if removal !== nothing && l == 1
                margin = second_distances[i] - distances[i]
                margin_sum += ifelse(isfinite(margin), margin, zero(T))
            end
        end
        sums[l, j] += total
        if axis_sums !== nothing
            axis_sums[l, j] += axis_total
        end
        if l == 1
            counts[j] += eltype(counts)(last - first + 1)
            if removal !== nothing
                removal[j] += margin_sum
            end
        end
    end
end

function accumulate_loaded!(
        ws::KernelWorkspace,
        len::Integer,
        sums,
        counts,
        axis_sums,
        centers,
        cluster_axes,
        removal;
        tally::Bool = true,
    )
    group_by_label!(ws, len)       # the labels are on the host already
    copyto!(ws.order, 1, ws.host_order, 1, len)
    copyto!(ws.offsets, ws.host_offsets)
    if tally
        @inbounds for j in eachindex(ws.host_batch_counts)
            ws.host_batch_counts[j] += ws.host_offsets[j + 1] - ws.host_offsets[j]
        end
    end
    if axis_sums !== nothing
        projection_kernel!(ws.backend)(
            ws.projection, ws.rows, ws.labels, centers, cluster_axes; ndrange = len
        )
    end
    accumulate_kernel!(ws.backend)(
        sums,
        counts,
        axis_sums,
        removal,
        ws.rows,
        ws.order,
        ws.offsets,
        centers,
        ws.projection,
        ws.distances,
        ws.second_distances;
        ndrange = size(sums),
    )
    sync_host(ws)
    return nothing
end

@kernel function ema_centers_kernel!(
        centers,
        @Const(usage),
        sums,
        @Const(counts),
        pass_sums,
        alpha,
        decay,
        ::Val{REPLACE},
        ::Val{ZERO_BATCH},
    ) where {REPLACE, ZERO_BATCH}
    l, j = @index(Global, NTuple)
    @inbounds begin
        count = counts[j]
        if count > 0
            T = eltype(centers)
            s = sums[l, j]
            if pass_sums !== nothing
                pass_sums[l, j] += T(s)
            end
            retained = REPLACE ? zero(T) : usage[j] * decay
            added = alpha * T(count)
            mass = retained + added
            weight = added / mass
            mean_val = T(s / count)
            if weight == 1
                centers[l, j] = mean_val
            else
                centers[l, j] += weight * (mean_val - centers[l, j])
            end
            if ZERO_BATCH
                sums[l, j] = zero(eltype(sums))
            end
        elseif ZERO_BATCH
            sums[l, j] = zero(eltype(sums))
        end
    end
end

@kernel function ema_usage_kernel!(
        usage,
        counts,
        removal,
        batch_removal,
        alpha,
        decay,
        ::Val{REPLACE},
        ::Val{ZERO_BATCH},
    ) where {REPLACE, ZERO_BATCH}
    j = @index(Global, Linear)
    @inbounds begin
        T = eltype(usage)
        count = counts[j]
        if count > 0
            retained = REPLACE ? zero(T) : usage[j] * decay
            usage[j] = retained + alpha * T(count)
            if ZERO_BATCH
                counts[j] = zero(eltype(counts))
            end
        elseif !REPLACE
            usage[j] *= decay
        end
        if removal !== nothing && batch_removal !== nothing
            removal[j] = decay * removal[j] + alpha * batch_removal[j]
            batch_removal[j] = zero(T)
        end
    end
end

function ema_update!(
        ws::KernelWorkspace{T},
        centers,
        usage,
        sums,
        counts,
        alpha::Float64;
        pass_sums = nothing,
        removal = nothing,
        batch_removal = nothing,
        zero_batch::Bool = false,
    ) where {T}
    a, d = T(alpha), T(1.0 - alpha)
    if alpha == 1
        if zero_batch
            ema_centers_kernel!(ws.backend)(
                centers,
                usage,
                sums,
                counts,
                pass_sums,
                a,
                d,
                Val(true),
                Val(true);
                ndrange = size(centers),
            )
            ema_usage_kernel!(ws.backend)(
                usage,
                counts,
                removal,
                batch_removal,
                a,
                d,
                Val(true),
                Val(true);
                ndrange = length(usage),
            )
        else
            ema_centers_kernel!(ws.backend)(
                centers,
                usage,
                sums,
                counts,
                pass_sums,
                a,
                d,
                Val(true),
                Val(false);
                ndrange = size(centers),
            )
            ema_usage_kernel!(ws.backend)(
                usage,
                counts,
                removal,
                batch_removal,
                a,
                d,
                Val(true),
                Val(false);
                ndrange = length(usage),
            )
        end
    else
        if zero_batch
            ema_centers_kernel!(ws.backend)(
                centers,
                usage,
                sums,
                counts,
                pass_sums,
                a,
                d,
                Val(false),
                Val(true);
                ndrange = size(centers),
            )
            ema_usage_kernel!(ws.backend)(
                usage,
                counts,
                removal,
                batch_removal,
                a,
                d,
                Val(false),
                Val(true);
                ndrange = length(usage),
            )
        else
            ema_centers_kernel!(ws.backend)(
                centers,
                usage,
                sums,
                counts,
                pass_sums,
                a,
                d,
                Val(false),
                Val(false);
                ndrange = size(centers),
            )
            ema_usage_kernel!(ws.backend)(
                usage,
                counts,
                removal,
                batch_removal,
                a,
                d,
                Val(false),
                Val(false);
                ndrange = length(usage),
            )
        end
    end
    sync_host(ws)
    return nothing
end

# ‖U‖² can leave the range of Float32 where U itself does not: `stats` is U
# divided by a scale that falls to 2^-32. The host sums it in Float64, which not
# every device has, so here U is first divided by its largest absolute value.
@kernel function axes_kernel!(stats, batch, cluster_axes, @Const(counts), weight)
    tid = @index(Local, Linear)
    j = @uniform @index(Group, Linear)
    B = @uniform @groupsize()[1]
    d = @uniform size(stats, 1)
    T = eltype(stats)
    active = @uniform @inbounds counts[j] > 0
    local_largest = zero(T)
    if active
        @inbounds begin
            l = tid
            while l <= d
                v = stats[l, j] + weight * batch[l, j]
                stats[l, j] = v
                batch[l, j] = zero(T)
                local_largest = max(local_largest, abs(v))
                l += B
            end
        end
    end
    largest = @groupreduce(max, local_largest, zero(T))
    local_norm2 = zero(T)
    if largest > 0
        @inbounds begin
            l = tid
            while l <= d
                local_norm2 += abs2(stats[l, j] / largest)
                l += B
            end
        end
    end
    norm2 = @groupreduce(+, local_norm2, zero(T))
    if largest > 0
        inverse = one(T) / sqrt(norm2)
        @inbounds begin
            l = tid
            while l <= d
                cluster_axes[l, j] = (stats[l, j] / largest) * inverse
                l += B
            end
        end
    end
end

function axes_update!(
        ws::KernelWorkspace{T}, stats, batch, cluster_axes, counts, weight::Float64
    ) where {T}
    d, k = size(stats)
    w = T(weight)
    if d <= 32
        axes_kernel!(ws.backend, 32)(stats, batch, cluster_axes, counts, w; ndrange = (32 * k,))
    elseif d <= 64
        axes_kernel!(ws.backend, 64)(stats, batch, cluster_axes, counts, w; ndrange = (64 * k,))
    elseif d <= 128
        axes_kernel!(ws.backend, 128)(
            stats, batch, cluster_axes, counts, w; ndrange = (128 * k,)
        )
    else
        axes_kernel!(ws.backend, 256)(
            stats, batch, cluster_axes, counts, w; ndrange = (256 * k,)
        )
    end
    sync_host(ws)
    return nothing
end
