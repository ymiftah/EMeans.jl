# KernelAbstractions.jl kernels: the same operations as the threaded host
# code, for arrays on any backend (CUDA, Metal, AMDGPU, oneAPI, ...).
#
# Every kernel gives each output element a single owner (a point, or a
# cluster), so there are no atomics and results do not depend on scheduling.

"Default budget, in elements, of the inner-product buffer on a device."
const DEVICE_GRAM_BUDGET = 2^26

"Scratch memory on a KernelAbstractions backend; see `AssignWorkspace`."
struct KernelWorkspace{T<:AbstractFloat,B,M<:AbstractMatrix{T},V<:AbstractVector{T},VI} <:
       AbstractWorkspace{T}
    backend::B
    rows::M                 # d × chunk
    gram::M                 # k × chunk
    distances::V
    labels::VI
    second_distances::V
    second_labels::VI
    index::VI               # columns to gather, on the device
    host_index::Vector{Int}
    # One readback per block serves the zero check, the labels the caller
    # wants, the grouping and the objective (see `assign_block!`).
    host_labels::Vector{Int}    # chunk + 1: the last slot carries the objective
    host_objective::Vector{Float64}
    block_sum::M            # 1 × 1
    host_batch_counts::Vector{Float64}
    # Grouping of the block by label, for `accumulate_loaded!`.
    host_order::Vector{Int}
    host_offsets::Vector{Int}   # k + 1
    host_cursor::Vector{Int}    # k
    order::VI               # points grouped by cluster
    offsets::VI             # cluster j owns order[offsets[j]:offsets[j+1]-1]
    projection::V           # ⟨x − c_a, u_a⟩ of each point
end

function KernelWorkspace{T}(
    backend,
    d::Integer,
    k::Integer,
    chunk_size::Union{Nothing,Integer}=nothing;
    max_points::Integer=typemax(Int),
) where {T}
    chunk = if chunk_size === nothing
        min(clamp(DEVICE_GRAM_BUDGET ÷ Int(k), 1, 65536), max(Int(max_points), 1))
    else
        chunk_size >= 1 ||
            throw(ArgumentError("chunk_size must be positive, got $chunk_size"))
        Int(chunk_size)
    end
    rows = KA.zeros(backend, T, d, chunk)
    gram = KA.zeros(backend, T, k, chunk)
    distances = KA.zeros(backend, T, chunk)
    labels = KA.zeros(backend, Int, chunk + 1)
    return KernelWorkspace{T,typeof(backend),typeof(rows),typeof(distances),typeof(labels)}(
        backend,
        rows,
        gram,
        distances,
        labels,
        KA.zeros(backend, T, chunk),
        KA.zeros(backend, Int, chunk),
        KA.zeros(backend, Int, chunk),
        Vector{Int}(undef, chunk),
        Vector{Int}(undef, chunk + 1),
        zeros(1),
        KA.zeros(backend, T, 1, 1),
        zeros(k),
        Vector{Int}(undef, chunk),
        Vector{Int}(undef, k + 1),
        Vector{Int}(undef, k),
        KA.zeros(backend, Int, chunk),
        KA.zeros(backend, Int, k + 1),
        KA.zeros(backend, T, chunk),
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
    host = ws.host_index
    @inbounds for i in 1:len
        host[i] = index[first + i - 1]
    end
    copyto!(ws.index, 1, host, 1, len)
    gather_kernel!(ws.backend)(ws.rows, X, ws.index; ndrange=(size(ws.rows, 1), len))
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
    second::Bool,
    raw::Bool,
)
    i = @index(Global, Linear)
    @inbounds begin
        T = eltype(distances)
        score, label = T(Inf), 0
        score2, label2 = T(Inf), 0
        for j in axes(gram, 1)
            s = cnorm[j] - 2 * gram[j, i]
            if s < score
                score2, label2 = score, label
                score, label = s, j
            elseif s < score2
                score2, label2 = s, j
            end
        end
        xnorm = zero(T)
        if !raw
            for l in axes(rows, 1)
                xnorm += abs2(rows[l, i])
            end
        end
        dist = score + xnorm
        if label != 0 && isfinite(dist)
            distances[i] = raw ? dist : max(dist, zero(T))
            labels[i] = label
        else
            distances[i] = T(Inf)
            labels[i] = 0             # reported by the caller
        end
        if second
            second_distances[i] = raw ? score2 : max(score2 + xnorm, zero(T))
            second_labels[i] = label2
        end
    end
end

# The objective of a block rides along with its labels: the sum of the
# distances, as the bits of a float in the slot after the last label, so that
# one readback brings both.
float_bits(x::Float32) = Int(reinterpret(Int32, x))
float_bits(x::Float64) = reinterpret(Int, x)
bits_float(::Type{Float32}, b::Int) = reinterpret(Float32, Int32(b))
bits_float(::Type{Float64}, b::Int) = reinterpret(Float64, b)

@kernel function objective_kernel!(labels, @Const(block_sum), m::Int)
    @inbounds labels[m + 1] = float_bits(block_sum[1])
end

function assign_block!(
    ws::KernelWorkspace{T},
    m::Integer,
    centers::AbstractMatrix{T},
    cnorm::AbstractVector{T};
    second::Bool=false,
    raw::Bool=false,
) where {T}
    # Only the columns in use: a repair round or a last batch can hold far
    # fewer points than the buffer.
    mul!(view(ws.gram, :, 1:m), centers', view(ws.rows, :, 1:m))
    select_kernel!(ws.backend)(
        ws.labels,
        ws.distances,
        ws.second_labels,
        ws.second_distances,
        ws.gram,
        cnorm,
        ws.rows,
        second,
        raw;
        ndrange=m,
    )
    sum!(ws.block_sum, reshape(view(ws.distances, 1:m), 1, m))
    objective_kernel!(ws.backend)(ws.labels, ws.block_sum, Int(m); ndrange=1)
    sync_host(ws)
    # The only readback of the block: it waits for the kernels above.
    copyto!(ws.host_labels, 1, ws.labels, 1, m + 1)
    ws.host_objective[1] = Float64(bits_float(T, ws.host_labels[m + 1]))
    any(iszero, view(ws.host_labels, 1:m)) && throw_no_nearest()
    return nothing
end

block_objective(ws::KernelWorkspace, len::Integer) = ws.host_objective[1]

batch_counts_host(ws::KernelWorkspace, _) = ws.host_batch_counts

"The labels of the block on the host, valid after `assign_block!`."
labels_host(ws::KernelWorkspace) = ws.host_labels

function set_labels!(ws::KernelWorkspace, labels::Vector{Int}, len::Integer)
    return set_labels!(ws, labels, 1, len)
end

function set_labels!(ws::KernelWorkspace, labels::Vector{Int}, first::Integer, len::Integer)
    copyto!(ws.host_labels, 1, labels, first, len)
    copyto!(ws.labels, 1, ws.host_labels, 1, len)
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
    fill!(offsets, 0)
    for i in 1:len             # checked: a label outside 1:k is a bug upstream
        offsets[labels[i] + 1] += 1
    end
    offsets[1] = 1
    @inbounds for j in 1:k
        offsets[j + 1] += offsets[j]
        cursor[j] = offsets[j]
    end
    for i in 1:len
        a = labels[i]
        order[cursor[a]] = i
        cursor[a] += 1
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
        T = eltype(rows)
        first, last = offsets[j], offsets[j + 1] - 1
        total = zero(T)
        axis_total = zero(T)
        margin_sum = zero(T)
        for t in first:last
            i = order[t]
            x = rows[l, i]
            total += x
            if axis_sums !== nothing
                axis_total += projection[i] * (x - centers[l, j])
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
    removal,
)
    group_by_label!(ws, len)       # the labels are on the host already
    copyto!(ws.order, 1, ws.host_order, 1, len)
    copyto!(ws.offsets, ws.host_offsets)
    @inbounds for j in eachindex(ws.host_batch_counts)
        ws.host_batch_counts[j] += ws.host_offsets[j + 1] - ws.host_offsets[j]
    end
    if axis_sums !== nothing
        projection_kernel!(ws.backend)(
            ws.projection, ws.rows, ws.labels, centers, cluster_axes; ndrange=len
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
        ndrange=size(sums),
    )
    sync_host(ws)
    return nothing
end

@kernel function ema_kernel!(
    centers, usage, @Const(sums), @Const(counts), alpha, decay, replace::Bool
)
    j = @index(Global, Linear)
    @inbounds begin
        T = eltype(centers)
        count = counts[j]
        if count > 0
            retained = replace ? zero(T) : usage[j] * decay
            added = alpha * T(count)
            mass = retained + added
            weight = added / mass
            if weight == 1
                for l in axes(centers, 1)
                    centers[l, j] = sums[l, j] / count
                end
            else
                for l in axes(centers, 1)
                    centers[l, j] += weight * (T(sums[l, j] / count) - centers[l, j])
                end
            end
            usage[j] = mass
        elseif !replace
            usage[j] *= decay
        end
    end
end

function ema_update!(
    ws::KernelWorkspace{T}, centers, usage, sums, counts, alpha::Float64
) where {T}
    ema_kernel!(ws.backend)(
        centers,
        usage,
        sums,
        counts,
        T(alpha),
        T(1.0 - alpha),
        alpha == 1;
        ndrange=length(usage),
    )
    sync_host(ws)
    return nothing
end

@kernel function axes_kernel!(stats, batch, cluster_axes, @Const(counts), weight)
    j = @index(Global, Linear)
    @inbounds if counts[j] > 0
        T = eltype(stats)
        norm2 = zero(T)
        for l in axes(stats, 1)
            stats[l, j] += weight * batch[l, j]
            norm2 += abs2(stats[l, j])
            batch[l, j] = 0
        end
        if norm2 > 0
            inverse = 1 / sqrt(norm2)
            for l in axes(stats, 1)
                cluster_axes[l, j] = stats[l, j] * inverse
            end
        end
    end
end

function axes_update!(
    ws::KernelWorkspace{T}, stats, batch, cluster_axes, counts, weight::Float64
) where {T}
    axes_kernel!(ws.backend)(
        stats, batch, cluster_axes, counts, T(weight); ndrange=length(counts)
    )
    sync_host(ws)
    return nothing
end
