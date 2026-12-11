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
    labels = KA.zeros(backend, Int, chunk)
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

function load_points!(
    ws::KernelWorkspace, X::AbstractMatrix, index, first::Integer, len::Integer
)
    host = ws.host_index
    @inbounds for i in 1:len
        host[i] = index[first + i - 1]
    end
    copyto!(ws.index, 1, host, 1, len)
    gather_kernel!(ws.backend)(ws.rows, X, ws.index; ndrange=(size(ws.rows, 1), len))
    KA.synchronize(ws.backend)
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
    KA.synchronize(ws.backend)
    any(iszero, view(ws.labels, 1:m)) && throw_no_nearest()
    return nothing
end

block_objective(ws::KernelWorkspace, len::Integer) = Float64(sum(view(ws.distances, 1:len)))

function set_labels!(ws::KernelWorkspace, labels::Vector{Int}, len::Integer)
    copyto!(ws.labels, 1, labels, 1, len)
    return nothing
end

# One work item per cluster: it scans the labels of the block and adds the
# points that are its own, in order.
@kernel function accumulate_kernel!(
    sums,
    counts,
    axis_sums,
    removal,
    @Const(rows),
    @Const(labels),
    @Const(centers),
    cluster_axes,
    @Const(distances),
    @Const(second_distances),
    m::Int,
)
    j = @index(Global, Linear)
    @inbounds begin
        T = eltype(rows)
        count = zero(eltype(counts))
        margin_sum = zero(T)
        for i in 1:m
            labels[i] == j || continue
            for l in axes(rows, 1)
                sums[l, j] += rows[l, i]
            end
            count += one(count)
            if removal !== nothing
                margin = second_distances[i] - distances[i]
                margin_sum += ifelse(isfinite(margin), margin, zero(T))
            end
            if axis_sums !== nothing
                p = zero(T)
                for l in axes(rows, 1)
                    p += (rows[l, i] - centers[l, j]) * cluster_axes[l, j]
                end
                for l in axes(rows, 1)
                    axis_sums[l, j] += p * (rows[l, i] - centers[l, j])
                end
            end
        end
        counts[j] += count
        if removal !== nothing
            removal[j] += margin_sum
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
    accumulate_kernel!(ws.backend)(
        sums,
        counts,
        axis_sums,
        removal,
        ws.rows,
        ws.labels,
        centers,
        cluster_axes,
        ws.distances,
        ws.second_distances,
        Int(len);
        ndrange=length(counts),
    )
    KA.synchronize(ws.backend)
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
    KA.synchronize(ws.backend)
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
    KA.synchronize(ws.backend)
    return nothing
end
