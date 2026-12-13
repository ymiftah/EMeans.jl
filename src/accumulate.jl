# Per-batch statistics: cluster sums and counts, the axis statistics and the
# removal costs.

"Below this many scalar operations, accumulate on one task."
const PARALLEL_THRESHOLD = 65536

"""
    accumulate_block!(sums, counts, axis_sums, rows, labels, centers, cluster_axes,
                      removal=nothing, distances=nothing, second_distances=nothing;
                      order=nothing, offsets=nothing)

Add the points `rows[:, i]`, labelled `labels[i]`, to the batch statistics:

- `sums[:, a] += x` and `counts[a] += 1`;
- when `axis_sums !== nothing`, `axis_sums[:, a] += p * y` with `y = x − c_a`
  and `p = ⟨y, u_a⟩`, where `u_a = cluster_axes[:, a]`;
- when `removal !== nothing`, `removal[a] += d2 − d1`, the extra cost of
  sending the point to its second-nearest centroid. A non-finite margin
  counts as zero.

Labels outside `1:k` are skipped. Above `$PARALLEL_THRESHOLD` scalar
operations the points are first grouped by label (a stable counting sort into
`order` and `offsets`, scratch buffers of at least `m` and exactly `k + 1`
elements, allocated when not given), and each task sums a range of clusters,
balanced by their number of points. Every cluster receives its points in
increasing position, by one task, so the result does not depend on the number
of threads.
"""
function accumulate_block!(
        sums::Matrix,
        counts::Vector,
        axis_sums::Union{Nothing, Matrix},
        rows::AbstractMatrix,
        labels::AbstractVector{Int},
        centers::Matrix,
        cluster_axes::Union{Nothing, Matrix},
        removal::Union{Nothing, Vector} = nothing,
        distances::Union{Nothing, AbstractVector} = nothing,
        second_distances::Union{Nothing, AbstractVector} = nothing;
        order::Union{Nothing, Vector{Int}} = nothing,
        offsets::Union{Nothing, Vector{Int}} = nothing,
    )
    d = size(rows, 1)
    k = length(counts)
    m = length(labels)
    size(sums) == (d, k) && size(rows, 2) == m || throw(
        DimensionMismatch("expected sums ($d, $k) and $m point columns, got $(size(sums)) and $(size(rows, 2))")
    )
    if axis_sums !== nothing
        (
            size(axis_sums) == (d, k) &&
                size(centers) == (d, k) &&
                cluster_axes !== nothing &&
                size(cluster_axes) == (d, k)
        ) || throw(
            DimensionMismatch("expected axis_sums, centers, and cluster_axes of size ($d, $k)")
        )
    end
    if removal !== nothing
        (
            length(removal) == k &&
                distances !== nothing &&
                second_distances !== nothing &&
                length(distances) >= m &&
                length(second_distances) >= m
        ) || throw(
            DimensionMismatch("expected removal of length $k and distance vectors of at least $m")
        )
    end
    (k == 0 || m == 0) && return nothing
    args = (
        sums,
        counts,
        axis_sums,
        rows,
        centers,
        cluster_axes,
        removal,
        distances,
        second_distances,
    )
    ntasks = m * size(rows, 1) > PARALLEL_THRESHOLD ? min(Threads.nthreads(), k) : 1
    if ntasks <= 1
        @inbounds for i in eachindex(labels)
            a = labels[i]
            (1 <= a <= k) && add_point!(args..., i, a)
        end
        return nothing
    end
    grouping = order === nothing || length(order) < m ? Vector{Int}(undef, m) : order
    starts = offsets === nothing || length(offsets) != k + 1 ? Vector{Int}(undef, k + 1) : offsets
    group_labels!(grouping, starts, labels, k)
    accumulate_grouped!(args, grouping, starts, ntasks)
    return nothing
end

# Behind a function barrier, so that the spawned tasks capture nothing that
# the caller rebinds.
function accumulate_grouped!(args, order::Vector{Int}, offsets::Vector{Int}, ntasks::Int)
    k = length(offsets) - 1
    grouped = offsets[k + 1] - 1             # points with a label in 1:k
    starts = view(offsets, 1:k)
    @sync for t in 1:ntasks
        # Clusters lo:hi hold the points ranked (t-1)/ntasks to t/ntasks.
        lo = searchsortedfirst(starts, (grouped * (t - 1)) ÷ ntasks + 1)
        hi = t == ntasks ? k : searchsortedfirst(starts, (grouped * t) ÷ ntasks + 1) - 1
        lo <= hi && Threads.@spawn accumulate_clusters!(args..., order, offsets, lo, hi)
    end
    return nothing
end

"""
Stable counting sort of the positions of `labels` in `1:k`: cluster `a` owns
`order[offsets[a]:offsets[a + 1] - 1]`, in increasing position.
"""
function group_labels!(order::Vector{Int}, offsets::Vector{Int}, labels, k::Integer)
    # The loops below index both buffers without bounds checks.
    k >= 0 && length(order) >= length(labels) && length(offsets) == k + 1 || throw(
        ArgumentError("group_labels! needs k ≥ 0, order ≥ $(length(labels)) and offsets = $(k + 1) long")
    )
    fill!(offsets, 0)
    @inbounds for a in labels
        (1 <= a <= k) && (offsets[a + 1] += 1)
    end
    offsets[1] = 1
    @inbounds for a in 1:k
        offsets[a + 1] += offsets[a]
    end
    # The cursors run in `offsets[a + 1]`, which ends one past cluster `a` ...
    @inbounds for a in k:-1:1
        offsets[a + 1] = offsets[a]
    end
    @inbounds for i in eachindex(labels)
        a = labels[i]
        (1 <= a <= k) || continue
        order[offsets[a + 1]] = i
        offsets[a + 1] += 1
    end
    # ... and is the start of cluster `a + 1` once its points are placed.
    return nothing
end

function accumulate_clusters!(
        sums, counts, axis_sums, rows, centers, cluster_axes, removal,
        distances, second_distances, order, offsets, lo::Int, hi::Int,
    )
    args = (
        sums, counts, axis_sums, rows, centers, cluster_axes, removal,
        distances, second_distances,
    )
    @inbounds for a in lo:hi, t in offsets[a]:(offsets[a + 1] - 1)
        add_point!(args..., order[t], a)
    end
    return nothing
end

"Add the point `rows[:, i]` to the statistics of cluster `a`."
@inline function add_point!(
        sums::Matrix{A},
        counts::Vector{A},
        axis_sums,
        rows::AbstractMatrix{T},
        centers,
        cluster_axes,
        removal,
        distances,
        second_distances,
        i::Int,
        a::Int,
    ) where {A, T}
    d = size(rows, 1)
    @inbounds begin
        @simd for l in 1:d
            sums[l, a] += rows[l, i]
        end
        counts[a] += one(A)
        if removal !== nothing
            margin = second_distances[i] - distances[i]
            isfinite(margin) && (removal[a] += margin)
        end
        axis_sums === nothing && return nothing
        p = zero(T)
        @simd for l in 1:d
            p += (rows[l, i] - centers[l, a]) * cluster_axes[l, a]
        end
        @simd for l in 1:d
            axis_sums[l, a] += p * (rows[l, i] - centers[l, a])
        end
    end
    return nothing
end

"""
Add the first `len` points of the workspace, with its labels and distances,
to the batch statistics. `axis_sums` and `removal` may be `nothing`.
"""
function accumulate_loaded!(
        ws::AssignWorkspace,
        len::Integer,
        sums,
        counts,
        axis_sums,
        centers,
        cluster_axes,
        removal;
        tally::Bool = true,
    )
    return accumulate_block!(
        sums,
        counts,
        axis_sums,
        view(ws.rows, :, 1:len),
        view(ws.labels, 1:len),
        centers,
        cluster_axes,
        removal,
        removal === nothing ? nothing : ws.distances,
        removal === nothing ? nothing : ws.second_distances;
        order = ws.order,
        offsets = ws.offsets,
    )
end
