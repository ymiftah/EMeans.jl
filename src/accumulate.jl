# Per-batch statistics: cluster sums and counts, and the axis statistics.

"Below this many scalar operations, accumulate on one task."
const PARALLEL_THRESHOLD = 65536

"""
    accumulate_block!(sums, counts, axis_sums, rows, labels, centers, cluster_axes)

Add the points `rows[:, i]`, labelled `labels[i]`, to the batch statistics:

- `sums[:, a] += x` and `counts[a] += 1`;
- when `axis_sums !== nothing`, `axis_sums[:, a] += p * y` with `y = x − c_a`
  and `p = ⟨y, u_a⟩`, where `u_a = cluster_axes[:, a]`.

Each task owns a range of labels, so no two tasks write the same column and
the result does not depend on the number of threads.
"""
function accumulate_block!(
    sums::Matrix,
    counts::Vector,
    axis_sums::Union{Nothing,Matrix},
    rows::AbstractMatrix,
    labels::AbstractVector{Int},
    centers::Matrix,
    cluster_axes::Union{Nothing,Matrix},
)
    k = length(counts)
    m = length(labels)
    ntasks = m * size(rows, 1) > PARALLEL_THRESHOLD ? min(Threads.nthreads(), k) : 1
    if ntasks == 1
        accumulate_range!(
            sums, counts, axis_sums, rows, labels, centers, cluster_axes, 1, k
        )
    else
        @sync for t in 1:ntasks
            lo = (k * (t - 1)) ÷ ntasks + 1
            hi = (k * t) ÷ ntasks
            Threads.@spawn accumulate_range!(
                sums, counts, axis_sums, rows, labels, centers, cluster_axes, lo, hi
            )
        end
    end
    return nothing
end

function accumulate_range!(
    sums::Matrix{A},
    counts::Vector{A},
    axis_sums,
    rows::AbstractMatrix{T},
    labels,
    centers,
    cluster_axes,
    lo::Int,
    hi::Int,
) where {A,T}
    d = size(rows, 1)
    @inbounds for i in eachindex(labels)
        a = labels[i]
        (lo <= a <= hi) || continue
        @simd for l in 1:d
            sums[l, a] += rows[l, i]
        end
        counts[a] += one(A)
        axis_sums === nothing && continue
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
