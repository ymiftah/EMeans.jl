# The EMA update of Algorithm 1, line 8 (Equation 2).

"""
    apply_moving_average_update_to_centroids!(st, alpha)

Apply the batch statistics with step `alpha`. With batch count `n_j` and sum
`s_j`, masses `N_j` and positions `c_j` become, with `γ = 1 − alpha`:

    N_j ← γ N_j                                        (every cluster)
    N_new = N_j + alpha n_j;  c_j ← c_j + (alpha n_j / N_new)(s_j / n_j − c_j)
                                                       (clusters with n_j > 0)

This is the sum-and-count EMA written on `c_j = S_j / N_j`. With
`alpha == 1` the previous mass of a touched cluster is ignored, and its
position is exactly the batch mean.
"""
function apply_moving_average_update_to_centroids!(st::EmeansState{T}, alpha::Float64) where {T}
    decay = 1.0 - alpha
    st.progress.objective += st.progress.batch_objective
    st.axis_stats === nothing || update_axes!(st, alpha, decay)
    st.pass_counts .+= batch_counts_host(st.workspace, st.batch_counts)
    ema_update!(
        st.workspace,
        st.centers,
        st.usage,
        st.batch_sums,
        st.batch_counts,
        alpha;
        pass_sums = st.progress.pass_sums,
        removal = st.removal,
        batch_removal = st.batch_removal,
        zero_batch = true,
    )
    return nothing
end

function ema_update!(
        ::AssignWorkspace{T},
        centers::Matrix{T},
        usage::Vector{T},
        sums::Matrix,
        counts::Vector,
        alpha::Float64;
        pass_sums = nothing,
        removal = nothing,
        batch_removal = nothing,
        zero_batch::Bool = false,
    ) where {T}
    decay = T(1.0 - alpha)
    a = T(alpha)
    if removal !== nothing && batch_removal !== nothing
        @inbounds @simd for j in eachindex(removal)
            removal[j] = decay * removal[j] + a * batch_removal[j]
            batch_removal[j] = zero(T)
        end
    end
    replace = alpha == 1
    replace || (usage .*= decay)
    foreach_range(length(usage), length(centers)) do range
        ema_clusters!(range, centers, usage, sums, counts, a, replace, pass_sums, zero_batch)
    end
    return nothing
end

function ema_clusters!(
        range, centers::Matrix{T}, usage, sums, counts, a::T, replace::Bool, pass_sums,
        zero_batch::Bool,
    ) where {T}
    @inbounds for j in range
        count = counts[j]
        count > 0 || continue
        if pass_sums !== nothing
            @simd for l in axes(centers, 1)
                pass_sums[l, j] += T(sums[l, j])
            end
        end
        retained = replace ? zero(T) : usage[j]
        added = a * T(count)
        mass = retained + added
        weight = added / mass
        if weight == 1
            @simd for l in axes(centers, 1)
                centers[l, j] = sums[l, j] / count
            end
        else
            @simd for l in axes(centers, 1)
                centers[l, j] += weight * (T(sums[l, j] / count) - centers[l, j])
            end
        end
        usage[j] = mass
        if zero_batch
            counts[j] = zero(eltype(counts))
            @simd for l in axes(sums, 1)
                sums[l, j] = zero(eltype(sums))
            end
        end
    end
    return nothing
end

"""
    update_axes!(st, alpha, decay)

Oja update of the long axis of each cluster: `U_j ← γ U_j + alpha Σ p y`, then
`u_j = U_j / ‖U_j‖` for the clusters the batch touched. The decay is applied
lazily through `st.progress.axis_scale` (`U = axis_scale * axis_stats`), so untouched
clusters cost nothing.
"""
function update_axes!(st::EmeansState{T}, alpha::Float64, decay::Float64) where {T}
    scale = st.progress.axis_scale * decay
    if !(scale > 2.0^-32)
        st.axis_stats .*= T(scale)
        scale = 1.0
    end
    st.progress.axis_scale = scale
    axes_update!(
        st.workspace,
        st.axis_stats,
        st.batch_axis,
        st.cluster_axes,
        st.batch_counts,
        alpha / scale,
    )
    return nothing
end

function axes_update!(
        ::AssignWorkspace{T},
        stats::Matrix{T},
        batch::Matrix{T},
        cluster_axes::Matrix{T},
        counts::Vector,
        weight::Float64,
    ) where {T}
    foreach_range(length(counts), length(stats)) do range
        axes_clusters!(range, stats, batch, cluster_axes, counts, T(weight))
    end
    return nothing
end

function axes_clusters!(
        range, stats::Matrix{T}, batch::Matrix{T}, cluster_axes::Matrix{T}, counts, w::T
    ) where {T}
    @inbounds for j in range
        counts[j] > 0 || continue
        norm2 = 0.0
        @simd for l in axes(stats, 1)
            v = stats[l, j] + w * batch[l, j]
            stats[l, j] = v
            norm2 += abs2(Float64(v))
            batch[l, j] = 0
        end
        norm2 > 0 || continue
        inverse = 1 / sqrt(norm2)        # kept in Float64: its Float32 could be 0 or Inf
        @simd for l in axes(stats, 1)
            cluster_axes[l, j] = T(stats[l, j] * inverse)
        end
    end
    return nothing
end
