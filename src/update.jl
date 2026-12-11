# The EMA update of Algorithm 1, line 8 (Equation 2).

"""
    apply_statistics!(st, alpha)

Apply the batch statistics with step `alpha`. With batch count `n_j` and sum
`s_j`, masses `N_j` and positions `c_j` become, with `γ = 1 − alpha`:

    N_j ← γ N_j                                        (every cluster)
    N_new = N_j + alpha n_j;  c_j ← c_j + (alpha n_j / N_new)(s_j / n_j − c_j)
                                                       (clusters with n_j > 0)

This is the sum-and-count EMA written on `c_j = S_j / N_j`. With
`alpha == 1` the previous mass of a touched cluster is ignored, and its
position is exactly the batch mean.
"""
function apply_statistics!(st::EmeansState{T}, alpha::Float64) where {T}
    decay = 1.0 - alpha
    st.objective += st.batch_objective
    st.axis_stats === nothing || update_axes!(st, alpha, decay)
    removal, batch_removal = st.removal, st.batch_removal
    if removal !== nothing && batch_removal !== nothing
        # R_j ← γ R_j + alpha Σ (d2 − d1), for every cluster.
        removal .= T(decay) .* removal .+ T(alpha) .* batch_removal
        fill!(batch_removal, 0)
    end
    st.pass_counts .+= batch_counts_host(st.workspace, st.batch_counts)
    pass_sums = st.pass_sums
    pass_sums === nothing || (pass_sums .+= st.batch_sums)
    ema_update!(st.workspace, st.centers, st.usage, st.batch_sums, st.batch_counts, alpha)
    return nothing
end

function ema_update!(
    ::AssignWorkspace{T},
    centers::Matrix{T},
    usage::Vector{T},
    sums::Matrix,
    counts::Vector,
    alpha::Float64,
) where {T}
    replace = alpha == 1
    replace || (usage .*= T(1.0 - alpha))
    @inbounds for j in eachindex(usage)
        count = counts[j]
        count > 0 || continue
        retained = replace ? zero(T) : usage[j]
        added = T(alpha) * T(count)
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
    end
    return nothing
end

"""
    update_axes!(st, alpha, decay)

Oja update of the long axis of each cluster: `U_j ← γ U_j + alpha Σ p y`, then
`u_j = U_j / ‖U_j‖` for the clusters the batch touched. The decay is applied
lazily through `st.axis_scale` (`U = axis_scale * axis_stats`), so untouched
clusters cost nothing.
"""
function update_axes!(st::EmeansState{T}, alpha::Float64, decay::Float64) where {T}
    scale = st.axis_scale * decay
    if !(scale > 2.0^-32)
        st.axis_stats .*= T(scale)
        scale = 1.0
    end
    st.axis_scale = scale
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
    w = T(weight)
    @inbounds for j in eachindex(counts)
        counts[j] > 0 || continue
        norm2 = 0.0
        @simd for l in axes(stats, 1)
            v = stats[l, j] + w * batch[l, j]
            stats[l, j] = v
            norm2 += abs2(Float64(v))
            batch[l, j] = 0
        end
        norm2 > 0 || continue
        inverse = T(1 / sqrt(norm2))
        @simd for l in axes(stats, 1)
            cluster_axes[l, j] = stats[l, j] * inverse
        end
    end
    return nothing
end
