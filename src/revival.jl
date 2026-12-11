# Cluster revival (Algorithm 1, line 9): a cluster that receives too few points
# is moved next to a busy one, which is split in two.

"""
    choose_mass_splits(usage, threshold, rng) -> (donors, targets)

Mass-based rule. A cluster is unused when its mass is below `threshold` times
the mean mass. Each unused cluster, lowest index first, is paired with a donor
drawn without replacement in proportion to its mass.
"""
function choose_mass_splits(usage::Vector{T}, threshold::Real, rng::AbstractRNG) where {T}
    k = length(usage)
    limit = sum(usage) * T(threshold) / T(k)
    unused = findall(<(limit), usage)
    isempty(unused) && return Int[], Int[]
    donors = findall(u -> u >= limit && u > 0, usage)
    nsplit = min(length(unused), length(donors))
    nsplit == 0 && return Int[], Int[]
    # Gumbel top-k: the largest keys are a sample without replacement
    # proportional to the masses.
    keys = map(donors) do j
        uniform = max(rand(rng), floatmin(Float64))
        return log(Float64(usage[j])) - log(-log(uniform))
    end
    chosen = partialsortperm(keys, 1:nsplit; rev=true)
    return donors[chosen], unused[1:nsplit]
end

"""
    apply_splits!(st, donors, targets) -> Int

Split each donor `l` into its target `j`. The two copies go to `c_l ∓ s u_l`
with `s = sqrt(2‖U_l‖ / (π N_l))`: the half-means of a Gaussian of second
moment `‖U_l‖ / N_l` along the long axis `u_l`. Each copy takes half of the
donor's mass and axis statistics.
"""
function apply_splits!(st::EmeansState{T}, donors, targets) where {T}
    centers, usage = st.centers, st.usage
    stats, cluster_axes = st.axis_stats, st.cluster_axes
    @inbounds for (l, j) in zip(donors, targets)
        spread = 0.0
        if stats !== nothing
            axis_norm = st.axis_scale * sqrt(sum(x -> abs2(Float64(x)), view(stats, :, l)))
            mass = Float64(usage[l])
            if axis_norm > 0 && mass > 0 && isfinite(axis_norm) && isfinite(mass)
                spread = sqrt(2 * (axis_norm / mass) / π)
            end
        end
        collapsed = true
        for i in axes(centers, 1)
            center = Float64(centers[i, l])
            offset = spread == 0 ? 0.0 : spread * Float64(cluster_axes[i, l])
            centers[i, l] = T(center - offset)
            centers[i, j] = T(center + offset)
            collapsed &= centers[i, l] == centers[i, j]
        end
        if collapsed
            # Identical copies would tie forever: separate them by one ulp.
            value = centers[1, j]
            next = nextfloat(value)
            centers[1, j] = isfinite(next) ? next : prevfloat(value)
        end
        half = usage[l] / 2
        usage[l] = half
        usage[j] = half
        if stats !== nothing
            for i in axes(stats, 1)
                stats[i, l] /= 2
                stats[i, j] = stats[i, l]
                cluster_axes[i, j] = cluster_axes[i, l]
            end
        end
        if st.removal !== nothing
            st.removal[l] /= 2
            st.removal[j] = st.removal[l]
            handover = st.handover
            if handover !== nothing
                # Last pass of `emeans`: the labels are repaired at its end.
                handover.moved_at[j] = handover.done
                push!(handover.events, (l, handover.done, j))
            elseif st.pass_sums !== nothing
                # Last pass: the points both ends received before the split no
                # longer describe them, so their closing means restart here.
                st.pass_sums[:, l] .= 0
                st.pass_sums[:, j] .= 0
                st.pass_counts[l] = 0
                st.pass_counts[j] = 0
            end
        end
    end
    st.nsplits += length(donors)
    return length(donors)
end

"""
    choose_cost_splits(removal, usage, axis_norm) -> (donors, targets)

Cost-based rule. `removal[j]` is the running cost `R_j` of removing cluster
`j`: the sum over its points of `d2 − d1`. `axis_norm[j]` is `‖U_j‖`, the
spread of cluster `j` along its long axis.

- Candidates to move have `R_j ≤ 0` or `R_j < $REMOVAL_THRESHOLD · median(R)`,
  cheapest first.
- Donors are the other clusters with positive mass, longest axis first.
- Candidate and donor are paired in order. A pair moves when the split gains
  more than the removal costs, `(2/π)‖U_l‖ > R_j`, or when `R_j ≤ 0`. Pairing
  stops at the first pair that does not move.

Without the gain test, two centroids sharing one cluster would each look free
to remove, both would leave, and the cluster would be orphaned.
"""
function choose_cost_splits(
    removal::AbstractVector, usage::AbstractVector, axis_norm::AbstractVector
)
    limit = REMOVAL_THRESHOLD * median(removal)
    is_candidate = map(r -> r <= 0 || r < limit, removal)
    candidates = findall(is_candidate)
    isempty(candidates) && return Int[], Int[]
    sort!(candidates; by=j -> removal[j], alg=MergeSort)
    donors = findall(j -> usage[j] > 0 && !is_candidate[j], eachindex(usage))
    # The ranking and the gain use the norm rounded to Float32, as the reference.
    sort!(donors; by=j -> -Float32(axis_norm[j]), alg=MergeSort)
    npairs = 0
    for (l, j) in zip(donors, candidates)
        gain = SPLIT_GAIN * Float64(Float32(axis_norm[l]))
        (removal[j] <= 0 || gain > removal[j]) || break
        npairs += 1
    end
    return donors[1:npairs], candidates[1:npairs]
end

"`‖U_j‖` of every cluster, in Float64."
function axis_norms(st::EmeansState)
    stats = st.axis_stats
    return map(axes(stats, 2)) do j
        return st.axis_scale * sqrt(sum(x -> abs2(Float64(x)), view(stats, :, j)))
    end
end

"Revive the unused clusters of `st`; returns the number of splits."
function revive_unused!(st::EmeansState)
    donors, targets = if st.revival === :cost
        choose_cost_splits(Float64.(st.removal), st.usage, axis_norms(st))
    else
        choose_mass_splits(st.usage, st.unused_threshold, st.rng)
    end
    isempty(donors) && return 0
    return apply_splits!(st, donors, targets)
end
