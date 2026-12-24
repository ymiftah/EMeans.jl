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
    chosen = partialsortperm(keys, 1:nsplit; rev = true)
    return donors[chosen], unused[1:nsplit]
end

"""
    apply_splits!(st, donors, targets) -> Int

Split each donor `l` into its target `j`. The two copies go to `c_l ∓ s u_l`
with `s = sqrt(2‖U_l‖ / (π N_l))`: the half-means of a Gaussian of second
moment `‖U_l‖ / N_l` along the long axis `u_l`. Each copy takes half of the
donor's mass, axis statistics and removal cost.

The few columns concerned are computed on the host and written back.
"""
function apply_splits!(
        st::EmeansState{T}, donors::Vector{Int}, targets::Vector{Int}
    ) where {T}
    backend = st.backend
    stats, cluster_axes = st.axis_stats, st.cluster_axes
    center = Float64.(host_array(st.centers[:, donors]))
    mass = Float64.(host_array(st.usage[donors]))
    donor_columns = Matrix{T}(undef, size(center))
    child_columns = Matrix{T}(undef, size(center))
    tracked = stats !== nothing && cluster_axes !== nothing
    stat = tracked ? Float64.(host_array(stats[:, donors])) : nothing
    axis = tracked ? Float64.(host_array(cluster_axes[:, donors])) : nothing
    for s in eachindex(donors)
        spread = 0.0
        if stat !== nothing
            axis_norm = st.progress.axis_scale * sqrt(sum(abs2, view(stat, :, s)))
            if axis_norm > 0 && mass[s] > 0 && isfinite(axis_norm) && isfinite(mass[s])
                spread = sqrt(2 * (axis_norm / mass[s]) / π)
            end
        end
        collapsed = true
        for i in axes(center, 1)
            offset = spread == 0 ? 0.0 : spread * axis[i, s]
            donor_columns[i, s] = T(center[i, s] - offset)
            child_columns[i, s] = T(center[i, s] + offset)
            collapsed &= donor_columns[i, s] == child_columns[i, s]
        end
        if collapsed
            # Identical copies would tie forever: separate them by one ulp.
            value = child_columns[1, s]
            next = nextfloat(value)
            child_columns[1, s] = isfinite(next) ? next : prevfloat(value)
        end
    end
    st.centers[:, donors] = to_backend(backend, donor_columns)
    st.centers[:, targets] = to_backend(backend, child_columns)
    half = to_backend(backend, T.(mass ./ 2))
    st.usage[donors] = half
    st.usage[targets] = half
    if stats !== nothing && cluster_axes !== nothing
        halved = stats[:, donors] ./ T(2)
        stats[:, donors] = halved
        stats[:, targets] = halved
        cluster_axes[:, targets] = cluster_axes[:, donors]
    end
    removal, pass_sums = st.removal, st.progress.pass_sums
    if removal !== nothing
        halved = removal[donors] ./ T(2)
        removal[donors] = halved
        removal[targets] = halved
        handover = st.progress.handover
        if handover !== nothing
            # Last pass of `emeans`: the labels are repaired at its end.
            for (l, j) in zip(donors, targets)
                handover.moved_at[j] = handover.done
                push!(handover.events, (l, handover.done, j))
            end
        elseif pass_sums !== nothing
            # Last pass: the points both ends received before the split no
            # longer describe them, so their closing means restart here.
            both = vcat(donors, targets)
            pass_sums[:, both] = KA.zeros(backend, T, size(center, 1), length(both))
            st.pass_counts[both] .= 0
        end
    end
    st.progress.nsplits += length(donors)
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
    sort!(candidates; by = j -> removal[j], alg = MergeSort)
    donors = findall(j -> usage[j] > 0 && !is_candidate[j], eachindex(usage))
    # The ranking and the gain use the norm rounded to Float32, as the reference.
    sort!(donors; by = j -> -Float32(axis_norm[j]), alg = MergeSort)
    npairs = 0
    for (l, j) in zip(donors, candidates)
        gain = SPLIT_GAIN * Float64(Float32(axis_norm[l]))
        (removal[j] <= 0 || gain > removal[j]) || break
        npairs += 1
    end
    return donors[1:npairs], candidates[1:npairs]
end

"""
Norm of each column of `A`, on the host. The squares can leave the range of
Float32 where the norms do not (see `axes_kernel!`): a host matrix sums them in
Float64, a device one scales each column by its largest absolute value first.
"""
function axis_norms(A::Matrix)
    norms = Vector{Float64}(undef, size(A, 2))
    foreach_range(size(A, 2), length(A) ÷ 8) do range
        @inbounds for j in range
            s = 0.0
            @simd for l in axes(A, 1)
                s += abs2(Float64(A[l, j]))
            end
            norms[j] = sqrt(s)
        end
        return nothing
    end
    return norms
end
function axis_norms(A::AbstractMatrix)
    largest = maximum(abs, A; dims = 1)
    divisor = ifelse.(largest .> 0, largest, one(eltype(A)))
    norms = largest .* sqrt.(sum(abs2, A ./ divisor; dims = 1))
    return Float64.(host_array(vec(norms)))
end

"Revive the unused clusters of `st`; returns the number of splits."
function revive_underused_clusters_by_splitting!(st::EmeansState)
    usage = host_array(st.usage)
    removal, stats = st.removal, st.axis_stats
    donors, targets = if removal !== nothing && stats !== nothing
        norms = st.progress.axis_scale .* axis_norms(stats)
        choose_cost_splits(Float64.(host_array(removal)), usage, norms)
    else
        choose_mass_splits(usage, st.unused_threshold, st.rng)
    end
    isempty(donors) && return 0
    return apply_splits!(st, donors, targets)
end
