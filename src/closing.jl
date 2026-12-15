# Closing handover: repair of the last-pass labels around cost-based revivals.
#
# The closing mean of a centroid is taken over the points the last pass
# labelled with it. A revival during that pass moves a centroid away from the
# points it had received, and gives it part of the donor's cluster. The
# handover relabels the points concerned, so that every centroid ends as the
# mean of points that belong to it.

"""
    repair_labels_of_clusters_revived_in_last_pass!(st, X, order, rows, labels, second) -> NamedTuple

Repair the labels of the last pass and rebuild the closing sums. The pass
visited the points `X[:, order[1:rows]]` in that order; `labels[i]` and
`second[i]` are the nearest and second-nearest centroids recorded for point
`i` when it was assigned (0 when unknown).

1. A point assigned to a centroid before that centroid was revived takes its
   second-nearest centroid, unless that one was itself revived after the
   point was assigned; such points are assigned afresh against the current
   centroids.
2. A donor's other points from before its first later split go to the nearer
   of the two centroids of that split (the lower label on a tie), provided
   the new centroid has not moved again.
3. The closing sums and counts of every centroid concerned are rebuilt from
   the final labels.

Returns the number of points handled by each rule: `second`, `searched`,
`twins`.
"""
function repair_labels_of_clusters_revived_in_last_pass!(
        st::EmeansState{T},
        X::AbstractMatrix,
        order::AbstractVector{<:Integer},
        rows::Integer,
        labels::AbstractVector{Int},
        second::AbstractVector{<:Integer},
    ) where {T}
    h = st.progress.handover
    st.progress.handover = nothing
    (h === nothing || isempty(h.events)) && return (second = 0, searched = 0, twins = 0)
    moved_at = h.moved_at
    ws = st.workspace
    chunk = chunk_length(ws)

    # 1. Points whose centroid moved away after they were assigned.
    stale = falses(length(labels))
    search = Int[]
    handed = 0
    @inbounds for p in 1:rows
        i = order[p]
        p <= moved_at[labels[i]] || continue
        stale[i] = true
        runner_up = second[i]
        if runner_up > 0 && moved_at[runner_up] < p
            labels[i] = runner_up
            handed += 1
        else
            push!(search, i)
        end
    end
    if !isempty(search)
        st.spherical || column_norms!(st.center_norms, st.centers)
        current = readout(st)
        found = Vector{Int}(undef, chunk)
        for first in 1:chunk:length(search)
            len = min(chunk, length(search) - first + 1)
            load_points!(ws, X, search, first, len)
            assign_block!(ws, len, current, st.center_norms; raw = st.spherical)
            copyto!(found, 1, labels_host(ws), 1, len)
            for i in 1:len
                labels[search[first + i - 1]] = found[i]
            end
        end
    end

    # 2. Points a donor held before a split: the nearer of the two centroids.
    events = sort(h.events)                 # by donor, then by time of birth
    candidates = Int[]                      # points with a twin to consider
    children = Int[]
    @inbounds for p in 1:rows
        i = order[p]
        stale[i] && continue
        own = labels[i]
        e = searchsortedfirst(events, (own, p, 0))
        e <= length(events) || continue
        donor, born, child = events[e]
        (donor == own && moved_at[child] == born) || continue
        push!(candidates, i)
        push!(children, child)
    end
    twins = 0
    if !isempty(candidates)
        centers = host_array(readout(st))
        for first in 1:chunk:length(candidates)
            len = min(chunk, length(candidates) - first + 1)
            load_points!(ws, X, candidates, first, len)
            points = host_array(ws.rows)
            @inbounds for c in 1:len
                i = candidates[first + c - 1]
                own, child = labels[i], children[first + c - 1]
                near_own = near_child = 0.0
                for l in axes(centers, 1)
                    near_own += abs2(Float64(points[l, c] - centers[l, own]))
                    near_child += abs2(Float64(points[l, c] - centers[l, child]))
                end
                if near_child < near_own || (near_child == near_own && child < own)
                    labels[i] = child
                    twins += 1
                end
            end
        end
    end

    # 3. Closing sums of every centroid that gave or received points.
    rebuild = falses(length(moved_at))
    for (donor, _, child) in events
        rebuild[donor] = true
        rebuild[child] = true
    end
    @inbounds for p in 1:rows
        i = order[p]
        stale[i] && (rebuild[labels[i]] = true)
    end
    rebuild_closing_sums!(st, X, order, rows, labels, rebuild)
    return (second = handed, searched = length(search), twins = twins)
end

"Recompute the closing sums and counts of the centroids flagged in `rebuild`."
function rebuild_closing_sums!(
        st::EmeansState{T}, X, order, rows, labels, rebuild
    ) where {T}
    counts = st.pass_counts
    ws = st.workspace
    flagged = findall(rebuild)
    pass_sums = something(st.progress.pass_sums)
    pass_sums[:, flagged] = KA.zeros(st.backend, T, size(pass_sums, 1), length(flagged))
    counts[flagged] .= 0
    members = [order[p] for p in 1:rows if rebuild[labels[order[p]]]]
    ignored = KA.zeros(st.backend, T, length(counts))
    chunk = chunk_length(ws)
    part_labels = Vector{Int}(undef, chunk)
    for first in 1:chunk:length(members)
        len = min(chunk, length(members) - first + 1)
        load_points!(ws, X, members, first, len)
        for i in 1:len
            part_labels[i] = labels[members[first + i - 1]]
            counts[part_labels[i]] += 1
        end
        set_labels!(ws, part_labels, len)
        accumulate_loaded!(
            ws, len, pass_sums, ignored, nothing, st.centers, nothing, nothing; tally = false
        )
    end
    return nothing
end
