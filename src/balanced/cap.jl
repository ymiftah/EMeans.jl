# The capacity cap: no cluster keeps more than `cap` points of a batch.
#
# These functions work on the labels and scores of one batch, on the host.

"Scratch buffers for the capacity cap on the host."
struct CapWorkspace{T <: AbstractFloat}
    counts::Vector{Int}
    starts::Vector{Int}
    next::Vector{Int}
    order::Vector{Int}
    evicted::Vector{Int}
    margin::Vector{T}
    masked_norms::Vector{T}
    tmp_labels::Vector{Int}
    tmp_scores::Vector{T}
end

function CapWorkspace{T}(k::Integer, batch::Integer, chunk::Integer) where {T}
    return CapWorkspace{T}(
        zeros(Int, k),
        Vector{Int}(undef, k + 1),
        Vector{Int}(undef, k),
        Vector{Int}(undef, batch),
        Int[],
        Vector{T}(undef, batch),
        Vector{T}(undef, k),
        Vector{Int}(undef, chunk),
        Vector{T}(undef, chunk),
    )
end

"Count labels in `1:k` into `counts`, returning `counts`."
function label_counts!(counts::Vector{Int}, codes::AbstractVector{Int})
    fill!(counts, 0)
    @inbounds for c in codes
        counts[c] += 1
    end
    return counts
end

"Number of labels equal to each of `1:k`."
label_counts(codes::AbstractVector{Int}, k::Integer) = label_counts!(zeros(Int, k), codes)

"In-place grouping of `codes` by label into `order` and `starts` using `next`."
function group_positions!(
        order::Vector{Int},
        starts::Vector{Int},
        next::Vector{Int},
        codes::AbstractVector{Int},
        counts::Vector{Int},
    )
    k = length(counts)
    starts[1] = 1
    @inbounds for j in 1:k
        s = starts[j]
        next[j] = s
        starts[j + 1] = s + counts[j]
    end
    @inbounds for i in eachindex(codes)
        c = codes[i]
        pos = next[c]
        order[pos] = i
        next[c] = pos + 1
    end
    return order, starts
end

"""
Positions of `codes` grouped by label, in increasing position inside a group.
Returns `(order, starts)`: the group of label `j` is
`order[starts[j]:starts[j + 1] - 1]`.
"""
function group_positions(codes::AbstractVector{Int}, counts::Vector{Int})
    k = length(counts)
    return group_positions!(
        Vector{Int}(undef, length(codes)),
        Vector{Int}(undef, k + 1),
        Vector{Int}(undef, k),
        codes,
        counts,
    )
end

"""
    cap_first_pass!(codes, moved, margin, second, cap, k[, ws]) -> Int

First pass of the cap. `codes` are the first choices, `second` the runner-up
labels and `margin` the runner-up score minus the best score. A cluster with
more than `cap` points keeps its `cap` points of largest margin (ties to the
earlier position); the others take their runner-up: `codes` is updated and
`moved` marks them. Returns the number of points moved. A runner-up may end
above the cap; the repair rounds handle that.
"""
function cap_first_pass!(
        codes::AbstractVector{Int},
        moved::AbstractVector{Bool},
        margin::AbstractVector,
        second::AbstractVector{Int},
        cap::Integer,
        k::Integer,
        ws::Union{Nothing, CapWorkspace} = nothing,
    )
    fill!(moved, false)
    counts = ws === nothing ? label_counts(codes, k) : label_counts!(ws.counts, codes)
    maximum(counts) > cap || return 0
    order, starts = if ws === nothing
        group_positions(codes, counts)
    else
        group_positions!(ws.order, ws.starts, ws.next, codes, counts)
    end
    nmoved = 0
    for j in 1:k
        counts[j] > cap || continue
        group = view(order, starts[j]:(starts[j + 1] - 1))
        sort!(group; by = i -> -margin[i], alg = MergeSort)
        for i in view(group, (cap + 1):length(group))
            moved[i] = true
            codes[i] = second[i]
            nmoved += 1
        end
    end
    return nmoved
end

"""
    cap_round_evict!(full, codes, arrived, score, cap, k[, ws]) -> Vector{Int}

One repair round: the positions of the points that leave clusters above the
cap, in increasing order. `arrived` marks the points that reached their
cluster by a move. A cluster's first-choice points keep priority, then the
arrivals of lowest `score` (ties to the earlier position). `full` is set for
the clusters holding at least `cap` points, which the evicted points must
avoid.
"""
function cap_round_evict!(
        full::AbstractVector{Bool},
        codes::AbstractVector{Int},
        arrived::AbstractVector{Bool},
        score::AbstractVector{T},
        cap::Integer,
        k::Integer,
        ws::Union{Nothing, CapWorkspace} = nothing,
    ) where {T}
    counts = ws === nothing ? label_counts(codes, k) : label_counts!(ws.counts, codes)
    full .= counts .>= cap
    evicted = ws === nothing ? Int[] : empty!(ws.evicted)
    maximum(counts) > cap || return evicted
    order, starts = if ws === nothing
        group_positions(codes, counts)
    else
        group_positions!(ws.order, ws.starts, ws.next, codes, counts)
    end
    for j in 1:k
        counts[j] > cap || continue
        group = view(order, starts[j]:(starts[j + 1] - 1))
        sort!(group; by = i -> (arrived[i], arrived[i] ? score[i] : zero(T)), alg = MergeSort)
        append!(evicted, view(group, (cap + 1):length(group)))
    end
    return sort!(evicted)
end
