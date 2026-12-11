# The capacity cap: no cluster keeps more than `cap` points of a batch.
#
# These functions work on the labels and scores of one batch, on the host.

"Number of labels equal to each of `1:k`."
function label_counts(codes::AbstractVector{Int}, k::Integer)
    counts = zeros(Int, k)
    @inbounds for c in codes
        counts[c] += 1
    end
    return counts
end

"""
Positions of `codes` grouped by label, in increasing position inside a group.
Returns `(order, starts)`: the group of label `j` is
`order[starts[j]:starts[j + 1] - 1]`.
"""
function group_positions(codes::AbstractVector{Int}, counts::Vector{Int})
    k = length(counts)
    starts = Vector{Int}(undef, k + 1)
    starts[1] = 1
    @inbounds for j in 1:k
        starts[j + 1] = starts[j] + counts[j]
    end
    next = starts[1:k]
    order = Vector{Int}(undef, length(codes))
    @inbounds for i in eachindex(codes)
        c = codes[i]
        order[next[c]] = i
        next[c] += 1
    end
    return order, starts
end

"""
    cap_first_pass!(codes, moved, margin, second, cap, k) -> Int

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
)
    fill!(moved, false)
    counts = label_counts(codes, k)
    maximum(counts) > cap || return 0
    order, starts = group_positions(codes, counts)
    nmoved = 0
    for j in 1:k
        counts[j] > cap || continue
        group = view(order, starts[j]:(starts[j + 1] - 1))
        sort!(group; by=i -> -margin[i], alg=MergeSort)
        for i in view(group, (cap + 1):length(group))
            moved[i] = true
            codes[i] = second[i]
            nmoved += 1
        end
    end
    return nmoved
end

"""
    cap_round_evict!(full, codes, arrived, score, cap, k) -> Vector{Int}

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
) where {T}
    counts = label_counts(codes, k)
    full .= counts .>= cap
    evicted = Int[]
    maximum(counts) > cap || return evicted
    order, starts = group_positions(codes, counts)
    for j in 1:k
        counts[j] > cap || continue
        group = view(order, starts[j]:(starts[j + 1] - 1))
        sort!(group; by=i -> (arrived[i], arrived[i] ? score[i] : zero(T)), alg=MergeSort)
        append!(evicted, view(group, (cap + 1):length(group)))
    end
    return sort!(evicted)
end
