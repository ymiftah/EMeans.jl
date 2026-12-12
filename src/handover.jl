# Record kept during the last pass for the closing handover (see closing.jl).

"""
Record of the revivals of the last pass. Positions count the points of the
pass in visiting order, from 1.

- `done`: points assigned so far.
- `moved_at[j]`: value of `done` when centroid `j` was last revived, 0 if never.
- `events`: one `(donor, born, target)` per split, `born` being `done` then.
"""
mutable struct Handover
    done::Int
    const moved_at::Vector{Int}
    const events::Vector{NTuple{3, Int}}
end

Handover(k::Integer) = Handover(0, zeros(Int, k), NTuple{3, Int}[])
