# Spherical mode: clustering by direction.
#
# The model keeps the running positions unnormalised. Whenever they are used
# for assignment, they are read rescaled to unit norm.

"""
    normalize_columns!(out, A)

Write the columns of `A`, rescaled to unit norm, to `out` (which may be `A`).
A zero column stays zero. Each column is first divided by its largest
absolute value, so that squaring it can neither overflow nor underflow.
"""
function normalize_columns!(out::AbstractMatrix, A::AbstractMatrix)
    largest = maximum(abs, A; dims = 1)
    scaled = A ./ ifelse.(largest .> 0, largest, one(eltype(largest)))
    norms = sqrt.(sum(abs2, scaled; dims = 1))
    out .= scaled ./ ifelse.(norms .> 0, norms, one(eltype(norms)))
    return out
end

"""
The centroids used for assignment: the positions themselves, or in spherical
mode their unit directions, cached until the model next changes.
"""
function readout(st::EmeansState)
    unit = st.unit_centers
    unit === nothing && return st.centers
    if !st.progress.unit_valid
        normalize_columns!(unit, st.centers)
        st.progress.unit_valid = true
    end
    return unit
end
