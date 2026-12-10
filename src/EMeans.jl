"""
    EMeans

Julia port of e-means (Bessa et al., 2026), a mini-batch replacement for
Lloyd's k-means based on exponential moving averages.

The implementation plan lives in `docs/PLAN.md`.
"""
module EMeans

export Recipe, scheduled_alpha

include("recipe.jl")

end # module
