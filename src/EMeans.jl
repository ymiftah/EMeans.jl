"""
    EMeans

Julia implementation of e-means (Bessa et al., 2026), a mini-batch replacement
for Lloyd's k-means based on exponential moving averages.

Main entry points: [`emeans`](@ref), [`emeans_balanced`](@ref), and [`assign`](@ref).
"""
module EMeans

using LinearAlgebra: mul!, norm
using KernelAbstractions: KernelAbstractions, @kernel, @index, @Const, @localmem, @synchronize, @groupsize
using Random: Random, AbstractRNG
using Statistics: median
using Clustering:
    Clustering,
    ClusteringResult,
    KmeansResult,
    SeedingAlgorithm,
    assignments,
    counts,
    initseeds,
    nclusters,
    wcounts

export emeans, assign, EmeansResult, EpochStats
export EmeansState, BatchStats, begin!, update!, step!, end_epoch!, finalize!
export Recipe, scheduled_alpha
export emeans_balanced, BalancedEmeansResult, BalancedEmeansState, BalancedRecipe
export BalancedEpochStats, CapStats
# Re-exported from Clustering.jl.
export assignments, counts, nclusters, wcounts, KmeansResult

const KA = KernelAbstractions

include("recipe.jl")
include("assign.jl")
include("accumulate.jl")
include("kernels.jl")
include("handover.jl")
include("state.jl")
include("update.jl")
include("spherical.jl")
include("revival.jl")
include("closing.jl")
include("result.jl")
include("train.jl")
include("balanced/recipe.jl")
include("balanced/cap.jl")
include("balanced/revival.jl")
include("balanced/state.jl")
include("balanced/train.jl")

end # module
