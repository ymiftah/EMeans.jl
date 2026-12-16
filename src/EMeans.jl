"""
    EMeans

Julia implementation of e-means (Bessa et al., 2026), a mini-batch replacement
for Lloyd's k-means based on exponential moving averages.

Main entry points: [`emeans`](@ref), [`emeans_balanced`](@ref), and [`assign`](@ref).
"""
module EMeans

using LinearAlgebra: mul!, norm
using PrecompileTools: @setup_workload, @compile_workload
using KernelAbstractions: KernelAbstractions, @kernel, @index, @Const, @groupsize, @uniform, @groupreduce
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

export emeans, assign, EmeansResult, EpochStats, IndexIVFFlat
export EmeansState, BatchStats
export scheduled_alpha
export emeans_balanced, BalancedEmeansResult, BalancedEmeansState, BalancedRecipe
export BalancedEpochStats, CapStats
# Re-exported from Clustering.jl.
export assignments, counts, nclusters, wcounts, KmeansResult

# The caller-driven training loop, in the order the functions are called.
export start_training!, train_on_batch!, finish_pass!, finish_training!
# The steps inside `train_on_batch!`, for batches supplied in several parts.
export assign_batch_and_accumulate_statistics!, move_centroids_toward_batch_means!
export revive_underused_clusters_when_due!

# Public without being exported: generic names that would clash in the
# caller's namespace.
@static if VERSION >= v"1.11.0-DEV"
    eval(Expr(:public, :Recipe, :add!, :search_2nn))
end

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
include("ivf.jl")

@setup_workload begin
    X = Float32[
        0.1 0.2 0.3 0.4 5.1 5.2 5.3 5.4 0.1 0.2 0.3 0.4 5.1 5.2 5.3 5.4
        0.2 0.1 0.4 0.3 5.2 5.1 5.4 5.3 0.2 0.1 0.4 0.3 5.2 5.1 5.4 5.3
        0.3 0.4 0.1 0.2 5.3 5.4 5.1 5.2 0.3 0.4 0.1 0.2 5.3 5.4 5.1 5.2
        0.4 0.3 0.2 0.1 5.4 5.3 5.2 5.1 0.4 0.3 0.2 0.1 5.4 5.3 5.2 5.1
    ]
    @compile_workload begin
        r = emeans(X, 2; nepochs = 1, rng = Random.Xoshiro(1))
        assign(r, X)
        rb = emeans_balanced(X, 2; nepochs = 2, polish_epochs = 1, rng = Random.Xoshiro(1))
        assign(rb, X)
    end
end

end # module
