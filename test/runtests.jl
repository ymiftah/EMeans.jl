using EMeans
using LinearAlgebra: norm
using Random
using Statistics: mean, std
using Test

# The test cases follow those of the Python reference this package was ported
# from, faiss `tests/test_e_means.py`, `tests/e_means_test_utils.py` and
# `tests/test_e_means_balanced.py` at commit 0fd8cc80; a testset named after a
# Python test covers the same scenario. Here the data is d×n, labels start at
# 1, label 0 marks a point that was not trained on, and a generator is passed
# as `rng`: results are not bit-for-bit those of Python's random streams.

"Squared distances of every column of `X` to every column of `C`, in Float64."
function all_distances(C, X)
    C, X = Float64.(Array(C)), Float64.(Array(X))
    return [sum(abs2, X[:, i] .- C[:, j]) for j in axes(C, 2), i in axes(X, 2)]
end

"""
Whether each centroid with points is the mean of the points labelled with it,
or with `direction` the unit vector along that mean.
"""
function is_mean_of_members(centers, X, labels; rtol=1e-3, direction=false)
    centers, X = Array(centers), Array(X)
    return all(axes(centers, 2)) do j
        members = findall(==(j), labels)
        isempty(members) && return true
        target = vec(mean(Float64.(X[:, members]); dims=2))
        direction && (target ./= norm(target))
        return isapprox(centers[:, j], target; rtol)
    end
end

"Well-separated Gaussian blobs: `per` points around each of `c` centres."
function blobs(rng, d, c, per; spread=8)
    centres = spread .* randn(rng, Float32, d, c)
    return repeat(centres; inner=(1, per)) .+ randn(rng, Float32, d, c * per)
end

"Standard deviation of cluster sizes over their mean."
size_spread(sizes) = std(sizes) / mean(sizes)

# EMEANS_TEST_GROUP selects what runs: "all" (the default), "core" (the test
# cases alone), "aqua" or "jet" (one of the static checks alone).
const GROUP = lowercase(get(ENV, "EMEANS_TEST_GROUP", "all"))
GROUP in ("all", "core", "aqua", "jet") ||
    error("EMEANS_TEST_GROUP must be all, core, aqua or jet, got $GROUP")

@testset "EMeans.jl" begin
    GROUP in ("all", "aqua") && include("test_aqua.jl")
    GROUP in ("all", "jet") && include("test_jet.jl")
    if GROUP in ("all", "core")
        include("test_recipe.jl")
        include("test_assign.jl")
        include("test_emeans.jl")
        include("test_state.jl")
        include("test_closing.jl")
        include("test_spherical.jl")
        include("test_balanced.jl")
        include("test_backends.jl")
    end
end
