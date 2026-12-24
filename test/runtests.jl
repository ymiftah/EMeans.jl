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
# `test_reference.jl` replays runs of the reference itself, with its random
# draws, and compares the outcomes.

include("helpers.jl")

# The device the backend tests run on. JLArrays stands in for a GPU array
# type; test/metal/runtests.jl runs the same tests on Metal.
using JLArrays: JLArray, JLBackend
const DEVICE = (
    name = "JLArrays", array = JLArray, type = JLArray, backend = JLBackend(), float64 = true,
)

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
        include("test_reference.jl")
        include("test_assign.jl")
        include("test_emeans.jl")
        include("test_state.jl")
        include("test_closing.jl")
        include("test_spherical.jl")
        include("test_balanced.jl")
        include("test_ivf.jl")
        include("test_backends.jl")
        include("test_clustering.jl")
    end
end
