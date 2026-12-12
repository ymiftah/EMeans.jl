# The device tests of test/test_backends.jl on a CUDA GPU (NVIDIA).
# Not part of `Pkg.test()`, which runs them on JLArrays:
#
#     julia --project=test/cuda -t 8 test/cuda/runtests.jl
#
# Scalar indexing is disallowed, so any fallback to the host fails the tests.
# Unlike Metal, CUDA supports Float64, so those cases are exercised as well.
using CUDA
using EMeans
using Random
using Statistics: mean
using Test

include("../helpers.jl")

CUDA.allowscalar(false)

const DEVICE = (
    name = "CUDA", array = CuArray, type = CuArray, backend = CUDA.CUDABackend(), float64 = true,
)

@testset "EMeans.jl on CUDA" begin
    include("../test_backends.jl")
end
