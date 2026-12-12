# The device tests of test/test_backends.jl on a Metal GPU (Apple silicon).
# Not part of `Pkg.test()`, which runs them on JLArrays:
#
#     julia --project=test/metal -t 4 test/metal/runtests.jl
#
# Inputs are private-storage arrays and scalar indexing is an error, so any
# fallback to the host fails the tests; then the same tests on shared storage.
# Metal has no Float64: those cases are skipped. The environment takes EMeans from this repository through
# `[sources]` (Julia 1.11 or later).
using EMeans
using Metal
using Random
using Statistics: mean
using Test

include("../helpers.jl")

Metal.allowscalar(false)

storage(S) = A -> MtlArray{eltype(A), ndims(A), S}(A)

# Private storage is invisible to the host; shared storage (Metal's default)
# is what a user gets without a preference. Not `const`: it is set twice.
for (name, S) in
    (("Metal private", Metal.PrivateStorage), ("Metal shared", Metal.SharedStorage))
    global DEVICE = (
        name, array = storage(S), type = MtlArray, backend = Metal.MetalBackend(), float64 = false,
    )
    @testset "EMeans.jl on $name" begin
        include("../test_backends.jl")
    end
end
