# Static analysis with JET.jl: inferred errors and runtime dispatch.
using JET: JET, @test_call, @test_opt
using JLArrays: JLArray
using EMeans: KA, train!

@testset "JET" begin
    @testset "whole package" begin
        JET.test_package(EMeans; target_modules = (EMeans,))
    end

    # The training loops, for each state layout: `emeans` reaches them through
    # one dynamic call, which the analysis does not follow. No error may be
    # inferred in them, and no call may be left to runtime dispatch.
    @testset "training loops" begin
        X = randn(MersenneTwister(1), Float32, 8, 400)
        init = X[:, 1:16]
        for A in (X, JLArray(X))
            backend = KA.get_backend(A)
            for revival in (:cost, 0.1, :none), spherical in (false, true)
                st = EmeansState(8, 16, 400; backend, revival, spherical)
                args = (st, A, init, nothing, Xoshiro(2), true, true, :none)
                @test_call target_modules = (EMeans,) train!(args...)
                @test_opt target_modules = (EMeans,) train!(args...)
            end
            st = BalancedEmeansState(8, 16, 400; backend)
            args = (st, A, init, nothing, Xoshiro(2), true, nothing, false, :none)
            @test_call target_modules = (EMeans,) train!(args...)
            @test_opt target_modules = (EMeans,) train!(args...)
        end
        @test_call target_modules = (EMeans,) assign(init, X)
        @test_opt target_modules = (EMeans,) assign(init, X)
    end
end
