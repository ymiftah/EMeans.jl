using Aqua
using EMeans
using Random
using Test

@testset "EMeans.jl" begin
    @testset "Aqua" begin
        Aqua.test_all(EMeans)
    end
    include("test_recipe.jl")
    include("test_assign.jl")
    include("test_state.jl")
    include("test_closing.jl")
    include("test_emeans.jl")
    include("test_backends.jl")
    include("test_spherical.jl")
    include("test_balanced.jl")
end
