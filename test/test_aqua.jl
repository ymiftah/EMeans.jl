# Package hygiene with Aqua.jl: ambiguities, unbound type parameters, undefined
# exports, stale or missing dependencies and compat entries, type piracy.
using Aqua: Aqua

@testset "Aqua" begin
    Aqua.test_all(EMeans)
end
