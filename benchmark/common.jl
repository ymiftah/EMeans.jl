# Shared by benchmark/run.jl and benchmark/gpu/run.jl: the datasets.
using Random

"A mixture of `components` Gaussians with centres of scale `spread` and uneven weights."
function mixture(rng, d, n, components, spread)
    centres = spread .* randn(rng, Float32, d, components)
    weights = rand(rng, components) .^ 3
    cumulative = cumsum(weights ./ sum(weights))
    owner = [min(searchsortedfirst(cumulative, rand(rng)), components) for _ in 1:n]
    return centres[:, owner] .+ randn(rng, Float32, d, n)
end

const DATASETS = [
    (name = "mix-d64", d = 64, n = 200_000, k = 1024, components = 3000, spread = 1.0f0),
    (name = "mix-d32", d = 32, n = 500_000, k = 256, components = 1000, spread = 1.5f0),
    (name = "mix-d128", d = 128, n = 100_000, k = 4096, components = 10_000, spread = 0.7f0),
]

"Best time of `repeats` runs of `f`, and the last result."
function timed(f, repeats)
    best, result = Inf, nothing
    for _ in 1:repeats
        GC.gc()
        t = @elapsed result = f()
        best = min(best, t)
    end
    return best, result
end
