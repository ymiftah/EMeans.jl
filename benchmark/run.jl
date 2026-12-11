# Benchmark of EMeans.jl against Clustering.kmeans.
#
#     julia --project=benchmark -t 4 benchmark/run.jl OUTDIR
#
# Writes to OUTDIR the datasets (`NAME.f32`, raw Float32, one point after the
# other), the recipes used (`recipes.tsv`, read by `reference.py`) and the
# results (`julia.tsv`). Every method starts from the same random points and
# is scored by the sum of squared distances of all points to their nearest
# final centroid.
using Clustering: Clustering, kmeans
using EMeans
using LinearAlgebra: BLAS
using Random
using Statistics

"A mixture of `components` Gaussians with centres of scale `spread` and uneven weights."
function mixture(rng, d, n, components, spread)
    centres = spread .* randn(rng, Float32, d, components)
    weights = rand(rng, components) .^ 3
    cumulative = cumsum(weights ./ sum(weights))
    owner = [min(searchsortedfirst(cumulative, rand(rng)), components) for _ in 1:n]
    return centres[:, owner] .+ randn(rng, Float32, d, n)
end

const DATASETS = [
    (name="mix-d64", d=64, n=200_000, k=1024, components=3000, spread=1.0f0),
    (name="mix-d32", d=32, n=500_000, k=256, components=1000, spread=1.5f0),
    (name="mix-d128", d=128, n=100_000, k=4096, components=10_000, spread=0.7f0),
]

sse(centers, X) = sum(Float64, assign(centers, X)[2])
spread(c) = std(c) / mean(c)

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

function main(outdir)
    # Julia's default leaves BLAS on half of the cores.
    BLAS.set_num_threads(Threads.nthreads())
    mkpath(outdir)
    results = open(joinpath(outdir, "julia.tsv"), "w")
    recipes = open(joinpath(outdir, "recipes.tsv"), "w")
    println(results, "dataset\tmethod\tseconds\tsse\tspread")
    println(recipes, "dataset\td\tn\tk\tmethod\tnepochs\tbatch_size\talpha0")
    function report(dataset, method, seconds, value, sizes)
        line = join((dataset, method, round(seconds; digits=3), value, sizes), '\t')
        println(results, line)
        flush(results)
        return println(line)
    end
    # Compile everything once on a small problem.
    warm = randn(MersenneTwister(0), Float32, 8, 4000)
    emeans(warm, 16)
    emeans_balanced(warm, 16)
    kmeans(warm, 16; maxiter=2, init=:rand)
    for data in DATASETS
        (; name, d, n, k) = data
        X = mixture(MersenneTwister(1), d, n, data.components, data.spread)
        write(joinpath(outdir, name * ".f32"), X)
        init = randperm(MersenneTwister(2), n)[1:k]     # the same points for every method
        for nepochs in (5, 10), law in (:throughput, :quality)
            method = "emeans-$law-$nepochs"
            recipe = Recipe(n, d, k; nepochs, batch_law=law)
            println(
                recipes,
                join(
                    (name, d, n, k, method, nepochs, recipe.batch_size, recipe.alpha0), '\t'
                ),
            )
            t, r = timed(2) do
                return emeans(X, k; nepochs, batch_law=law, init, rng=MersenneTwister(3))
            end
            report(name, method, t, sse(r.centers, X), spread(counts(r)))
        end
        for maxiter in (10, 25)
            t, r = timed(1) do
                return kmeans(X, k; maxiter, init, tol=0.0)
            end
            report(
                name, "Clustering.kmeans-$maxiter", t, sse(r.centers, X), spread(counts(r))
            )
        end
        if k <= 1024
            recipe = BalancedRecipe(n, d, k)
            println(
                recipes,
                join(
                    (name, d, n, k, "balanced-25", 25, recipe.batch_size, recipe.alpha0),
                    '\t',
                ),
            )
            t, r = timed(2) do
                return emeans_balanced(X, k; init, rng=MersenneTwister(3))
            end
            labels, distances = assign(r, X)
            sizes = [count(==(j), labels) for j in 1:k]
            report(name, "balanced-25", t, sum(Float64, distances), spread(sizes))
        end
    end
    close(results)
    return close(recipes)
end

main(get(ARGS, 1, "benchmark-results"))
