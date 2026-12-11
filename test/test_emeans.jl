using Clustering: Clustering, kmeans
using Statistics: mean

"Well-separated Gaussian blobs: `per` points around each of `c` centres."
function blobs(rng, T, d, c, per; spread=8)
    centres = spread .* randn(rng, T, d, c)
    return repeat(centres; inner=(1, per)) .+ randn(rng, T, d, c * per)
end

total_cost(r, X) = sum(Float64, assign(r, X)[2])

@testset "emeans" begin
    rng = MersenneTwister(10)
    X = blobs(rng, Float32, 8, 20, 500)
    n = size(X, 2)

    @testset "result invariants" begin
        # Mass-based revival keeps the closing invariant below exact.
        r = emeans(X, 20; rng=MersenneTwister(1), revival=0.1)
        @test r isa Clustering.ClusteringResult
        @test size(r.centers) == (8, 20)
        @test eltype(r.centers) == Float32
        @test nclusters(r) == 20
        @test sum(counts(r)) == n
        @test wcounts(r) == Float64.(counts(r))
        labels = assignments(r)
        @test all(in(1:20), labels)
        @test counts(r) == [count(==(j), labels) for j in 1:20]
        # Closing mean: each centroid is the mean of the points labelled with it.
        for j in 1:20
            members = findall(==(j), labels)
            isempty(members) && continue
            @test r.centers[:, j] ≈ vec(mean(X[:, members]; dims=2)) rtol = 1e-3
        end
        @test length(r.objective) == length(r.stats) == 5
        @test r.objective == [s.objective for s in r.stats]
        @test r.objective[end] < r.objective[1]
        @test issorted([s.time for s in r.stats])
        @test r.recipe.n == n
        @test occursin("20 clusters", sprint(show, r))
    end

    @testset "quality against Lloyd's k-means from the same start" begin
        ratios = map(1:5) do seed
            init = Clustering.initseeds(:kmpp, X, 20; rng=MersenneTwister(seed))
            r = emeans(X, 20; init, rng=MersenneTwister(seed))
            km = kmeans(X, 20; init, maxiter=200)
            total_cost(r, X) / km.totalcost
        end
        @test maximum(ratios) < 1.02
        @test mean(ratios) < 1.005
    end

    @testset "reproducibility" begin
        a = emeans(X, 20; rng=MersenneTwister(3))
        b = emeans(X, 20; rng=MersenneTwister(3))
        @test a.centers == b.centers
        @test assignments(a) == assignments(b)
        c = emeans(X, 20; rng=MersenneTwister(4))
        @test a.centers != c.centers
        # chunk_size affects neither the labels nor, up to rounding, the centroids.
        d = emeans(X, 20; rng=MersenneTwister(3), chunk_size=97)
        @test assignments(d) == assignments(a)
        @test d.centers ≈ a.centers
    end

    @testset "initialisation" begin
        seeds = collect(1:500:n)
        by_index = emeans(X, 20; init=seeds, rng=MersenneTwister(5))
        by_matrix = emeans(X, 20; init=X[:, seeds], rng=MersenneTwister(5))
        @test by_index.centers == by_matrix.centers
        @test emeans(X, 20; init=:kmpp, rng=MersenneTwister(5)) isa EmeansResult
        @test emeans(X, 20; init=Clustering.KmppAlg(), rng=MersenneTwister(5)) isa
            EmeansResult
        @test_throws ArgumentError emeans(X, 20; init=[1, 2, 3])
        @test_throws BoundsError emeans(X, 2; init=[1, n + 1])
        @test_throws DimensionMismatch emeans(X, 20; init=X[:, 1:19])
    end

    @testset "element types" begin
        r64 = emeans(Float64.(X), 20; rng=MersenneTwister(6))
        @test eltype(r64.centers) == Float64
        r32 = emeans(X, 20; rng=MersenneTwister(6))
        @test r64.centers ≈ r32.centers rtol = 1e-2
        ints = round.(Int, 10 .* X)
        @test eltype(emeans(ints, 20; rng=MersenneTwister(6)).centers) == Float32
        # Any AbstractMatrix works, not only Matrix.
        v = emeans(view(X, :, 1:5000), 10; rng=MersenneTwister(6))
        m = emeans(X[:, 1:5000], 10; rng=MersenneTwister(6))
        @test v.centers == m.centers
    end

    @testset "pass budget" begin
        # 2.5 passes: the half pass comes before the last full pass.
        r = emeans(X, 20; nepochs=2.5, rng=MersenneTwister(7))
        @test r.recipe.epoch_rows == [n, n ÷ 2, n]
        @test length(r.objective) == 3
        @test sum(counts(r)) == n
        # Below one pass, the points not visited keep label 0.
        r = emeans(X, 20; nepochs=0.5, rng=MersenneTwister(7), revival=0.1)
        @test count(==(0), assignments(r)) == n ÷ 2
        @test sum(counts(r)) == n ÷ 2
        @test_throws ArgumentError KmeansResult(r, X)
    end

    @testset "options" begin
        r = emeans(X, 20; capture_assignments=false, rng=MersenneTwister(8))
        @test r.assignments === nothing
        @test_throws ArgumentError assignments(r)
        @test sum(counts(r)) == n
        @test emeans(X, 20; batch_law=:quality, rng=MersenneTwister(8)).recipe.batch_size <
            emeans(X, 20; batch_law=:throughput, rng=MersenneTwister(8)).recipe.batch_size
        @test emeans(X, n).recipe.k == n           # k == n is allowed
        @test size(emeans(X, 1).centers) == (8, 1)
        @test_throws ArgumentError emeans(X, 0)
        @test_throws ArgumentError emeans(X, n + 1)
        @test_throws ArgumentError emeans(X, 20; display=:loud)
        @test_throws ArgumentError emeans(X, 20; revival=:always)
        bad = copy(X)
        bad[1, 1] = Inf32
        @test_throws ArgumentError emeans(bad, 20; init=collect(2:21))
    end

    @testset "display" begin
        quiet = mktemp() do _, io
            redirect_stdout(() -> emeans(X, 20; rng=MersenneTwister(9)), io)
            flush(io)
            position(io)
        end
        @test quiet == 0
        text = mktemp() do path, io
            redirect_stdout(() -> emeans(X, 20; rng=MersenneTwister(9), display=:iter), io)
            flush(io)
            read(path, String)
        end
        @test occursin("pass 5 / 5", text)
        @test occursin("e-means finished", text)
    end

    @testset "KmeansResult conversion" begin
        r = emeans(X, 20; rng=MersenneTwister(11))
        km = KmeansResult(r, X)
        @test km isa Clustering.KmeansResult
        @test km.centers == r.centers
        @test km.assignments == assignments(r)
        @test km.counts == counts(r)
        @test km.totalcost ≈ sum(km.costs)
        expected = [sum(abs2, X[:, i] .- r.centers[:, km.assignments[i]]) for i in 1:n]
        @test km.costs ≈ expected
        @test_throws DimensionMismatch KmeansResult(r, X[:, 1:10])
    end

    @testset "the caller-driven loop reproduces emeans" begin
        seed = 12
        r = emeans(X, 20; rng=MersenneTwister(seed))
        # Replay the draws emeans makes from its generator, in order.
        rng = MersenneTwister(seed)
        init = Clustering.initseeds(:rand, X, 20; rng)
        st = EmeansState(8, 20, n; rng=Random.Xoshiro(rand(rng, UInt64)))
        begin!(st, X[:, init])
        labels = zeros(Int, n)
        batch_size = st.recipe.batch_size
        for rows in st.recipe.epoch_rows
            order = randperm(rng, n)
            for first in 1:batch_size:rows
                index = order[first:min(first + batch_size - 1, rows)]
                labels[index] = step!(st, X[:, index])
            end
            end_epoch!(st)
        end
        @test finalize!(st) == r.centers
        @test labels == assignments(r)
        @test [s.objective for s in st.stats] == r.objective
    end
end
