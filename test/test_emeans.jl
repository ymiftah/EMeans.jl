# One-call training. The first testsets mirror TestEmeans and
# EmeansReferenceContracts of the Python reference; the others cover what is
# specific to this package (the Clustering.jl interface, element types).
using Clustering: Clustering, kmeans

@testset "emeans" begin
    line(values...) = reshape(Float32[values...], 1, :)     # points on a line

    @testset "closing mean and assign" begin
        X, init = line(0, 2, 10, 12), line(0, 10)
        r = emeans(X, 2; init, nepochs = 1, batch_size = 4, alpha0 = 0.5)
        @test r.centers == line(1, 11)
        @test r.objective == [8.0]
        @test assignments(r) == [1, 1, 2, 2]
        @test r.recipe.batch_law === nothing && r.recipe.alpha0_given
        @test assign(r, X) == ([1, 1, 2, 2], Float32[1, 1, 1, 1])
    end

    @testset "last-pass labels are not the final nearest" begin
        X, init = line(0, 1, 49, 51, 52, 53), line(0, 100)
        kwargs = (; init, nepochs = 1, batch_size = 6, alpha0 = 0.5)
        r = emeans(X, 2; kwargs...)
        @test assignments(r) == [1, 1, 1, 2, 2, 2]
        @test r.centers ≈ line(50 / 3, 52)
        @test assign(r, X)[1][3] == 2               # 49 is nearer the final 52
        # Without the labels the training is the same.
        plain = emeans(X, 2; capture_assignments = false, kwargs...)
        @test plain.assignments === nothing
        @test_throws ArgumentError assignments(plain)
        @test (plain.centers, plain.objective) == (r.centers, r.objective)
    end

    @testset "an untouched centroid retains its position" begin
        X, init = line(0, 1, 2, 3), line(0, 100)
        for nepochs in (1, 2)
            r = emeans(X, 2; init, nepochs, batch_size = 4, alpha0 = 1)
            @test r.centers == line(1.5, 100)
        end
        # A cluster empty in the first batch (alpha0 = 1) keeps its position
        # and updates cleanly in the second batch.
        st = EmeansState(1, 2, 4; nepochs = 1, batch_size = 2, alpha0 = 1, revival = :none)
        begin!(st, line(0, 100))
        step!(st, line(0, 1))
        @test st.centers == line(0.5, 100)
        step!(st, line(99, 100))
        @test st.centers == line(0.5, 99.5)
        end_epoch!(st)
        @test finalize!(st) == line(0.5, 99.5)
        r = emeans(
            line(99, 0, 1, 100),
            2;
            init = line(0, 100),
            nepochs = 1,
            batch_size = 2,
            alpha0 = 1,
            revival = :none,
            rng = MersenneTwister(1),
        )
        @test r.centers == line(0.5, 99.5)
    end

    @testset "revival starts on the fifth update" begin
        X, init = zeros(Float32, 1, 10), line(0, 10)
        nsplits(nepochs) =
            emeans(X, 2; init, nepochs, batch_size = 10, alpha0 = 0.5, revival = 0.1).nsplits
        @test (nsplits(4), nsplits(5)) == (0, 1)
    end

    @testset "removal cost keeps a far blob and revives a dead centroid" begin
        rng = MersenneTwister(0)
        X = hcat(randn(rng, Float32, 4, 4000), randn(rng, Float32, 4, 40) .+ 20)
        init = hcat(X[:, 1:2], X[:, end], fill(-50.0f0, 4))
        for (revival, far_kept) in ((:cost, true), (0.1, false))
            r = emeans(X, 4; init, nepochs = 3, revival, rng = MersenneTwister(1))
            near_blob = minimum(maximum(abs, r.centers .- 20; dims = 1)) < 1
            @test near_blob == far_kept
            @test maximum(abs, r.centers) < 30      # the dead centroid moved
        end
    end

    @testset "fractional epochs preserve batches and closing labels" begin
        X = line((0:30) ./ 4...)
        init = X[:, [1, 11, 21, 31]]
        cases = (
            (2, [31, 31]), (2.5, [31, 16, 31]), (1.25, [8, 31]), (0.5, [16]), (0.1, [3]),
        )
        @testset "nepochs = $nepochs" for (nepochs, rows) in cases
            kwargs = (; nepochs, batch_size = 7, alpha0 = 0.2, chunk_size = 3)
            r = emeans(X, 4; init, rng = MersenneTwister(7), kwargs...)
            recipe = r.recipe
            @test recipe.epoch_rows == rows
            @test (recipe.epoch_steps, recipe.total_steps) ==
                (cld.(rows, 7), sum(cld.(rows, 7)))
            # The caller-driven loop, replaying the draws of `emeans` and
            # supplying each batch in two pieces, gives the same model.
            rng = MersenneTwister(7)
            st = EmeansState(1, 4, 31; rng = Random.Xoshiro(rand(rng, UInt64)), kwargs...)
            begin!(st, init)
            order, frozen = Int[], true
            for pass_rows in rows
                order = randperm(rng, 31)
                for first in 1:7:pass_rows
                    batch = X[:, order[first:min(first + 6, pass_rows)]]
                    before = copy(st.centers)
                    stats = accumulate!(st, batch[:, 1:min(2, end)])
                    size(batch, 2) > 2 && (stats = accumulate!(st, batch[:, 3:end]))
                    frozen &= st.centers == before
                    update!(st, stats)
                end
                end_epoch!(st)
            end
            @test frozen                            # accumulating moves nothing
            @test finalize!(st) ≈ r.centers
            @test [s.objective for s in st.stats] ≈ r.objective
            # Labels: those of the last pass, 0 for the points it did not visit.
            labels = assignments(r)
            visited = order[1:last(rows)]
            @test all(iszero, labels[setdiff(1:31, visited)]) && all(>(0), labels[visited])
            @test is_mean_of_members(r.centers, X, labels; rtol = 1.0e-6)
            @test counts(r) == [count(==(j), labels) for j in 1:4]
            @test last(r.stats).imbalance == 4 * sum(abs2, counts(r)) / last(rows)^2
        end
    end

    @testset "max_points_per_centroid trains on a seeded subset" begin
        X = rand(MersenneTwister(0), Float32, 4, 400)
        kwargs = (; nepochs = 2, batch_size = 32, alpha0 = 0.3)
        capped = emeans(X, 8; max_points_per_centroid = 10, rng = MersenneTwister(5), kwargs...)
        labels = assignments(capped)
        @test length(labels) == 400 && count(>(0), labels) == 80
        @test capped.recipe.n == 80                 # the recipe is that of the subset
        @test sum(counts(capped)) == 80
        @test is_mean_of_members(capped.centers, X, labels)
        @test_throws ArgumentError KmeansResult(capped, X)   # some points have no label
        # A cap that does not bind changes nothing.
        loose = emeans(X, 8; max_points_per_centroid = 50, rng = MersenneTwister(5), kwargs...)
        plain = emeans(X, 8; rng = MersenneTwister(5), kwargs...)
        @test (loose.centers, assignments(loose)) == (plain.centers, assignments(plain))
        @test_throws ArgumentError emeans(X, 8; max_points_per_centroid = 0)
        # Training with a binding cap matches training directly on the subset.
        init = X[:, 1:8]
        capped_init = emeans(
            X, 8; init, max_points_per_centroid = 10, rng = MersenneTwister(5), kwargs...
        )
        rng_ref = MersenneTwister(5)
        kept = sort!(Clustering.initseeds(:rand, X, 80; rng = rng_ref))
        @test kept == findall(>(0), assignments(capped_init))
        ref = emeans(X[:, kept], 8; init, rng = rng_ref, kwargs...)
        @test capped_init.centers == ref.centers
        @test assignments(capped_init)[kept] == assignments(ref)
    end

    @testset "fresh runs are deterministic and leave the global generator alone" begin
        X = randn(MersenneTwister(123), Float32, 4, 40)
        run() = emeans(X, 3; nepochs = 2, batch_size = 11, alpha0 = 0.2, rng = MersenneTwister(1))
        Random.seed!(99)
        a = run()
        after = rand()
        b = run()
        @test (a.centers, a.objective, assignments(a)) ==
            (b.centers, b.objective, assignments(b))
        Random.seed!(99)
        @test rand() == after
    end

    data = blobs(MersenneTwister(10), 8, 20, 500)
    n = size(data, 2)

    @testset "result and Clustering.jl interface" begin
        r = emeans(data, 20; rng = MersenneTwister(1))
        labels = assignments(r)
        @test r isa Clustering.ClusteringResult
        @test r.centers isa Matrix{Float32} && size(r.centers) == (8, 20)
        @test nclusters(r) == 20
        @test counts(r) == [count(==(j), labels) for j in 1:20]
        @test wcounts(r) == Float64.(counts(r))
        @test is_mean_of_members(r.centers, data, labels)
        @test r.objective == [s.objective for s in r.stats] && length(r.objective) == 5
        @test occursin("20 clusters", sprint(show, r))
        # The chunk size changes memory use, not the clustering.
        chunked = emeans(data, 20; rng = MersenneTwister(1), chunk_size = 97)
        @test assignments(chunked) == labels && chunked.centers ≈ r.centers

        km = KmeansResult(r, data)
        @test km isa Clustering.KmeansResult
        @test (km.centers, km.assignments, km.counts) == (r.centers, labels, counts(r))
        distances = all_distances(r.centers, data)
        @test km.costs ≈ [distances[labels[i], i] for i in 1:n]
        @test km.totalcost ≈ sum(km.costs)
        @test_throws DimensionMismatch KmeansResult(r, data[:, 1:10])
    end

    @testset "quality against Lloyd's k-means from the same start" begin
        ratios = map(1:3) do seed
            init = Clustering.initseeds(:kmpp, data, 20; rng = MersenneTwister(seed))
            r = emeans(data, 20; init, rng = MersenneTwister(seed))
            return sum(Float64, assign(r, data)[2]) /
                kmeans(data, 20; init, maxiter = 200).totalcost
        end
        @test maximum(ratios) < 1.02
    end

    @testset "initialisation" begin
        small = data[:, 1:10:end]
        seeds = collect(1:50:1000)
        run(init) = emeans(small, 20; init, nepochs = 2, rng = MersenneTwister(5)).centers
        @test run(seeds) == run(small[:, seeds])
        @test run(:kmpp) == run(Clustering.KmppAlg())
        @test run(:kmpp) != run(:rand)
        @test_throws ArgumentError emeans(small, 20; init = [1, 2, 3])
        @test_throws BoundsError emeans(small, 2; init = [1, 1001])
        @test_throws DimensionMismatch emeans(small, 20; init = small[:, 1:19])
    end

    @testset "element types" begin
        small = data[:, 1:10:end]
        run(points) = emeans(points, 20; nepochs = 2, rng = MersenneTwister(6)).centers
        reference = run(small)
        wide = run(Float64.(small))
        @test wide isa Matrix{Float64}
        @test wide ≈ reference rtol = 1.0e-3
        # Any AbstractMatrix works, and element types other than Float64 are
        # clustered in Float32: here a view of an integer matrix.
        integers = round.(Int, 10 .* data)
        narrow = run(view(integers, :, 1:10:n))
        @test narrow isa Matrix{Float32}
        @test narrow == run(Float32.(integers[:, 1:10:n]))
    end

    @testset "edge cases and invalid arguments" begin
        small = data[:, 1:100]
        @test emeans(small, 1).centers ≈ mean(small; dims = 2)
        @test counts(emeans(small, 100; init = collect(1:100), revival = :none)) ==
            ones(Int, 100)
        bad = copy(small)
        bad[1, 1] = Inf32
        for (data, k, kwargs) in (
                (small, 0, (;)),
                (small, 101, (;)),
                (small, 5, (; display = :loud)),
                (small, 5, (; revival = :always)),
                (small, 5, (; revival = -1)),
                (small, 5, (; revival = true)),
                (small, 5, (; alpha0 = 1.5)),
                (bad, 5, (; init = collect(2:6))),
            )
            @test_throws ArgumentError emeans(data, k; kwargs...)
        end
        # An array whose axes do not start at 1 is read by position: the
        # labels are those of its columns in order.
        shifted = view(small, :, Base.IdentityUnitRange(2:50))
        @test axes(shifted, 2) == 2:50
        run(A) = emeans(A, 5; rng = MersenneTwister(1))
        @test assignments(run(shifted)) == assignments(run(small[:, 2:50]))
        @test assign(small[:, 1:5], shifted) == assign(small[:, 1:5], small[:, 2:50])
    end

    @testset "display" begin
        printed(display) = mktemp() do path, io
            redirect_stdout(io) do
                emeans(data[:, 1:500], 5; nepochs = 1.4, display, rng = MersenneTwister(9))
            end
            flush(io)
            return readlines(path)
        end
        @test isempty(printed(:none))
        lines = printed(:iter)
        @test length(lines) == 4
        @test startswith(
            lines[1], "e-means: 500 points in dimension 8, 5 clusters, 1.4 passes"
        )
        @test startswith(lines[2], "  pass 1 / 2 (200 points")
        @test startswith(lines[4], "e-means finished")
        @test length(printed(:final)) == 2
    end
end
