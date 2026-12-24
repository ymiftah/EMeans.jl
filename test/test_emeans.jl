# One-call training. The first testsets mirror TestEmeans and
# EmeansReferenceContracts of the Python reference; the others cover what is
# specific to this package (seeding, element types).

@testset "emeans" begin
    line(values...) = reshape(Float32[values...], 1, :)     # points on a line

    @testset "closing mean and assign" begin
        X, init = line(0, 2, 10, 12), line(0, 10)
        r = emeans(X, 2; init, nepochs = 1, batch_size = 4, alpha0 = 0.5)
        @test r.centers == line(1, 11)
        @test r.objective == [8.0]
        @test r.assignments == [1, 1, 2, 2]
        @test r.recipe.batch_law === nothing && r.recipe.alpha0_given
        @test assign(r, X) == ([1, 1, 2, 2], Float32[1, 1, 1, 1])
    end

    @testset "last-pass labels are not the final nearest" begin
        X, init = line(0, 1, 49, 51, 52, 53), line(0, 100)
        kwargs = (; init, nepochs = 1, batch_size = 6, alpha0 = 0.5)
        r = emeans(X, 2; kwargs...)
        @test r.assignments == [1, 1, 1, 2, 2, 2]
        @test r.centers ≈ line(50 / 3, 52)
        @test assign(r, X)[1][3] == 2               # 49 is nearer the final 52
        # Without the labels the training is the same.
        plain = emeans(X, 2; capture_assignments = false, kwargs...)
        @test plain.assignments === nothing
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
        start_training!(st, line(0, 100))
        train_on_batch!(st, line(0, 1))
        @test st.centers == line(0.5, 100)
        train_on_batch!(st, line(99, 100))
        @test st.centers == line(0.5, 99.5)
        finish_pass!(st)
        @test finish_training!(st) == line(0.5, 99.5)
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
            start_training!(st, init)
            order, frozen = Int[], true
            for pass_rows in rows
                order = randperm(rng, 31)
                for first in 1:7:pass_rows
                    batch = X[:, order[first:min(first + 6, pass_rows)]]
                    before = copy(st.centers)
                    stats = assign_batch_and_accumulate_statistics!(st, batch[:, 1:min(2, end)])
                    size(batch, 2) > 2 && (stats = assign_batch_and_accumulate_statistics!(st, batch[:, 3:end]))
                    frozen &= st.centers == before
                    move_centroids_toward_batch_means!(st, stats); revive_underused_clusters_when_due!(st)
                end
                finish_pass!(st)
            end
            @test frozen                            # accumulating moves nothing
            @test finish_training!(st) ≈ r.centers
            @test [s.objective for s in st.stats] ≈ r.objective
            # Labels: those of the last pass, 0 for the points it did not visit.
            labels = r.assignments
            visited = order[1:last(rows)]
            @test all(iszero, labels[setdiff(1:31, visited)]) && all(>(0), labels[visited])
            @test is_mean_of_members(r.centers, X, labels; rtol = 1.0e-6)
            @test r.counts == [count(==(j), labels) for j in 1:4]
            @test last(r.stats).imbalance == 4 * sum(abs2, r.counts) / last(rows)^2
        end
    end

    @testset "seeds drawn from the training subset" begin
        X = rand(MersenneTwister(0), Float32, 4, 400)
        # The initial centroids are points of the subset, as in the reference;
        # columns or centroids given by the caller are taken as they are.
        subset = EMeans.training_subset(X, 8, 10, MersenneTwister(5))
        inside = Set(eachcol(X[:, subset]))
        for init in (:rand, :kmpp), seed in 1:5
            seeds = EMeans.initial_centers(init, X, 8, MersenneTwister(seed), subset)
            @test allunique(eachcol(seeds)) && all(in(inside), eachcol(seeds))
        end
        @test EMeans.initial_centers(1:8, X, 8, MersenneTwister(1), subset) == X[:, 1:8]
        @test EMeans.initial_centers(X[:, 1:8], X, 8, MersenneTwister(1), subset) == X[:, 1:8]
    end

    @testset "k-means++ seeding" begin
        # Large enough for several tasks; the slow definition alongside.
        for X in (randn(MersenneTwister(1), Float32, 16, 20_000), rand(MersenneTwister(2), 0:9, 5, 300))
            rng = MersenneTwister(3)
            indices = [rand(rng, axes(X, 2))]
            while length(indices) < 6
                costs = vec(minimum(all_distances(X[:, indices], X); dims = 1))
                push!(indices, EMeans.weighted_index(rng, costs))
            end
            @test EMeans.kmpp_indices(MersenneTwister(3), X, 6) == indices
        end
        # The distances are computed in place: no more memory than the costs need.
        X = randn(MersenneTwister(1), Float32, 16, 20_000)
        @test @allocated(EMeans.kmpp_indices(MersenneTwister(3), X, 6)) < 3 * 8 * 20_000
        X = randn(MersenneTwister(4), Float32, 3, 50)
        @test length(unique(EMeans.kmpp_indices(MersenneTwister(1), X, 50))) == 50
        X[2, 7] = NaN32
        @test_throws ArgumentError EMeans.kmpp_indices(MersenneTwister(1), X, 5)
    end

    @testset "max_points_per_centroid trains on a seeded subset" begin
        X = rand(MersenneTwister(0), Float32, 4, 400)
        kwargs = (; nepochs = 2, batch_size = 32, alpha0 = 0.3)
        capped = emeans(X, 8; max_points_per_centroid = 10, rng = MersenneTwister(5), kwargs...)
        labels = capped.assignments
        @test length(labels) == 400 && count(>(0), labels) == 80
        @test capped.recipe.n == 80                 # the recipe is that of the subset
        @test sum(capped.counts) == 80
        @test is_mean_of_members(capped.centers, X, labels)
        # A cap that does not bind changes nothing.
        loose = emeans(X, 8; max_points_per_centroid = 50, rng = MersenneTwister(5), kwargs...)
        plain = emeans(X, 8; rng = MersenneTwister(5), kwargs...)
        @test (loose.centers, loose.assignments) == (plain.centers, plain.assignments)
        @test_throws ArgumentError emeans(X, 8; max_points_per_centroid = 0)
        # Training with a binding cap matches training directly on the subset.
        init = X[:, 1:8]
        capped_init = emeans(
            X, 8; init, max_points_per_centroid = 10, rng = MersenneTwister(5), kwargs...
        )
        rng_ref = MersenneTwister(5)
        kept = sort!(EMeans.sample_indices(rng_ref, size(X, 2), 80))
        @test kept == findall(>(0), capped_init.assignments)
        ref = emeans(X[:, kept], 8; init, rng = rng_ref, kwargs...)
        @test capped_init.centers == ref.centers
        @test capped_init.assignments[kept] == ref.assignments
    end

    @testset "fresh runs are deterministic and leave the global generator alone" begin
        X = randn(MersenneTwister(123), Float32, 4, 40)
        run() = emeans(X, 3; nepochs = 2, batch_size = 11, alpha0 = 0.2, rng = MersenneTwister(1))
        Random.seed!(99)
        a = run()
        after = rand()
        b = run()
        @test (a.centers, a.objective, a.assignments) ==
            (b.centers, b.objective, b.assignments)
        Random.seed!(99)
        @test rand() == after
    end

    data = blobs(MersenneTwister(10), 8, 20, 500)
    n = size(data, 2)

    @testset "result" begin
        r = emeans(data, 20; rng = MersenneTwister(1))
        labels = r.assignments
        @test r.centers isa Matrix{Float32} && size(r.centers) == (8, 20)
        @test r.counts == [count(==(j), labels) for j in 1:20]
        @test is_mean_of_members(r.centers, data, labels)
        @test r.objective == [s.objective for s in r.stats] && length(r.objective) == 5
        @test occursin("20 clusters", sprint(show, r))
        # The chunk size changes memory use, not the clustering.
        chunked = emeans(data, 20; rng = MersenneTwister(1), chunk_size = 97)
        @test chunked.assignments == labels && chunked.centers ≈ r.centers
    end

    @testset "initialisation" begin
        small = data[:, 1:10:end]
        seeds = collect(1:50:1000)
        run(init) = emeans(small, 20; init, nepochs = 2, rng = MersenneTwister(5)).centers
        @test run(seeds) == run(small[:, seeds])
        @test run(:kmpp) != run(:rand)
        # Random seeds are distinct points; k-means++ seeds are spread out,
        # so the points are much nearer to them.
        cost(indices) = sum(Float64, assign(data[:, indices], data)[2])
        random = [EMeans.sample_indices(MersenneTwister(seed), n, 20) for seed in 1:5]
        spread = [EMeans.kmpp_indices(MersenneTwister(seed), data, 20) for seed in 1:5]
        @test all(allunique, random) && all(indices -> all(in(1:n), indices), random)
        @test all(allunique, spread) && all(indices -> all(in(1:n), indices), spread)
        @test sort(EMeans.sample_indices(MersenneTwister(1), 30, 30)) == 1:30
        @test sum(cost, spread) < sum(cost, random) / 2
        # Points that coincide: nothing to weigh, the seeds are still valid.
        @test all(in(1:6), EMeans.kmpp_indices(MersenneTwister(1), ones(Float32, 2, 6), 4))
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
        @test emeans(small, 100; init = collect(1:100), revival = :none).counts ==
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
        @test run(shifted).assignments == run(small[:, 2:50]).assignments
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
