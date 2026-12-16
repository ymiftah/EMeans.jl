# The Clustering.jl extension. Clustering.jl is loaded here and not before, so
# the testsets above run without it.
@testset "without Clustering.jl" begin
    @test Base.get_extension(EMeans, :EMeansClusteringExt) === nothing
    X = rand(MersenneTwister(0), Float32, 3, 60)
    @test_throws "using Clustering" emeans(X, 4; init = :kmcen)
    @test_throws ArgumentError emeans(X, 4; init = "kmpp")
end

using Clustering: Clustering, kmeans

@testset "Clustering.jl extension" begin
    @test Base.get_extension(EMeans, :EMeansClusteringExt) !== nothing
    data = blobs(MersenneTwister(10), 8, 20, 500)
    n = size(data, 2)

    @testset "accessors" begin
        r = emeans(data, 20; rng = MersenneTwister(1))
        b = emeans_balanced(data, 20; nepochs = 4, rng = MersenneTwister(1))
        for result in (r, b)
            @test Clustering.assignments(result) === result.assignments
            @test Clustering.counts(result) === result.counts
            @test Clustering.wcounts(result) == Float64.(result.counts)
            @test Clustering.nclusters(result) == 20
        end
        # The functions of Clustering.jl that compare clusterings take labels.
        truth = repeat(1:20; inner = 500)
        @test Clustering.randindex(Clustering.assignments(r), truth)[1] > 0.6
        for fit in (emeans, emeans_balanced)
            plain = fit(data, 20; nepochs = 2, capture_assignments = false)
            @test_throws ArgumentError Clustering.assignments(plain)
        end
    end

    @testset "KmeansResult" begin
        r = emeans(data, 20; rng = MersenneTwister(1))
        labels = r.assignments
        km = Clustering.KmeansResult(r, data)
        @test km isa Clustering.KmeansResult
        @test (km.centers, km.assignments, km.counts) == (r.centers, labels, r.counts)
        distances = all_distances(r.centers, data)
        @test km.costs ≈ [distances[labels[i], i] for i in 1:n]
        @test km.totalcost ≈ sum(km.costs)
        @test_throws DimensionMismatch Clustering.KmeansResult(r, data[:, 1:10])
        # Some points have no label.
        capped = emeans(data, 20; max_points_per_centroid = 10)
        @test_throws ArgumentError Clustering.KmeansResult(capped, data)
        # A result on a device is converted on the host.
        device = emeans(JLArray(data), 20; nepochs = 2, rng = MersenneTwister(5))
        km = Clustering.KmeansResult(device, JLArray(data))
        @test km.centers isa Matrix{Float32}
        @test km.totalcost ≈ sum(Float64, assign(device, data)[2]) rtol = 1.0e-2
    end

    @testset "seeding algorithms" begin
        small = data[:, 1:10:end]
        run(init) = emeans(small, 20; init, nepochs = 2, rng = MersenneTwister(5)).centers
        seeds = Clustering.initseeds(:kmcen, small, 20)
        @test run(:kmcen) == run(Clustering.KmCentralityAlg()) == run(seeds)
        @test size(run(Clustering.KmppAlg())) == (8, 20)
        # The built-in seedings are the same with and without Clustering.jl.
        rng = MersenneTwister(5)
        expected = small[:, EMeans.kmpp_indices(rng, small, 20)]
        @test EMeans.initial_centers(:kmpp, small, 20, MersenneTwister(5)) == expected
        @test_throws ArgumentError emeans(small, 20; init = :nothing_known)
    end

    @testset "quality against Lloyd's k-means from the same start" begin
        ratios = map(1:3) do seed
            init = EMeans.kmpp_indices(MersenneTwister(seed), data, 20)
            r = emeans(data, 20; init, rng = MersenneTwister(seed))
            return sum(Float64, assign(r, data)[2]) /
                kmeans(data, 20; init, maxiter = 200).totalcost
        end
        @test maximum(ratios) < 1.02
    end
end
