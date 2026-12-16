# Spherical mode: clustering by direction.
using EMeans: normalize_columns!
using JLArrays: JLArray

@testset "spherical mode" begin
    @testset "inner product, zero centroid and objective" begin
        # test_spherical_ip_zero_objective_and_represented_statistics.
        init = Float32[0 1 -1; 0 0 0]
        points = Float32[0 0.25 1 -1 0 0; 0 sqrt(15) / 4 0 0 1 -1]
        st = EmeansState(
            2, 3, 6; nepochs = 1, batch_size = 6, alpha0 = 1, spherical = true, chunk_size = 2
        )
        start_training!(st, init)
        stats = assign_batch_and_accumulate_statistics!(st, points)
        # A zero centroid scores 0 against every point; ties go to the lowest label.
        @test stats.labels == [1, 2, 2, 3, 1, 1]
        @test st.batch_counts == [3, 2, 1]
        @test st.batch_sums == Float32[0 1.25 -1; 0 sqrt(15) / 4 0]
        @test stats.objective ≈ 7.5 atol = 1.0e-6     # Σ (2 − 2⟨x, c⟩)
        move_centroids_toward_batch_means!(st, stats); revive_underused_clusters_when_due!(st)
        finish_pass!(st)
        centers = finish_training!(st)
        @test centers[:, 1] == [0, 0]               # a zero mean stays zero
        @test st.stats[1].objective ≈ 7.5 atol = 1.0e-6
        scores = centers' * points
        labels, similarity = assign(centers, points; spherical = true)
        @test labels == [argmax(column) for column in eachcol(scores)]
        @test similarity ≈ vec(maximum(scores; dims = 1)) atol = 2.0e-7
        @test init == Float32[0 1 -1; 0 0 0]        # the caller's matrix is untouched

        # A point opposite to a centroid prefers the zero centroid, as a zero
        # point does; each then costs 2.
        st = EmeansState(2, 2, 2; nepochs = 1, batch_size = 2, alpha0 = 1, spherical = true)
        start_training!(st, Float32[0 1; 0 0])
        stats = assign_batch_and_accumulate_statistics!(st, Float32[-1 0; 0 0])
        @test (stats.labels, stats.objective) == ([1, 1], 4.0)
    end

    @testset "normalize_columns!" begin
        A = Float32[3 0 1.0f30 1.0f-30; 4 0 1.0f30 0]
        # A zero column stays zero; squaring 1e30 or 1e-30 would leave Float32.
        expected = Float32[0.6 0 sqrt(0.5f0) 1; 0.8 0 sqrt(0.5f0) 0]
        @test normalize_columns!(similar(A), A) ≈ expected
        @test Array(normalize_columns!(JLArray(zero(A)), JLArray(A))) ≈ expected
        @test normalize_columns!(A, A) ≈ expected       # in place
    end

    rng = MersenneTwister(50)
    X =
        randn(rng, Float32, 6, 3000) .+
        2 .* repeat(randn(rng, Float32, 6, 15); inner = (1, 200))
    normalize_columns!(X, X)
    n = size(X, 2)

    @testset "assign" begin
        # Centroids of different norms: the highest inner product is then not
        # the nearest centroid.
        C = randn(rng, Float32, 6, 20) .* reshape(Float32.(range(0.5, 3; length = 20)), 1, :)
        scores = C' * X
        expected = [argmax(column) for column in eachcol(scores)]
        labels, similarity = assign(C, X; spherical = true)
        @test labels == expected
        @test similarity ≈ [scores[expected[i], i] for i in 1:n]
        device_labels, device_similarity = assign(JLArray(C), JLArray(X); spherical = true)
        @test Array(device_labels) == labels && Array(device_similarity) ≈ similarity
    end

    @testset "emeans" begin
        r = emeans(X, 15; spherical = true, rng = MersenneTwister(1))
        labels = r.assignments
        @test r.spherical
        @test all(c -> isapprox(norm(c), 1; atol = 1.0e-5), eachcol(r.centers))
        # Closing: each centroid is the direction of the mean of its points.
        @test is_mean_of_members(r.centers, X, labels; direction = true)
        @test r.counts == [count(==(j), labels) for j in 1:15]
        # `assign` on the result returns similarities; for unit vectors the
        # cost 2 − 2⟨x, c⟩ is the squared distance.
        similarity = assign(r, X)[2]
        cost = sum(2 .- 2 .* Float64.(similarity))
        @test cost ≈ sum(Float64, assign(r.centers, X)[2]) rtol = 1.0e-4
        @test cost <= last(r.objective) < first(r.objective)

        r64 = emeans(Float64.(X), 15; spherical = true, nepochs = 2, rng = MersenneTwister(1))
        @test r64.centers isa Matrix{Float64}
        @test all(c -> isapprox(norm(c), 1; atol = 1.0e-12), eachcol(r64.centers))
        @test is_mean_of_members(
            r64.centers, Float64.(X), r64.assignments; rtol = 1.0e-10, direction = true
        )
        @test assign(r64, Float64.(X))[2] isa Vector{Float64}
    end

    @testset "revival, on the host and on a device" begin
        # A centroid opposite to the mean direction is rarely chosen; both
        # revival rules replace low-usage centroids on any seed.
        init = hcat(X[:, 1:14], -normalize_columns!(zeros(Float32, 6, 1), mean(X; dims = 2)))
        for (revival, nepochs) in ((:cost, 1), (0.5, 3))
            kwargs = (; init, spherical = true, revival, nepochs)
            host = emeans(X, 15; rng = MersenneTwister(2), kwargs...)
            device = emeans(JLArray(X), 15; rng = MersenneTwister(2), kwargs...)
            @test host.nsplits >= 1
            @test all(in(assign(host, X)[1]), 1:15)
            @test device.assignments == host.assignments
            @test Array(device.centers) ≈ host.centers rtol = 1.0e-4
            @test device.objective ≈ host.objective rtol = 1.0e-5
            if revival === :cost
                @test host.handover_stats !== nothing
                @test host.counts == [count(==(j), host.assignments) for j in 1:15]
                @test is_mean_of_members(host.centers, X, host.assignments; direction = true)
            end
        end
    end
end
