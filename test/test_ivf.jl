using EMeans: add!, search_2nn

@testset "IndexIVFFlat" begin
    rng = MersenneTwister(99)
    d, k, n, nlist = 16, 256, 1000, 16
    C = randn(rng, Float32, d, k)
    X = randn(rng, Float32, d, n)
    exact_labels, exact_dists = assign(C, X)

    @testset "exact match when nprobe == nlist" begin
        idx = IndexIVFFlat(C, nlist; nprobe = nlist, rng = MersenneTwister(1))
        @test occursin("IndexIVFFlat{Float32}", sprint(show, idx))
        labels, dists = assign(idx, X)
        @test labels == exact_labels
        @test dists ≈ exact_dists rtol = 1.0f-4

        # 2-NN matches exact AssignWorkspace second-nearest.
        ws = EMeans.AssignWorkspace{Float32}(d, k, n)
        ws.rows .= X
        cnorm = EMeans.column_norms!(zeros(Float32, k), C)
        EMeans.assign_block!(ws, n, C, cnorm; second = true)
        l1, d1, l2, d2 = search_2nn(idx, X)
        @test l1 == ws.labels && l2 == ws.second_labels
        @test d1 ≈ ws.distances rtol = 1.0f-4
        @test d2 ≈ ws.second_distances rtol = 1.0f-4
    end

    @testset "approximate recall and tie-breaking" begin
        idx = IndexIVFFlat(C, nlist; nprobe = 4, rng = MersenneTwister(2))
        labels, dists = assign(idx, X)
        # With 4/16 lists probed on well-formed coarse partitions, recall is high.
        @test mean(labels .== exact_labels) > 0.5
        @test all(dists .>= exact_dists .- 1.0f-4)

        # Ties go to lowest original centroid ID even after list reordering.
        twins = hcat(C[:, 5], C, C[:, 5])
        tidx = IndexIVFFlat(twins[:, 1:4]; nprobe = 4)
        add!(tidx, twins)
        l1, _, l2, _ = search_2nn(tidx, twins[:, 1:1])
        @test (l1[1], l2[1]) == (1, 6)
    end

    @testset "empty index and validation" begin
        idx = IndexIVFFlat(C[:, 1:4]; nprobe = 2)
        l, dists = assign(idx, X[:, 1:5])
        @test all(iszero, l) && all(isinf, dists)
        @test_throws DimensionMismatch add!(idx, randn(Float32, d + 1, 10))
        @test_throws DimensionMismatch assign(idx, randn(Float32, d + 1, 5))
        @test_throws ArgumentError assign(idx, X; nprobe = 0)
        @test_throws ArgumentError IndexIVFFlat(C, 0)
    end
end
