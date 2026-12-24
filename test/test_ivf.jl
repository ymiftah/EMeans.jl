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

        # Monotonicity of nprobe: more probes => higher recall, lower mean distance.
        d1_mean = mean(assign(idx, X; nprobe = 1)[2])
        d4_mean = mean(assign(idx, X; nprobe = 4)[2])
        dfull_mean = mean(assign(idx, X; nprobe = nlist)[2])
        @test d1_mean >= d4_mean - 1.0f-4
        @test d4_mean >= dfull_mean - 1.0f-4
    end

    @testset "probes the nearest lists that are not empty" begin
        # Coarse centroids drawn apart from the centroids: many lists are empty.
        coarse = 2 .* randn(MersenneTwister(11), Float32, d, 60)
        few = C[:, 1:40]
        lists = assign(coarse, few)[1]
        filled = sort!(unique(lists))
        @test length(filled) < 40
        order = [sort(filled; by = c -> sum(abs2, X[:, i] .- coarse[:, c])) for i in 1:n]
        idx = IndexIVFFlat(coarse; nprobe = 1)
        add!(idx, few)
        for nprobe in (1, 3, 8)
            expected = map(1:n) do i
                probed = findall(in(first(order[i], nprobe)), lists)
                probed[argmin([sum(abs2, X[:, i] .- few[:, j]) for j in probed])]
            end
            @test assign(idx, X; nprobe)[1] == expected
        end
        # Probing as many lists as there are filled ones is exhaustive.
        @test assign(idx, X; nprobe = length(filled))[1] == assign(few, X)[1]
    end

    @testset "rebuild, partial lists, chunking, views, Float64 and d > 128" begin
        # Rebuild replaces prior centroids completely.
        idx = IndexIVFFlat(C, nlist; nprobe = nlist, rng = MersenneTwister(3))
        C2 = randn(MersenneTwister(4), Float32, d, k) .+ 20.0f0
        add!(idx, C2)
        l2, d2 = assign(idx, X)
        el2, ed2 = assign(C2, X)
        @test l2 == el2
        @test d2 ≈ ed2 rtol = 1.0f-4

        # Partially empty lists & 1-centroid probed set: 2-NN returns (0, Inf) for 2nd.
        coarse_two = Float32[0 100; 0 0]
        pidx = IndexIVFFlat(coarse_two; nprobe = 1)
        add!(pidx, Float32[1; 0;;])
        # Query near list 1 (1 centroid): valid 1-NN, missing 2-NN.
        q1_l1, q1_d1, q1_l2, q1_d2 = search_2nn(pidx, Float32[2; 0;;])
        @test (q1_l1[1], q1_l2[1]) == (1, 0)
        @test q1_d1[1] ≈ 1.0f0 && isinf(q1_d2[1])
        # Query near list 2, which is empty: list 1 is probed in its place, as in
        # the reference (`IndexIVFFlat.set_routing_nonempty`).
        q2_l1, q2_d1, q2_l2, q2_d2 = search_2nn(pidx, Float32[99; 0;;])
        @test (q2_l1[1], q2_l2[1]) == (1, 0)
        @test q2_d1[1] ≈ 98.0f0^2 && isinf(q2_d2[1])
        # Filling list 2 afterwards makes it reachable again.
        add!(pidx, Float32[1 98; 0 0])
        @test search_2nn(pidx, Float32[99; 0;;])[1] == [2]

        # Chunked search and non-contiguous view match full dense search.
        cidx = IndexIVFFlat(C, nlist; nprobe = nlist, rng = MersenneTwister(5))
        cl, cd = assign(cidx, X; chunk_size = 137)
        @test cl == exact_labels
        @test cd ≈ exact_dists rtol = 1.0f-4
        vl, vd = assign(cidx, view(X, :, 1:2:n); chunk_size = 73)
        @test vl == exact_labels[1:2:n]
        @test vd ≈ exact_dists[1:2:n] rtol = 1.0f-4

        # Float64 exact parity.
        C64, X64 = Float64.(C), Float64.(X[:, 1:200])
        idx64 = IndexIVFFlat(C64, nlist; nprobe = nlist, rng = MersenneTwister(6))
        l64, d64 = assign(idx64, X64)
        el64, ed64 = assign(C64, X64)
        @test l64 == el64
        @test d64 ≈ ed64 rtol = 1.0e-10

        # High dimension (d > 128) and NaN query point.
        Ch = randn(MersenneTwister(7), Float32, 160, 64)
        Xh = randn(MersenneTwister(8), Float32, 160, 80)
        idxh = IndexIVFFlat(Ch, 8; nprobe = 8, rng = MersenneTwister(9))
        lh, dh = assign(idxh, Xh)
        elh, edh = assign(Ch, Xh)
        @test lh == elh
        @test dh ≈ edh rtol = 1.0f-4
        Xnan = copy(Xh[:, 1:4])
        Xnan[3, 2] = NaN32
        ln, dn = assign(idxh, Xnan)
        @test ln[2] == 0 && isinf(dn[2])
        @test ln[1] == elh[1]
    end

    @testset "empty index and validation" begin
        idx = IndexIVFFlat(C[:, 1:4]; nprobe = 2)
        l, dists = assign(idx, X[:, 1:5])
        @test all(iszero, l) && all(isinf, dists)
        # Empty query matrix returns typed empty outputs.
        el, ed = assign(idx, zeros(Float32, d, 0))
        @test el isa Vector{Int} && ed isa Vector{Float32} && isempty(el) && isempty(ed)
        sl1, sd1, sl2, sd2 = search_2nn(idx, zeros(Float32, d, 0))
        @test all(isempty, (sl1, sd1, sl2, sd2))

        # Re-populating with zero fine centroids clears the index.
        populated = IndexIVFFlat(C, nlist; nprobe = nlist, rng = MersenneTwister(10))
        add!(populated, zeros(Float32, d, 0))
        cl, cdists = assign(populated, X[:, 1:5])
        @test all(iszero, cl) && all(isinf, cdists)

        # nprobe > nlist clamps to nlist and matches exact assignment.
        clamped = IndexIVFFlat(C, nlist; nprobe = nlist + 10, rng = MersenneTwister(1))
        @test clamped.nprobe == nlist
        @test assign(clamped, X; nprobe = nlist + 10)[1] == exact_labels

        @test_throws DimensionMismatch add!(idx, randn(Float32, d + 1, 10))
        @test_throws DimensionMismatch assign(idx, randn(Float32, d + 1, 5))
        @test_throws ArgumentError assign(idx, X; nprobe = 0)
        @test_throws ArgumentError IndexIVFFlat(C, 0)
    end
end
