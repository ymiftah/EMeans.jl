# Nearest-centroid assignment and the per-batch statistics, against brute force.
using EMeans: AssignWorkspace, assign_block!, column_norms!, accumulate_block!
using EMeans: load_points!, rows_energy, group_labels!

@testset "assign" begin
    rng = MersenneTwister(1)
    X = randn(rng, Float32, 7, 500)
    C = randn(rng, Float32, 7, 23)
    D = all_distances(C, X)
    order = [sortperm(D[:, i]) for i in 1:500]
    nearest = first.(order)

    @testset "nearest centroid" begin
        labels, dists = assign(C, X)
        @test labels == nearest
        @test dists isa Vector{Float32}
        @test dists ≈ [D[nearest[i], i] for i in 1:500] rtol = 1.0e-4
        # The chunk size changes memory use, not the result.
        chunked_labels, chunked_dists = assign(C, X; chunk_size = 7)
        @test chunked_labels == labels && chunked_dists ≈ dists
        # Float64 stays; every other element type is computed in Float32.
        wide_labels, wide_dists = assign(Float64.(C), Float64.(X))
        @test wide_labels == nearest && wide_dists isa Vector{Float64}
        @test assign(C, round.(Int, 10 .* X))[2] isa Vector{Float32}
        # A point on a centroid is at a distance that is never negative.
        @test all(>=(0), assign(C, C)[2])
    end

    @testset "near tie and selected distance" begin
        # test_fractional_near_tie_selected_distance: dyadic inputs, so the
        # expanded form ‖c‖² − 2⟨x, c⟩ + ‖x‖² is exact.
        centers = Float32[0 1]
        query = Float32[0.5 + 2.0f0^-12 0.5 - 2.0f0^-12 0.5]
        labels, dists = assign(centers, query; chunk_size = 1)
        @test labels == [2, 1, 1]                   # an exact tie goes to the lowest label
        @test dists ≈ vec(minimum(all_distances(centers, query); dims = 1)) atol = 1.0e-7
    end

    @testset "runner-up" begin
        # Centroid blocks smaller than k, as for very large k.
        ws = AssignWorkspace{Float32}(7, 23, 500; centroid_block = 5)
        cnorm = column_norms!(Vector{Float32}(undef, 23), C)
        ws.rows .= X
        assign_block!(ws, 500, C, cnorm; second = true)
        @test ws.labels == nearest
        @test ws.second_labels == getindex.(order, 2)
        @test ws.second_distances ≈ [D[order[i][2], i] for i in 1:500] rtol = 1.0e-3
        # Three centroids at the same distance: the nearest is the lowest
        # label and the runner-up the next one.
        triplets = hcat(C[:, 3], C, C[:, 3])
        wt = AssignWorkspace{Float32}(7, 25, 1)
        wt.rows .= C[:, 3]
        norms = column_norms!(zeros(Float32, 25), triplets)
        assign_block!(wt, 1, triplets, norms; second = true)
        @test (wt.labels[1], wt.second_labels[1]) == (1, 4)
        # A single centroid has no runner-up.
        w1 = AssignWorkspace{Float32}(7, 1, 10)
        w1.rows .= X[:, 1:10]
        assign_block!(w1, 10, C[:, 1:1], cnorm[1:1]; second = true)
        @test all(iszero, w1.second_labels) && all(isinf, w1.second_distances)
        # Single-block fast path matches the blocked path identically across
        # (second, raw) combinations and ties.
        ws_single = AssignWorkspace{Float32}(7, 23, 500)
        ws_blocked = AssignWorkspace{Float32}(7, 23, 500; centroid_block = 5)
        ws_single.rows .= X
        ws_blocked.rows .= X
        for second in (false, true), raw in (false, true)
            assign_block!(ws_single, 500, C, cnorm; second, raw)
            assign_block!(ws_blocked, 500, C, cnorm; second, raw)
            @test ws_single.labels == ws_blocked.labels
            @test ws_single.distances == ws_blocked.distances
            if second
                @test ws_single.second_labels == ws_blocked.second_labels
                @test ws_single.second_distances == ws_blocked.second_distances
            end
        end
    end

    @testset "invalid arguments" begin
        @test_throws DimensionMismatch assign(C, randn(Float32, 6, 10))
        @test_throws ArgumentError assign(C, X; chunk_size = 0)
        @test_throws ArgumentError assign(C, X; centroid_block = 0)
        # A point with a NaN has no nearest centroid; nor has one with an
        # infinite value, whose distance is not a number.
        for value in (NaN32, Inf32)
            bad = copy(X)
            bad[2, 17] = value
            @test_throws ArgumentError assign(C, bad)
        end
    end

    @testset "workspace checks and row energy" begin
        cn = column_norms!(zeros(Float32, 23), C)
        ws = AssignWorkspace{Float32}(7, 23, 100)
        load_points!(ws, X, 1:500, 1, 100)
        energy = [sum(abs2, Float64.(X[:, i])) for i in 1:100]
        # Before any energy was computed, and after a scoring without it, the
        # energy is computed afresh from the points.
        @test rows_energy(ws, 100) ≈ sum(energy)
        assign_block!(ws, 100, C, cn; energy = true)
        @test ws.row_energy[1:100] == energy
        @test rows_energy(ws, 100) == sum(energy)
        @test rows_energy(ws, 60) ≈ sum(energy[1:60])        # other points: afresh
        load_points!(ws, X, 1:500, 101, 100)                   # new points
        @test rows_energy(ws, 100) ≈ sum(sum(abs2, Float64.(X[:, i])) for i in 101:200)
        # The selection writes without bounds checks: the sizes are checked first.
        @test_throws BoundsError assign_block!(ws, 101, C, cn)       # by the default rows
        @test_throws ArgumentError assign_block!(ws, 101, C, cn; rows = X[:, 1:101])
        @test_throws DimensionMismatch assign_block!(ws, 100, C, cn[1:22])
        minimal = AssignWorkspace{Float32}(7, 23, 100; minimal = true)
        rows = X[:, 1:100]
        assign_block!(minimal, 100, C, cn; rows)
        @test minimal.labels[1:100] == nearest[1:100]
        @test_throws ArgumentError assign_block!(minimal, 100, C, cn; rows, second = true)
        @test_throws ArgumentError assign_block!(minimal, 100, C, cn; rows, energy = true)
    end
end

@testset "accumulate_block!" begin
    rng = MersenneTwister(2)
    d, k, m = 12, 9, 20_000          # large enough to take the threaded path
    rows = randn(rng, Float32, d, m)
    labels = rand(rng, 1:k, m)
    centers = randn(rng, Float32, d, k)
    unit = randn(rng, Float32, d, k)
    # Margins d2 − d1 for the removal costs; a point without runner-up counts as zero.
    d1 = rand(rng, Float32, m)
    d2 = d1 .+ rand(rng, Float32, m)
    d2[1:10] .= Inf32

    expected_sums, expected_axis, expected_removal = zeros(d, k), zeros(d, k), zeros(k)
    for i in 1:m
        a = labels[i]
        expected_sums[:, a] .+= rows[:, i]
        y = Float64.(rows[:, i]) .- centers[:, a]
        expected_axis[:, a] .+= sum(y .* unit[:, a]) .* y
        i > 10 && (expected_removal[a] += Float64(d2[i]) - d1[i])
    end

    sums, counts, axis_sums = zeros(Float32, d, k), zeros(Float32, k), zeros(Float32, d, k)
    removal = zeros(Float32, k)
    accumulate_block!(sums, counts, axis_sums, rows, labels, centers, unit, removal, d1, d2)
    @test counts == [count(==(j), labels) for j in 1:k]
    @test sums ≈ expected_sums rtol = 1.0e-4
    @test axis_sums ≈ expected_axis rtol = 1.0e-3
    @test removal ≈ expected_removal rtol = 1.0e-3

    # Sums and counts alone, accumulated in Float64 as for very large batches.
    wide_sums, wide_counts = zeros(Float64, d, k), zeros(Float64, k)
    accumulate_block!(wide_sums, wide_counts, nothing, rows, labels, centers, nothing)
    @test wide_sums ≈ expected_sums && wide_counts == counts

    # The grouping indexes its buffers without bounds checks: sizes are checked.
    @test_throws ArgumentError group_labels!(zeros(Int, m - 1), zeros(Int, k + 1), labels, k)
    @test_throws ArgumentError group_labels!(zeros(Int, m), zeros(Int, k), labels, k)
end
