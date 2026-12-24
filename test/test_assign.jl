# Nearest-centroid assignment and the per-batch statistics, against brute force.
using EMeans: AssignWorkspace, assign_block!, column_norms!, accumulate_block!
using EMeans: load_points!, rows_energy, group_labels!
using LinearAlgebra: BLAS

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
        # The centroid block size changes memory use, not the result.
        blocked_labels, blocked_dists = assign(C, X; centroid_block = 5)
        @test blocked_labels == labels && blocked_dists ≈ dists
        both_labels, both_dists = assign(C, X; chunk_size = 7, centroid_block = 5)
        @test both_labels == labels && both_dists ≈ dists
        # Float64 stays; every other element type is computed in Float32.
        wide_labels, wide_dists = assign(Float64.(C), Float64.(X))
        @test wide_labels == nearest && wide_dists isa Vector{Float64}
        @test assign(C, round.(Int, 10 .* X))[2] isa Vector{Float32}
        # A point on a centroid is at a distance that is never negative.
        @test all(>=(0), assign(C, C)[2])
        # Empty queries return typed empty outputs.
        @test assign(C, zeros(Float32, 7, 0)) == (Int[], Float32[])
        @test assign(C, zeros(Float32, 7, 0); spherical = true) == (Int[], Float32[])
    end

    @testset "near tie and selected distance" begin
        # test_fractional_near_tie_selected_distance: dyadic inputs, so the
        # expanded form ‖c‖² − 2⟨x, c⟩ + ‖x‖² is exact.
        centers = Float32[0 1]
        query = Float32[0.5 + 2.0f0^-12 0.5 - 2.0f0^-12 0.5]
        for centroid_block in (4096, 1)
            labels, dists = assign(centers, query; chunk_size = 1, centroid_block)
            @test labels == [2, 1, 1]               # an exact tie goes to the lowest label
            @test dists ≈ vec(minimum(all_distances(centers, query); dims = 1)) atol = 1.0e-7
        end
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
        @test rows_energy(ws, 0) === 0.0
        @test rows_energy(ws, 100) ≈ sum(energy)
        assign_block!(ws, 100, C, cn; energy = true)
        @test ws.row_energy[1:100] == energy
        @test rows_energy(ws, 100) == sum(energy)
        @test rows_energy(ws, 0) === 0.0
        @test rows_energy(ws, 60) ≈ sum(energy[1:60])        # other points: afresh
        assign_block!(ws, 100, C, cn)                       # without energy: clears
        @test ws.energy_points == 0
        @test rows_energy(ws, 100) ≈ sum(energy)
        # Shifted or external rows with energy=true must not poison ws.row_energy.
        assign_block!(ws, 50, C, cn; energy = true, rows = view(ws.rows, :, 21:70))
        @test ws.energy_points == 0
        @test rows_energy(ws, 50) ≈ sum(energy[1:50])
        assign_block!(ws, 100, C, cn; energy = true, rows = X[:, 101:200])
        @test ws.energy_points == 0
        @test rows_energy(ws, 100) ≈ sum(energy)
        assign_block!(ws, 100, C, cn; energy = true, rows = ws.rows)
        @test ws.energy_points == 100
        @test rows_energy(ws, 100) == sum(energy)
        load_points!(ws, X, 1:500, 101, 100)                   # new points
        @test ws.energy_points == 0
        @test rows_energy(ws, 100) ≈ sum(sum(abs2, Float64.(X[:, i])) for i in 101:200)
        # The selection writes without bounds checks: the sizes are checked first.
        @test_throws BoundsError assign_block!(ws, 101, C, cn)       # by the default rows
        @test_throws ArgumentError assign_block!(ws, 101, C, cn; rows = X[:, 1:101])
        @test_throws ArgumentError assign_block!(ws, -1, C, cn; rows = X[:, 1:0])
        @test_throws ArgumentError assign_block!(ws, 10, zeros(Float32, 7, 0), Float32[])
        @test_throws DimensionMismatch assign_block!(ws, 100, C, cn[1:22])
        minimal = AssignWorkspace{Float32}(7, 23, 100; minimal = true)
        rows = X[:, 1:100]
        assign_block!(minimal, 100, C, cn; rows)
        @test minimal.labels[1:100] == nearest[1:100]
        @test_throws ArgumentError assign_block!(minimal, 100, C, cn; rows, second = true)
        @test_throws ArgumentError assign_block!(minimal, 100, C, cn; rows, energy = true)
    end

    @testset "tasks with serial BLAS and threaded BLAS agree" begin
        # Several tiles of points and of centroids, dyadic data so that every
        # score is exact, and many ties.
        rng = MersenneTwister(4)
        for (n, k) in ((1, 1), (15, 700), (513, 256), (4100, 301))
            points, centers = Float32.(rand(rng, -3:3, 6, n)), Float32.(rand(rng, -3:3, 6, k))
            norms = column_norms!(zeros(Float32, k), centers)
            distances = Float32.(all_distances(centers, points))
            order = [partialsortperm(distances[:, i], 1:min(k, 2)) for i in 1:n]
            for second in (false, true), block in (EMeans.CENTROID_BLOCK, 100)
                ws = AssignWorkspace{Float32}(6, k, n; centroid_block = block)
                ws.rows .= points
                runs = (
                    () -> EMeans.assign_threaded_blas!(
                        ws, n, centers, norms, ws.rows, second, false, false
                    ),
                    (
                        () -> EMeans.assign_tiled!(
                            ws, n, centers, norms, ws.rows, second, false, false, tile, ntasks
                        ) for (tile, ntasks) in ((512, 1), (512, min(3, cld(n, 512))), (16, min(7, cld(n, 16))))
                    )...,
                )
                for run in runs
                    fill!(ws.labels, -1)
                    fill!(ws.second_labels, -1)
                    run()
                    @test ws.labels == first.(order)
                    @test ws.distances == [distances[order[i][1], i] for i in 1:n]
                    if second && k > 1
                        @test ws.second_labels == last.(order)
                        @test ws.second_distances == [distances[order[i][2], i] for i in 1:n]
                    end
                end
            end
        end
        # The parts of the buffer that the tasks use never exceed it.
        for m in (0:70..., 511:514..., 2047:2050..., 100_000), k in (1, 3, 300, 10^6)
            tile, ntasks = EMeans.tiling(m, 64, k)
            @test ntasks <= Threads.nthreads() && tile % 16 == 0 && 16 <= tile <= EMeans.TILE_POINTS
            @test ntasks == 0 || ntasks == max(cld(m, tile), 1) || ntasks * tile <= m
        end
    end

    @testset "BLAS threads are given back" begin
        threads = BLAS.get_num_threads()
        try
            BLAS.set_num_threads(2)
            inside = EMeans.with_serial_blas() do
                nested = EMeans.with_serial_blas(BLAS.get_num_threads)
                return (nested, BLAS.get_num_threads())
            end
            @test inside == (1, 1)
            @test BLAS.get_num_threads() == 2
            @test_throws ErrorException EMeans.with_serial_blas(() -> error("stop"))
            @test BLAS.get_num_threads() == 2
            # Several callers at once, each with the right answer.
            results = fetch.([Threads.@spawn(assign(C, X)) for _ in 1:20])
            @test all(==(first(results)), results) && first(results)[1] == nearest
            @test BLAS.get_num_threads() == 2 && EMeans.SERIAL_BLAS.users == 0
        finally
            BLAS.set_num_threads(threads)
        end
    end

    @testset "tile boundaries and edge counts" begin
        for T in (Float32, Float64)
            XT = T.(X)
            CT = T.(C)
            cnT = column_norms!(zeros(T, 23), CT)
            for m in (0, 1, 63, 64, 65, 250), cb in (1, 5, 23)
                ws = AssignWorkspace{T}(7, 23, max(m, 1); centroid_block = cb)
                ws_ref = AssignWorkspace{T}(7, 23, max(m, 1))
                m > 0 && load_points!(ws, XT, 1:500, 1, m)
                m > 0 && load_points!(ws_ref, XT, 1:500, 1, m)
                for second in (false, true), raw in (false, true), energy in (false, true)
                    assign_block!(ws, m, CT, cnT; second, raw, energy)
                    assign_block!(ws_ref, m, CT, cnT; second, raw, energy)
                    @test ws.labels[1:m] == ws_ref.labels[1:m]
                    @test ws.distances[1:m] == ws_ref.distances[1:m]
                    if second
                        @test ws.second_labels[1:m] == ws_ref.second_labels[1:m]
                        @test ws.second_distances[1:m] == ws_ref.second_distances[1:m]
                    end
                    if energy
                        @test ws.energy_points == m
                        @test ws.row_energy[1:m] == ws_ref.row_energy[1:m]
                    end
                end
            end
        end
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

    # The grouping and accumulation index buffers without bounds checks: sizes are checked.
    @test_throws DimensionMismatch accumulate_block!(
        zeros(Float64, d, k - 1), counts, nothing, rows, labels, centers, nothing
    )
    @test_throws DimensionMismatch accumulate_block!(
        wide_sums, wide_counts, nothing, rows[:, 1:(m - 1)], labels, centers, nothing
    )
    @test_throws DimensionMismatch accumulate_block!(
        sums, counts, zeros(Float32, d, k - 1), rows, labels, centers, unit
    )
    @test_throws DimensionMismatch accumulate_block!(
        sums, counts, nothing, rows, labels, centers, nothing, removal, d1[1:(m - 1)], d2
    )
    @test_throws ArgumentError group_labels!(zeros(Int, m - 1), zeros(Int, k + 1), labels, k)
    @test_throws ArgumentError group_labels!(zeros(Int, m), zeros(Int, k), labels, k)
    @test_throws ArgumentError group_labels!(zeros(Int, m), zeros(Int, 0), labels, -1)

    # Skewed, empty, and out-of-range labels on the parallel path.
    patterns = (
        ones(Int, m),
        fill(k, m),
        rand(rng, (2, 5, 7), m),
        fill(0, m),
        [isodd(i) ? 0 : (i % 5 == 0 ? k + 1 : (i % 3 == 0 ? 1 : k)) for i in 1:m],
    )
    for pat in patterns
        s, c = zeros(Float64, d, k), zeros(Float64, k)
        accumulate_block!(s, c, nothing, rows, pat, centers, nothing)
        exp_c = [Float64(count(==(j), pat)) for j in 1:k]
        exp_s = zeros(Float64, d, k)
        for i in 1:m
            1 <= pat[i] <= k && (exp_s[:, pat[i]] .+= rows[:, i])
        end
        @test c == exp_c
        @test s ≈ exp_s
    end
end
