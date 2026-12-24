# The KernelAbstractions.jl path against the threaded host path, on the device
# described by `DEVICE` (a named tuple, set by the includer): `array` moves a
# host array to the device, `type` is the device array type, `backend` its
# KernelAbstractions backend, and `float64` tells whether it computes in
# Float64. test/runtests.jl uses JLArrays, a CPU stand-in for a GPU array
# type: it runs kernels through its own backend and rejects element-by-element
# indexing, as a GPU array does; test/metal/runtests.jl uses Metal. The Python
# reference has no counterpart: its GPU code is a separate PyTorch class.
using KernelAbstractions: KernelAbstractions
using EMeans: KernelWorkspace, load_points!, accumulate_loaded!

@testset "backends on $(DEVICE.name)" begin
    DeviceArray = DEVICE.type
    rng = MersenneTwister(40)
    X = blobs(rng, 8, 30, 200)
    n = size(X, 2)

    @testset "assign" begin
        C = randn(rng, Float32, 8, 37)
        labels, dists = assign(C, X)
        # Kernels on the CPU, on a device, and host centroids for device data.
        for (centers, data, kwargs) in (
                (C, X, (; kernels = true)),
                (DEVICE.array(C), DEVICE.array(X), (; chunk_size = 999)),
                (DEVICE.array(C), DEVICE.array(X), (; chunk_size = 999, centroid_block = 7)),
                (C, DEVICE.array(X), (;)),
            )
            l, d = assign(centers, data; kwargs...)
            @test Array(l) == labels && Array(d) ≈ dists
        end
        device_labels, device_dists = assign(DEVICE.array(C), DEVICE.array(X))
        @test device_labels isa DeviceArray{Int} && device_dists isa DeviceArray{Float32}
        DEVICE.float64 &&
            @test assign(DEVICE.array(Float64.(C)), DEVICE.array(Float64.(X)))[2] isa
            DeviceArray{Float64}
        # Ties go to the lowest label on the kernel path as well, including across k-tiles.
        twins = hcat(C[:, 3], C, C[:, 3])
        @test Array(assign(DEVICE.array(twins), DEVICE.array(twins))[1])[[1, 4, end]] ==
            [1, 1, 1]
        @test Array(
            assign(DEVICE.array(twins), DEVICE.array(twins); centroid_block = 5)[1]
        )[[1, 4, end]] == [1, 1, 1]
        bad = copy(X)
        bad[2, 17] = NaN32
        @test_throws ArgumentError assign(DEVICE.array(C), DEVICE.array(bad))
        @test_throws ArgumentError assign(DEVICE.array(C), DEVICE.array(X); chunk_size = 0)
        @test_throws ArgumentError assign(
            DEVICE.array(C), DEVICE.array(X); centroid_block = 0
        )
        # Empty query matrix on device returns typed empty device arrays.
        el, ed = assign(DEVICE.array(C), DEVICE.array(zeros(Float32, 8, 0)))
        @test el isa DeviceArray{Int} && ed isa DeviceArray{Float32}
        @test isempty(el) && isempty(ed)
    end

    @testset "runner-up and batch statistics" begin
        d, k, m = 8, 11, 500
        C = randn(rng, Float32, d, k)
        unit = randn(rng, Float32, d, k)
        host = EMeans.AssignWorkspace{Float32}(d, k, m)
        device = KernelWorkspace{Float32}(DEVICE.backend, d, k, m)
        load_points!(host, X, 1:n, 101, m)
        load_points!(device, DEVICE.array(X), 1:n, 101, m)
        @test Array(device.rows) == host.rows
        cnorm = EMeans.column_norms!(zeros(Float32, k), C)
        EMeans.assign_block!(host, m, C, cnorm; second = true)
        EMeans.assign_block!(device, m, DEVICE.array(C), DEVICE.array(cnorm); second = true)
        @test (Array(device.labels)[1:m], Array(device.second_labels)) ==
            (host.labels, host.second_labels)
        @test Array(device.distances) ≈ host.distances
        @test Array(device.second_distances) ≈ host.second_distances
        # Tiled k-blocking matches single-tile for both Euclidean and raw (spherical) with second = true.
        tiled = KernelWorkspace{Float32}(DEVICE.backend, d, k, m; centroid_block = 4)
        load_points!(tiled, DEVICE.array(X), 1:n, 101, m)
        for raw in (false, true)
            EMeans.assign_block!(host, m, C, cnorm; second = true, raw)
            EMeans.assign_block!(
                tiled, m, DEVICE.array(C), DEVICE.array(cnorm); second = true, raw
            )
            @test (Array(tiled.labels)[1:m], Array(tiled.second_labels)) ==
                (host.labels, host.second_labels)
            @test Array(tiled.distances) ≈ host.distances
            @test Array(tiled.second_distances) ≈ host.second_distances
        end
        # Restore Euclidean state on host for accumulate_loaded! below.
        EMeans.assign_block!(host, m, C, cnorm; second = true)
        # Three centroids at the same distance: the lowest label, then the next.
        triplets = DEVICE.array(hcat(C[:, 3], C, C[:, 3]))
        tied = KernelWorkspace{Float32}(DEVICE.backend, d, k + 2, 1)
        copyto!(tied.rows, DEVICE.array(C[:, 3:3]))
        norms = EMeans.column_norms!(DEVICE.array(zeros(Float32, k + 2)), triplets)
        EMeans.assign_block!(tied, 1, triplets, norms; second = true)
        @test (Array(tied.labels)[1:1], Array(tied.second_labels)) == ([1], [4])

        sums, counts = zeros(Float32, d, k), zeros(Float32, k)
        axis_sums, removal = zeros(Float32, d, k), zeros(Float32, k)
        accumulate_loaded!(host, m, sums, counts, axis_sums, C, unit, removal)
        on_device = map(DEVICE.array ∘ zero, (sums, counts, axis_sums, removal))
        accumulate_loaded!(
            device, m, on_device[1:3]..., DEVICE.array(C), DEVICE.array(unit), on_device[4]
        )
        dsums, dcounts, daxis, dremoval = Array.(on_device)
        @test dcounts == counts && dsums ≈ sums
        @test daxis ≈ axis_sums rtol = 1.0e-4
        @test dremoval ≈ removal rtol = 1.0e-4
    end

    cases = (
        (:cost, 1, Float32),        # every revival is in the last pass: handover
        (:cost, 2.5, Float64),
        (0.1, 2.5, Float32),
        (:none, 1, Float32),
    )
    @testset "emeans: $revival revival, $nepochs passes, $T" for (revival, nepochs, T) in
        filter(
            c -> DEVICE.float64 || c[3] === Float32, cases
        )
        data = T.(X)
        run(points; kwargs...) =
            emeans(points, 30; revival, nepochs, rng = MersenneTwister(3), kwargs...)
        host, device = run(data), run(DEVICE.array(data))
        @test device.centers isa DeviceArray{T}
        @test device.assignments isa Vector{Int}
        @test (revival === :none) == (host.nsplits == 0)
        # The kernels on the CPU as well, in Float32. A Float64 model keeps
        # its precision through the kernels.
        others = T === Float32 ? (device, run(data; kernels = true)) : (device,)
        rtol = T === Float32 ? 1.0e-4 : 1.0e-10
        for other in others
            @test other.assignments == host.assignments
            @test (other.counts, other.nsplits) == (host.counts, host.nsplits)
            @test isapprox(Array(other.centers), host.centers; rtol)
            @test isapprox(other.objective, host.objective; rtol)
        end
        if revival === :cost && nepochs == 1
            @test sum(device.counts) == n
            @test is_mean_of_members(device.centers, data, device.assignments)
        end
    end

    @testset "revivals do not depend on the scale of the data" begin
        # A power of two changes no rounding, so nothing but the exponents may
        # change. The squared norm of the axis statistics leaves the range of
        # Float32 at these scales, though the distances do not.
        seeds = collect(1:30)       # points of one blob: most must be revived
        run(points; kwargs...) = emeans(
            points, 30; nepochs = 2, batch_size = 64, init = seeds,
            rng = MersenneTwister(6), kwargs...
        )
        paths = (run, points -> run(points; kernels = true), points -> run(DEVICE.array(points)))
        for path in paths
            expected = path(X)
            @test expected.nsplits > 0
            for scale in (2.0f0^40, 2.0f0^-40)
                r = path(scale .* X)
                @test r.nsplits == expected.nsplits
                @test r.assignments == expected.assignments
                @test Array(r.centers) ≈ scale .* Array(expected.centers) rtol = 1.0e-4
            end
        end
    end

    @testset "options on a device" begin
        Xd = DEVICE.array(X)
        seeds = collect(1:200:n)
        run(data; kwargs...) =
            emeans(data, 30; nepochs = 2, rng = MersenneTwister(5), kwargs...)
        by_index = run(Xd; init = seeds)
        # Initial centroids given as a host matrix are moved to the device.
        @test Array(by_index.centers) == Array(run(Xd; init = X[:, seeds]).centers)
        unlabelled = run(Xd; init = seeds, capture_assignments = false)
        @test unlabelled.assignments === nothing &&
            unlabelled.objective == by_index.objective
        @test Array(run(view(Xd, :, 1:n); init = seeds).centers) == Array(by_index.centers)
        subset = run(Xd; max_points_per_centroid = 50)
        host_subset = run(X; max_points_per_centroid = 50)
        # Across 25 Float32 revivals, a 1-ULP GEMM rounding difference between
        # cuBLAS and OpenBLAS can permute tied cluster IDs; compare the trained
        # mask, sorted counts, and objective.
        @test iszero.(subset.assignments) == iszero.(host_subset.assignments)
        @test sort(subset.counts) == sort(host_subset.counts)
        @test subset.objective ≈ host_subset.objective rtol = 1.0e-4
        @test assign(by_index, Xd)[1] isa DeviceArray{Int}
        bad = copy(X)
        bad[1, 1] = NaN32
        @test_throws ArgumentError emeans(DEVICE.array(bad), 30; init = collect(2:31))
    end

    @testset "caller-driven loop on a device" begin
        # Shuffled once: the loop below feeds the points in storage order.
        X = X[:, randperm(MersenneTwister(8), n)]
        st = EmeansState(8, 30, n; backend = DEVICE.backend, rng = MersenneTwister(7))
        host = EmeansState(8, 30, n; rng = MersenneTwister(7))
        start_training!(st, X[:, 1:30])                       # host initial centroids are moved
        start_training!(host, X[:, 1:30])
        @test_throws ArgumentError assign_batch_and_accumulate_statistics!(st, X[:, 1:10])      # batch on the host
        @test_throws ArgumentError assign_batch_and_accumulate_statistics!(host, DEVICE.array(X[:, 1:10]))
        batch_size = st.recipe.batch_size
        same_labels = true
        for rows in st.recipe.epoch_rows
            for first in 1:batch_size:rows
                columns = first:min(first + batch_size - 1, rows)
                same_labels &=
                    train_on_batch!(st, DEVICE.array(X[:, columns])) == train_on_batch!(host, X[:, columns])
            end
            finish_pass!(st)
            finish_pass!(host)
        end
        @test same_labels
        @test finish_training!(st) isa DeviceArray{Float32}
        @test Array(finish_training!(st)) ≈ finish_training!(host) rtol = 1.0e-4
        @test st.progress.nsplits == host.progress.nsplits
    end

    @testset "accumulate against the host, axes=$axes removal=$removal" for (
            axes, removal,
        ) in Iterators.product(
            (false, true), (false, true)
        )
        # A block shorter than the buffer, clusters 16:20 without points, two
        # calls into sums that start away from zero, and margins that are not
        # finite: one point with a single centroid to choose from.
        d, k, chunk, len = 6, 20, 300, 217
        rows = randn(rng, Float32, d, len)
        labels = rand(rng, 1:15, len)
        labels[1:3] .= (15, 1, 15)
        distances, second = rand(rng, Float32, len), rand(rng, Float32, len) .+ 1
        second[[5, 6]] .= (Inf32, NaN32)
        C, unit = randn(rng, Float32, d, k), randn(rng, Float32, d, k)
        host = EMeans.AssignWorkspace{Float32}(d, k, chunk)
        device = KernelWorkspace{Float32}(DEVICE.backend, d, k, chunk)
        for (ws, move) in ((host, identity), (device, DEVICE.array))
            load_points!(ws, move(rows), 1:len, 1, len)
            EMeans.set_labels!(ws, labels, len)
            copyto!(ws.distances, 1, move(distances), 1, len)
            copyto!(ws.second_distances, 1, move(second), 1, len)
        end
        start() = (
            ones(Float32, d, k),
            fill(2.0f0, k),
            axes ? fill(0.5f0, d, k) : nothing,
            removal ? fill(0.25f0, k) : nothing,
        )
        on_host = start()
        on_device = map(x -> x === nothing ? nothing : DEVICE.array(x), start())
        for _ in 1:2
            accumulate_loaded!(host, len, on_host[1:3]..., C, unit, on_host[4])
            accumulate_loaded!(
                device,
                len,
                on_device[1:3]...,
                DEVICE.array(C),
                DEVICE.array(unit),
                on_device[4],
            )
        end
        @test Array(on_device[2]) == on_host[2]
        @test on_host[2][16:20] == fill(2.0f0, 5)
        @test Array(on_device[1]) ≈ on_host[1] rtol = 1.0e-5
        axes && @test Array(on_device[3]) ≈ on_host[3] rtol = 1.0e-4 atol = 1.0e-5
        removal && @test Array(on_device[4]) ≈ on_host[4] rtol = 1.0e-5
        @test (on_device[3] === nothing) == !axes
    end

    @testset "balanced and spherical on the device" begin
        rng = MersenneTwister(60)
        n, k = 6000, 16
        B = randn(rng, Float32, 6, n) .* ifelse.(rand(rng, 1, n) .< 0.6, 0.4f0, 2.0f0)
        host = emeans_balanced(B, k; nepochs = 6, rng = MersenneTwister(1))
        device = emeans_balanced(DEVICE.array(B), k; nepochs = 6, rng = MersenneTwister(1))
        @test device.centers isa DeviceArray{Float32}
        @test mean(device.assignments .== host.assignments) > 0.98
        @test Array(device.centers) ≈ host.centers rtol = 1.0e-2
        @test device.bias ≈ host.bias rtol = 1.0e-2 atol = 1.0e-2

        init = collect(1:200:n)[1:k]
        kwargs = (; init, spherical = true, nepochs = 2, rng = MersenneTwister(2))
        host = emeans(B, k; kwargs...)
        kwargs = (; init, spherical = true, nepochs = 2, rng = MersenneTwister(2))
        device = emeans(DEVICE.array(B), k; kwargs...)
        @test device.assignments == host.assignments
        @test Array(device.centers) ≈ host.centers rtol = 1.0e-4
        @test device.objective ≈ host.objective rtol = 1.0e-4
        sim, hsim = assign(device, DEVICE.array(B)), assign(host, B)
        @test Array(sim[1]) == hsim[1]
        @test Array(sim[2]) ≈ hsim[2] rtol = 1.0e-4
        # Full training with GPU k-tiling (centroid_block < k) on both spherical and Euclidean :cost.
        tiled_sph = emeans(
            DEVICE.array(B), k; init, spherical = true, nepochs = 2, centroid_block = 5,
            rng = MersenneTwister(2),
        )
        @test tiled_sph.assignments == host.assignments
        @test Array(tiled_sph.centers) ≈ host.centers rtol = 1.0e-4
        host_euc = emeans(B, k; init, nepochs = 1, centroid_block = 5, rng = MersenneTwister(3))
        tiled_euc = emeans(
            DEVICE.array(B), k; init, nepochs = 1, centroid_block = 5, rng = MersenneTwister(3)
        )
        @test tiled_euc.assignments == host_euc.assignments
        @test Array(tiled_euc.centers) ≈ host_euc.centers rtol = 1.0e-4
    end

    @testset "IndexIVFFlat on the device" begin
        # Cover all four dimension dispatch branches (d <= 32, <= 64, <= 128, > 128).
        for (seed, d) in ((70, 12), (71, 48), (72, 96), (73, 160))
            irng = MersenneTwister(seed)
            k, m, nlist = 32, 48, 4
            Ci = randn(irng, Float32, d, k)
            Xi = randn(irng, Float32, d, m)
            exact_l, exact_d = assign(Ci, Xi)
            idx = IndexIVFFlat(
                DEVICE.array(Ci), nlist; nprobe = nlist, rng = MersenneTwister(1)
            )
            dl, dd = assign(idx, DEVICE.array(Xi))
            @test dl isa DeviceArray{Int} && dd isa DeviceArray{Float32}
            @test Array(dl) == exact_l
            @test Array(dd) ≈ exact_d rtol = 1.0f-4
            l1, d1, l2, d2 = EMeans.search_2nn(idx, DEVICE.array(Xi))
            hidx = IndexIVFFlat(Array(idx.coarse_centers); nprobe = nlist)
            EMeans.add!(hidx, Ci)
            hl1, hd1, hl2, hd2 = EMeans.search_2nn(hidx, Xi)
            @test Array(l1) == hl1 && Array(l2) == hl2
            @test Array(d1) ≈ hd1 rtol = 1.0f-4
            @test Array(d2) ≈ hd2 rtol = 1.0f-4
        end

        # Few probes among many empty lists: the lists probed are the host's.
        irng = MersenneTwister(75)
        coarse, few = 2 .* randn(irng, Float32, 12, 60), randn(irng, Float32, 12, 40)
        queries = randn(irng, Float32, 12, 300)
        hidx, didx = IndexIVFFlat(coarse), IndexIVFFlat(DEVICE.array(coarse))
        EMeans.add!(hidx, few)
        EMeans.add!(didx, DEVICE.array(few))
        for nprobe in (1, 3)
            hl, _, hl2, _ = EMeans.search_2nn(hidx, queries; nprobe)
            dl, _, dl2, _ = EMeans.search_2nn(didx, DEVICE.array(queries); nprobe)
            @test all(>(0), hl)
            @test Array(dl) == hl && Array(dl2) == hl2
        end

        # Chunked search, non-contiguous view, rebuild via add!, and Float64.
        irng = MersenneTwister(74)
        d, k, m, nlist = 16, 128, 250, 8
        Ci = randn(irng, Float32, d, k)
        Xi = randn(irng, Float32, d, m)
        Xi_dev = DEVICE.array(Xi)
        idx = IndexIVFFlat(DEVICE.array(Ci), nlist; nprobe = nlist, rng = MersenneTwister(1))
        cl, cd = assign(idx, Xi_dev; chunk_size = 70)
        exact_l, exact_d = assign(Ci, Xi)
        @test Array(cl) == exact_l
        @test Array(cd) ≈ exact_d rtol = 1.0f-4
        vl, vd = assign(idx, view(Xi_dev, :, 1:2:m))
        @test Array(vl) == exact_l[1:2:m]
        @test Array(vd) ≈ exact_d[1:2:m] rtol = 1.0f-4
        Ci2 = randn(irng, Float32, d, k)
        EMeans.add!(idx, DEVICE.array(Ci2))
        rl, rd = assign(idx, Xi_dev)
        exact_l2, exact_d2 = assign(Ci2, Xi)
        @test Array(rl) == exact_l2
        @test Array(rd) ≈ exact_d2 rtol = 1.0f-4
        if DEVICE.float64
            idx64 = IndexIVFFlat(
                DEVICE.array(Float64.(Ci)), nlist; nprobe = nlist, rng = MersenneTwister(1)
            )
            l64, d64 = assign(idx64, DEVICE.array(Float64.(Xi)))
            @test l64 isa DeviceArray{Int} && d64 isa DeviceArray{Float64}
            @test Array(l64) == exact_l
            @test Array(d64) ≈ assign(Float64.(Ci), Float64.(Xi))[2] rtol = 1.0e-12
        end

        # Approximate search (nprobe < nlist) and nprobe monotonicity on device.
        aidx = IndexIVFFlat(DEVICE.array(Ci), nlist; nprobe = 2, rng = MersenneTwister(2))
        al, ad = assign(aidx, Xi_dev)
        @test mean(Array(al) .== exact_l) > 0.3
        @test all(Array(ad) .>= exact_d .- 1.0f-4)
        d1_mean = mean(Array(assign(aidx, Xi_dev; nprobe = 1)[2]))
        d2_mean = mean(Array(ad))
        dfull_mean = mean(Array(assign(aidx, Xi_dev; nprobe = nlist)[2]))
        @test d1_mean >= d2_mean - 1.0f-4
        @test d2_mean >= dfull_mean - 1.0f-4

        # Lowest-ID tie-breaking on device.
        twins = hcat(Ci[:, 5], Ci, Ci[:, 5])
        tidx = IndexIVFFlat(DEVICE.array(twins[:, 1:4]); nprobe = 4)
        EMeans.add!(tidx, DEVICE.array(twins))
        tl1, _, tl2, _ = EMeans.search_2nn(tidx, DEVICE.array(twins[:, 1:1]))
        @test (Array(tl1)[1], Array(tl2)[1]) == (1, 6)

        # Partially empty lists & 1-centroid probed set on device.
        coarse_two = Float32[0 100; 0 0]
        pidx = IndexIVFFlat(DEVICE.array(coarse_two); nprobe = 1)
        EMeans.add!(pidx, DEVICE.array(Float32[1; 0;;]))
        q1_l1, q1_d1, q1_l2, q1_d2 = EMeans.search_2nn(pidx, DEVICE.array(Float32[2; 0;;]))
        @test (Array(q1_l1)[1], Array(q1_l2)[1]) == (1, 0)
        @test Array(q1_d1)[1] ≈ 1.0f0 && isinf(Array(q1_d2)[1])
        # A query next to the empty list, with both lists probed.
        q2_l1, q2_d1, q2_l2, q2_d2 = EMeans.search_2nn(
            pidx, DEVICE.array(Float32[99; 0;;]); nprobe = 2
        )
        @test (Array(q2_l1)[1], Array(q2_l2)[1]) == (1, 0)
        @test Array(q2_d1)[1] ≈ 98.0f0^2 && isinf(Array(q2_d2)[1])

        # NaN query and empty query on device.
        Xnan = copy(Xi[:, 1:4])
        Xnan[3, 2] = NaN32
        nl, nd = assign(idx, DEVICE.array(Xnan))
        @test Array(nl)[2] == 0 && isinf(Array(nd)[2])
        @test Array(nl)[1] == exact_l2[1]
        el, ed = assign(idx, DEVICE.array(zeros(Float32, d, 0)))
        @test el isa DeviceArray{Int} && ed isa DeviceArray{Float32}
        @test isempty(el) && isempty(ed)

        # Backend mismatch throws ArgumentError.
        @test_throws ArgumentError assign(idx, Xi)
        hidx = IndexIVFFlat(Ci, nlist; nprobe = nlist, rng = MersenneTwister(1))
        @test_throws ArgumentError assign(hidx, Xi_dev)
    end
end
