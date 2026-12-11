# The KernelAbstractions.jl path against the threaded host path. JLArrays is a
# CPU stand-in for a GPU array type: it runs kernels through its own backend
# and rejects element-by-element indexing, as a GPU array does. The Python
# reference has no counterpart: its GPU code is a separate PyTorch class.
using JLArrays: JLArray, JLBackend
using KernelAbstractions: KernelAbstractions
using EMeans: KernelWorkspace, load_points!, accumulate_loaded!

@testset "backends" begin
    rng = MersenneTwister(40)
    X = blobs(rng, 8, 30, 200)
    n = size(X, 2)

    @testset "assign" begin
        C = randn(rng, Float32, 8, 37)
        labels, dists = assign(C, X)
        # Kernels on the CPU, on a device, and host centroids for device data.
        for (centers, data, kwargs) in (
            (C, X, (; kernels=true)),
            (JLArray(C), JLArray(X), (; chunk_size=999)),
            (C, JLArray(X), (;)),
        )
            l, d = assign(centers, data; kwargs...)
            @test Array(l) == labels && Array(d) ≈ dists
        end
        device_labels, device_dists = assign(JLArray(C), JLArray(X))
        @test device_labels isa JLArray{Int} && device_dists isa JLArray{Float32}
        @test assign(JLArray(Float64.(C)), JLArray(Float64.(X)))[2] isa JLArray{Float64}
        # Ties go to the lowest label on the kernel path as well.
        twins = hcat(C[:, 3], C, C[:, 3])
        @test Array(assign(JLArray(twins), JLArray(twins))[1])[[1, 4, end]] == [1, 1, 1]
        bad = copy(X)
        bad[2, 17] = NaN32
        @test_throws ArgumentError assign(JLArray(C), JLArray(bad))
        @test_throws ArgumentError assign(JLArray(C), JLArray(X); chunk_size=0)
    end

    @testset "runner-up and batch statistics" begin
        d, k, m = 8, 11, 500
        C = randn(rng, Float32, d, k)
        unit = randn(rng, Float32, d, k)
        host = EMeans.AssignWorkspace{Float32}(d, k, m)
        device = KernelWorkspace{Float32}(JLBackend(), d, k, m)
        load_points!(host, X, 1:n, 101, m)
        load_points!(device, JLArray(X), 1:n, 101, m)
        @test Array(device.rows) == host.rows
        cnorm = EMeans.column_norms!(zeros(Float32, k), C)
        EMeans.assign_block!(host, m, C, cnorm; second=true)
        EMeans.assign_block!(device, m, JLArray(C), JLArray(cnorm); second=true)
        @test (Array(device.labels), Array(device.second_labels)) ==
            (host.labels, host.second_labels)
        @test Array(device.distances) ≈ host.distances
        @test Array(device.second_distances) ≈ host.second_distances
        # Three centroids at the same distance: the lowest label, then the next.
        triplets = JLArray(hcat(C[:, 3], C, C[:, 3]))
        tied = KernelWorkspace{Float32}(JLBackend(), d, k + 2, 1)
        copyto!(tied.rows, JLArray(C[:, 3:3]))
        norms = EMeans.column_norms!(JLArray(zeros(Float32, k + 2)), triplets)
        EMeans.assign_block!(tied, 1, triplets, norms; second=true)
        @test (Array(tied.labels), Array(tied.second_labels)) == ([1], [4])

        sums, counts = zeros(Float32, d, k), zeros(Float32, k)
        axis_sums, removal = zeros(Float32, d, k), zeros(Float32, k)
        accumulate_loaded!(host, m, sums, counts, axis_sums, C, unit, removal)
        on_device = map(JLArray ∘ zero, (sums, counts, axis_sums, removal))
        accumulate_loaded!(
            device, m, on_device[1:3]..., JLArray(C), JLArray(unit), on_device[4]
        )
        dsums, dcounts, daxis, dremoval = Array.(on_device)
        @test dcounts == counts && dsums ≈ sums
        @test daxis ≈ axis_sums rtol = 1e-4
        @test dremoval ≈ removal rtol = 1e-4
    end

    @testset "emeans: $revival revival, $nepochs passes, $T" for (revival, nepochs, T) in (
        (:cost, 1, Float32),        # every revival is in the last pass: handover
        (:cost, 2.5, Float64),
        (0.1, 2.5, Float32),
        (:none, 1, Float32),
    )
        data = T.(X)
        run(points; kwargs...) =
            emeans(points, 30; revival, nepochs, rng=MersenneTwister(3), kwargs...)
        host, device = run(data), run(JLArray(data))
        @test device.centers isa JLArray{T}
        @test device.assignments isa Vector{Int}
        @test (revival === :none) == (host.nsplits == 0)
        # The kernels on the CPU as well, in Float32. A Float64 model keeps
        # its precision through the kernels.
        others = T === Float32 ? (device, run(data; kernels=true)) : (device,)
        rtol = T === Float32 ? 1e-4 : 1e-10
        for other in others
            @test assignments(other) == assignments(host)
            @test (counts(other), other.nsplits) == (counts(host), host.nsplits)
            @test isapprox(Array(other.centers), host.centers; rtol)
            @test isapprox(other.objective, host.objective; rtol)
        end
        if revival === :cost && nepochs == 1
            @test sum(counts(device)) == n
            @test is_mean_of_members(device.centers, data, assignments(device))
        end
    end

    @testset "options on a device" begin
        Xd = JLArray(X)
        seeds = collect(1:200:n)
        run(data; kwargs...) =
            emeans(data, 30; nepochs=2, rng=MersenneTwister(5), kwargs...)
        by_index = run(Xd; init=seeds)
        # Initial centroids given as a host matrix are moved to the device.
        @test Array(by_index.centers) == Array(run(Xd; init=X[:, seeds]).centers)
        unlabelled = run(Xd; init=seeds, capture_assignments=false)
        @test unlabelled.assignments === nothing &&
            unlabelled.objective == by_index.objective
        @test Array(run(view(Xd, :, 1:n); init=seeds).centers) == Array(by_index.centers)
        subset = run(Xd; max_points_per_centroid=50)
        @test assignments(subset) == assignments(run(X; max_points_per_centroid=50))
        @test assign(by_index, Xd)[1] isa JLArray{Int}
        km = KmeansResult(by_index, Xd)
        @test km.centers isa Matrix{Float32}
        @test km.totalcost ≈ sum(Float64, assign(by_index, X)[2]) rtol = 1e-2
        bad = copy(X)
        bad[1, 1] = NaN32
        @test_throws ArgumentError emeans(JLArray(bad), 30; init=collect(2:31))
    end

    @testset "caller-driven loop on a device" begin
        # Shuffled once: the loop below feeds the points in storage order.
        X = X[:, randperm(MersenneTwister(8), n)]
        st = EmeansState(8, 30, n; backend=JLBackend(), rng=MersenneTwister(7))
        host = EmeansState(8, 30, n; rng=MersenneTwister(7))
        begin!(st, X[:, 1:30])                       # host initial centroids are moved
        begin!(host, X[:, 1:30])
        @test_throws ArgumentError accumulate!(st, X[:, 1:10])      # batch on the host
        @test_throws ArgumentError accumulate!(host, JLArray(X[:, 1:10]))
        batch_size = st.recipe.batch_size
        same_labels = true
        for rows in st.recipe.epoch_rows
            for first in 1:batch_size:rows
                columns = first:min(first + batch_size - 1, rows)
                same_labels &=
                    step!(st, JLArray(X[:, columns])) == step!(host, X[:, columns])
            end
            end_epoch!(st)
            end_epoch!(host)
        end
        @test same_labels
        @test finalize!(st) isa JLArray{Float32}
        @test Array(finalize!(st)) ≈ finalize!(host) rtol = 1e-4
        @test st.nsplits == host.nsplits
    end
end
