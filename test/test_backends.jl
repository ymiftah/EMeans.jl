# The KernelAbstractions.jl path against the threaded host path. JLArrays is a
# CPU stand-in for a GPU array type: it runs kernels through its own backend
# and rejects element-by-element indexing, as a GPU array does.
using JLArrays: JLArray, JLBackend
using KernelAbstractions: KernelAbstractions
using EMeans: KernelWorkspace, load_points!, accumulate_loaded!

"Run `emeans` on the host path and on both kernel paths with the same seed."
function on_all_paths(X, k; seed=1, kwargs...)
    host = emeans(X, k; rng=MersenneTwister(seed), kwargs...)
    cpu_kernels = emeans(X, k; rng=MersenneTwister(seed), kernels=true, kwargs...)
    device = emeans(JLArray(X), k; rng=MersenneTwister(seed), kwargs...)
    return host, cpu_kernels, device
end

@testset "backends" begin
    rng = MersenneTwister(40)
    centres = 8 .* randn(rng, Float32, 8, 30)
    X = repeat(centres; inner=(1, 200)) .+ randn(rng, Float32, 8, 6000)
    n = size(X, 2)

    @testset "assign" begin
        C = randn(rng, Float32, 8, 37)
        labels, dists = assign(C, X)
        for (centers, data) in ((C, X), (JLArray(C), JLArray(X)), (C, JLArray(X)))
            kernels = !(data isa JLArray)
            for chunk_size in (nothing, 1, 999)
                l, d = assign(centers, data; chunk_size, kernels)
                @test Array(l) == labels
                @test Array(d) ≈ dists
            end
        end
        device_labels, device_dists = assign(JLArray(C), JLArray(X))
        @test device_labels isa JLArray{Int}
        @test device_dists isa JLArray{Float32}
        @test eltype(assign(JLArray(Float64.(C)), JLArray(Float64.(X)))[2]) == Float64
        # Ties go to the lowest label on the kernel path as well.
        D = hcat(C[:, 3], C, C[:, 3])
        @test Array(assign(JLArray(D), JLArray(D))[1])[[1, 4, end]] == [1, 1, 1]
        bad = copy(X)
        bad[2, 17] = NaN32
        @test_throws ArgumentError assign(JLArray(C), JLArray(bad))
        bad[2, 17] = Inf32
        @test_throws ArgumentError assign(C, bad; kernels=true)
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
        @test Array(device.labels) == host.labels
        @test Array(device.second_labels) == host.second_labels
        @test Array(device.distances) ≈ host.distances
        @test Array(device.second_distances) ≈ host.second_distances

        sums, counts = zeros(Float32, d, k), zeros(Float32, k)
        axis_sums, removal = zeros(Float32, d, k), zeros(Float32, k)
        accumulate_loaded!(host, m, sums, counts, axis_sums, C, unit, removal)
        jl(x) = JLArray(zero(x))
        dsums, dcounts, daxis, dremoval = jl(sums), jl(counts), jl(axis_sums), jl(removal)
        accumulate_loaded!(
            device, m, dsums, dcounts, daxis, JLArray(C), JLArray(unit), dremoval
        )
        @test Array(dcounts) == counts
        @test Array(dsums) ≈ sums
        @test Array(daxis) ≈ axis_sums rtol = 1e-4
        @test Array(dremoval) ≈ removal rtol = 1e-4
        # Without the optional statistics.
        dsums2, dcounts2 = jl(sums), jl(counts)
        accumulate_loaded!(
            device, m, dsums2, dcounts2, nothing, JLArray(C), nothing, nothing
        )
        @test Array(dsums2) ≈ sums
    end

    @testset "emeans: $revival revival, $nepochs passes, $T" for revival in
                                                                 (:cost, 0.1, :none),
        nepochs in (1, 2.5),
        T in (Float32, Float64)

        data = T.(X)
        host, cpu_kernels, device = on_all_paths(data, 30; revival, nepochs)
        @test device.centers isa JLArray{T}
        @test device.assignments isa Vector{Int}
        for other in (cpu_kernels, device)
            @test assignments(other) == assignments(host)
            @test counts(other) == counts(host)
            @test other.nsplits == host.nsplits
            @test Array(other.centers) ≈ host.centers rtol = 1e-4
            @test other.objective ≈ host.objective rtol = 1e-5
        end
    end

    @testset "last-pass revivals are repaired on a device" begin
        # One pass from a random start: every revival is in the last pass.
        host, _, device = on_all_paths(X, 30; nepochs=1, seed=3)
        @test device.stats[end].nsplits > 0
        labels = assignments(device)
        @test labels == assignments(host)
        @test sum(counts(device)) == n
        centers = Array(device.centers)
        for j in 1:30
            members = findall(==(j), labels)
            isempty(members) && continue
            @test centers[:, j] ≈ vec(sum(X[:, members]; dims=2)) ./ length(members) rtol =
                1e-3
        end
    end

    @testset "options on a device" begin
        Xd = JLArray(X)
        seeds = collect(1:200:n)
        by_index = emeans(Xd, 30; init=seeds, rng=MersenneTwister(5))
        by_matrix = emeans(Xd, 30; init=X[:, seeds], rng=MersenneTwister(5))  # host matrix
        @test Array(by_index.centers) == Array(by_matrix.centers)
        @test emeans(Xd, 30; capture_assignments=false).assignments === nothing
        @test emeans(view(Xd, :, 1:3000), 10) isa EmeansResult
        r = emeans(Xd, 30; rng=MersenneTwister(6))
        labels, dists = assign(r, Xd)
        @test labels isa JLArray
        km = KmeansResult(r, Xd)
        @test km.centers isa Matrix{Float32}
        @test km.totalcost ≈ sum(km.costs)
        bad = copy(X)
        bad[1, 1] = NaN32
        @test_throws ArgumentError emeans(JLArray(bad), 30; init=collect(2:31))
    end

    @testset "caller-driven loop on a device" begin
        # Shuffled once: the loop below feeds the points in storage order.
        X = X[:, randperm(MersenneTwister(8), n)]
        st = EmeansState(8, 30, n; backend=JLBackend(), rng=MersenneTwister(7))
        host = EmeansState(8, 30, n; rng=MersenneTwister(7))
        @test st.centers isa JLArray
        begin!(st, X[:, 1:30])                       # host initial centroids are moved
        begin!(host, X[:, 1:30])
        @test_throws ArgumentError accumulate!(st, X[:, 1:10])      # batch on the host
        @test_throws ArgumentError accumulate!(host, JLArray(X[:, 1:10]))
        batch_size = st.recipe.batch_size
        for rows in st.recipe.epoch_rows
            for first in 1:batch_size:rows
                columns = first:min(first + batch_size - 1, rows)
                device_labels = step!(st, JLArray(X[:, columns]))
                @test device_labels == step!(host, X[:, columns])
            end
            end_epoch!(st)
            end_epoch!(host)
        end
        @test Array(finalize!(st)) ≈ finalize!(host) rtol = 1e-4
        @test st.nsplits == host.nsplits
        @test KernelAbstractions.get_backend(finalize!(st)) == JLBackend()
    end
end
