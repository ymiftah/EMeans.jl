using EMeans: AssignWorkspace, assign_block!, column_norms!, accumulate_block!

function brute_assign(C, X)
    labels = Vector{Int}(undef, size(X, 2))
    dists = Vector{Float64}(undef, size(X, 2))
    for i in axes(X, 2)
        best, arg = Inf, 0
        for j in axes(C, 2)
            dist = sum(abs2, Float64.(X[:, i]) .- Float64.(C[:, j]))
            if dist < best
                best, arg = dist, j
            end
        end
        labels[i], dists[i] = arg, best
    end
    return labels, dists
end

@testset "assign" begin
    rng = MersenneTwister(1)
    X = randn(rng, Float32, 7, 500)
    C = randn(rng, Float32, 7, 23)
    expected_labels, expected_dists = brute_assign(C, X)

    labels, dists = assign(C, X)
    @test labels == expected_labels
    @test dists ≈ expected_dists rtol = 1e-4
    @test eltype(dists) == Float32

    # Chunking changes neither labels nor distances.
    for chunk_size in (1, 7, 500, 10_000)
        chunked_labels, chunked_dists = assign(C, X; chunk_size)
        @test chunked_labels == labels
        @test chunked_dists ≈ dists
    end

    # Centroid blocks smaller than k give the same answer.
    ws = AssignWorkspace{Float32}(7, 23, 64; centroid_block=5)
    cnorm = column_norms!(Vector{Float32}(undef, 23), C)
    ws.rows[:, 1:50] .= X[:, 1:50]
    assign_block!(ws, 50, C, cnorm)
    @test ws.labels[1:50] == expected_labels[1:50]

    # Equal distances go to the lowest label.
    D = hcat(C[:, 3], C, C[:, 3])
    tied_labels, _ = assign(D, D)
    @test tied_labels[1] == 1
    @test tied_labels[4] == 1
    @test tied_labels[end] == 1

    # Runner-up: the second-nearest centroid and its distance.
    ws = AssignWorkspace{Float32}(7, 23, 500; centroid_block=5)
    ws.rows .= X
    assign_block!(ws, 500, C, cnorm; second=true)
    @test ws.labels == expected_labels
    for i in 1:500
        all_dists = [sum(abs2, Float64.(X[:, i]) .- C[:, j]) for j in 1:23]
        order = sortperm(all_dists)
        @test ws.second_labels[i] == order[2]
        @test ws.second_distances[i] ≈ all_dists[order[2]] rtol = 1e-3
        @test ws.second_distances[i] >= ws.distances[i]
    end
    # Among equal distances the runner-up is the higher label.
    ws.rows[:, 1:25] .= D
    dnorm = column_norms!(Vector{Float32}(undef, 25), D)
    wd = AssignWorkspace{Float32}(7, 25, 25)
    wd.rows .= D
    assign_block!(wd, 25, D, dnorm; second=true)
    @test (wd.labels[1], wd.second_labels[1]) == (1, 4)
    @test wd.second_distances[1] == wd.distances[1] == 0
    # A single centroid has no runner-up.
    w1 = AssignWorkspace{Float32}(7, 1, 10)
    w1.rows .= X[:, 1:10]
    assign_block!(w1, 10, C[:, 1:1], cnorm[1:1]; second=true)
    @test all(==(1), w1.labels)
    @test all(==(0), w1.second_labels)
    @test all(isinf, w1.second_distances)

    # Element types: Float64 stays, everything else is computed in Float32.
    @test eltype(assign(Float64.(C), Float64.(X))[2]) == Float64
    @test eltype(assign(C, round.(Int, 10 .* X))[2]) == Float32
    @test assign(Float64.(C), Float64.(X))[1] == expected_labels

    # A distance is never negative, even for a point on a centroid.
    @test all(>=(0), assign(C, C)[2])

    @test_throws DimensionMismatch assign(C, randn(Float32, 6, 10))
    bad = copy(X)
    bad[2, 17] = NaN32
    @test_throws ArgumentError assign(C, bad)
end

@testset "accumulate_block!" begin
    rng = MersenneTwister(2)
    d, k, m = 12, 9, 20_000          # large enough to take the parallel path
    rows = randn(rng, Float32, d, m)
    labels = rand(rng, 1:k, m)
    centers = randn(rng, Float32, d, k)
    unit = randn(rng, Float32, d, k)
    sums, counts, axis_sums = zeros(Float32, d, k), zeros(Float32, k), zeros(Float32, d, k)
    accumulate_block!(sums, counts, axis_sums, rows, labels, centers, unit)

    expected_sums, expected_axis = zeros(d, k), zeros(d, k)
    for i in 1:m
        a = labels[i]
        expected_sums[:, a] .+= rows[:, i]
        y = Float64.(rows[:, i]) .- centers[:, a]
        expected_axis[:, a] .+= sum(y .* unit[:, a]) .* y
    end
    @test counts == [count(==(j), labels) for j in 1:k]
    @test sums ≈ expected_sums rtol = 1e-4
    @test axis_sums ≈ expected_axis rtol = 1e-3

    # Removal costs: the margins d2 − d1, summed per cluster; a non-finite
    # margin (no runner-up) counts as zero.
    d1 = rand(rng, Float32, m)
    d2 = d1 .+ rand(rng, Float32, m)
    d2[1:10] .= Inf32
    removal = zeros(Float32, k)
    fill!(sums, 0)
    fill!(counts, 0)
    accumulate_block!(
        sums, counts, nothing, rows, labels, centers, nothing, removal, d1, d2
    )
    expected_removal = zeros(k)
    for i in 11:m
        expected_removal[labels[i]] += Float64(d2[i]) - d1[i]
    end
    @test removal ≈ expected_removal rtol = 1e-3
    @test sums ≈ expected_sums rtol = 1e-4

    # Without axis statistics, and accumulating in Float64.
    wide_sums, wide_counts = zeros(Float64, d, k), zeros(Float64, k)
    accumulate_block!(wide_sums, wide_counts, nothing, rows, labels, centers, nothing)
    @test wide_sums ≈ expected_sums
    @test wide_counts == counts
end
