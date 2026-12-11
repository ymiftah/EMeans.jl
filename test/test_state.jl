using EMeans: choose_mass_splits, choose_cost_splits, apply_splits!, revive_unused!
using EMeans: INIT_USAGE

"One Lloyd iteration: each centroid becomes the mean of its points."
function lloyd_step(C, X)
    labels, _ = assign(C, X)
    out = Float64.(C)
    for j in axes(C, 2)
        members = findall(==(j), labels)
        isempty(members) ||
            (out[:, j] .= vec(sum(Float64.(X[:, members]); dims=2)) ./ length(members))
    end
    return out, labels
end

@testset "EMA update" begin
    rng = MersenneTwister(3)
    d, k, n = 5, 4, 64
    X = randn(rng, Float64, d, n)
    C0 = X[:, 1:k]
    st = EmeansState(d, k, n; batch_size=32, alpha0=0.5, revival=:none, eltype=Float64)
    begin!(st, C0)
    @test st.usage == fill(INIT_USAGE, k)

    batch = X[:, 1:32]
    stats = accumulate!(st, batch)
    labels, dists = assign(C0, batch)
    @test stats.labels == labels
    @test stats.n == 32
    @test stats.objective ≈ sum(dists)
    update!(st, stats)

    # Closed form of the first update, at step 0 where alpha == alpha0.
    alpha = scheduled_alpha(st.recipe, 0)
    @test alpha == 0.5
    for j in 1:k
        members = findall(==(j), labels)
        count = length(members)
        if count == 0
            @test st.centers[:, j] == C0[:, j]
            @test st.usage[j] ≈ (1 - alpha) * INIT_USAGE
        else
            mass = (1 - alpha) * INIT_USAGE + alpha * count
            mean_j = vec(sum(batch[:, members]; dims=2)) ./ count
            @test st.usage[j] ≈ mass
            @test st.centers[:, j] ≈
                C0[:, j] .+ (alpha * count / mass) .* (mean_j .- C0[:, j])
        end
    end
    @test st.step == 1
    @test st.epoch_points == 32
end

@testset "one full batch with alpha 1 is a Lloyd iteration" begin
    rng = MersenneTwister(4)
    for T in (Float32, Float64)
        X = randn(rng, T, 6, 300)
        C0 = X[:, 1:10]
        C0[:, 10] .= 100                      # a centroid that receives nothing
        r = emeans(X, 10; init=C0, batch_size=300, alpha0=1, nepochs=1, revival=:none)
        expected, labels = lloyd_step(C0, X)
        @test r.centers ≈ expected
        @test r.centers[:, 10] == C0[:, 10]   # an empty cluster keeps its position
        @test assignments(r) == labels
        @test eltype(r.centers) == T
    end
end

@testset "lifecycle errors" begin
    X = randn(MersenneTwister(5), Float32, 3, 40)
    st = EmeansState(3, 4, 40; batch_size=16, nepochs=1, revival=:none)
    @test_throws ArgumentError accumulate!(st, X[:, 1:16])       # before begin!
    @test_throws DimensionMismatch begin!(st, X[:, 1:5])
    begin!(st, X[:, 1:4])
    @test_throws ArgumentError begin!(st, X[:, 1:4])
    @test_throws DimensionMismatch accumulate!(st, randn(Float32, 2, 16))
    @test_throws ArgumentError accumulate!(st, X[:, 1:17])       # more than a batch
    partial = accumulate!(st, X[:, 1:10])
    @test_throws ArgumentError update!(st, partial)              # incomplete batch
    @test_throws ArgumentError end_epoch!(st)
    update!(st, accumulate!(st, X[:, 11:16]))                    # a batch in two pieces
    @test st.step == 1
    step!(st, X[:, 17:32])
    @test_throws ArgumentError finalize!(st)                     # pass not finished
    @test length(step!(st, X[:, 33:40])) == 8                    # the remainder
    @test_throws ArgumentError accumulate!(st, X[:, 1:1])        # pass complete
    stat = end_epoch!(st)
    @test stat.objective > 0
    @test stat.imbalance >= 1
    @test_throws ArgumentError end_epoch!(st)
    C = finalize!(st)
    @test finalize!(st) === C                                    # repeatable
    @test_throws ArgumentError accumulate!(st, X[:, 1:16])

    @test_throws ArgumentError EmeansState(3, 4, 40; revival=:sometimes)
    @test_throws ArgumentError EmeansState(3, 4, 40; revival=-1)
    @test_throws ArgumentError EmeansState(3, 4, 40; eltype=Float16)
    @test_throws ArgumentError EmeansState(3, 4, 40; chunk_size=0)
end

@testset "mass-based revival" begin
    @testset "choice of donors and targets" begin
        rng = MersenneTwister(6)
        usage = Float32[10, 0.01, 20, 0.02, 30, 0]
        donors, targets = choose_mass_splits(usage, 0.1, rng)   # limit is 1.0005
        @test targets == [2, 4, 6]
        @test sort(donors) == [1, 3, 5]
        # More unused clusters than donors: only as many splits as donors.
        donors, targets = choose_mass_splits(Float32[100, 0, 0, 0], 0.1, rng)
        @test donors == [1]
        @test targets == [2]
        @test choose_mass_splits(Float32[1, 1, 1], 0.1, rng) == (Int[], Int[])
        @test choose_mass_splits(Float32[0, 0, 0], 0.1, rng) == (Int[], Int[])
        # Heavier donors are drawn more often.
        hits = zeros(Int, 3)
        for _ in 1:2000
            donor, _ = choose_mass_splits(Float32[1, 9, 90, 0], 0.01, rng)
            hits[only(donor)] += 1
        end
        @test hits[1] < hits[2] < hits[3]
        @test hits[3] / 2000 ≈ 0.9 atol = 0.03
    end

    @testset "split geometry" begin
        st = EmeansState(3, 3, 100; revival=0.1, eltype=Float64, rng=MersenneTwister(7))
        begin!(st, [1.0 5.0 9.0; 2.0 6.0 9.0; 3.0 7.0 9.0])
        st.usage .= [8.0, 4.0, 0.0]
        st.axis_stats[:, 1] .= [0.0, 3.0, 4.0]        # ‖U‖ = 5 at axis_scale 1
        st.cluster_axes[:, 1] .= [0.0, 0.6, 0.8]
        @test apply_splits!(st, [1], [3]) == 1
        spread = sqrt(2 * (5 / 8) / π)
        @test st.centers[:, 1] ≈ [1.0, 2.0, 3.0] .- spread .* [0.0, 0.6, 0.8]
        @test st.centers[:, 3] ≈ [1.0, 2.0, 3.0] .+ spread .* [0.0, 0.6, 0.8]
        @test st.centers[:, 2] == [5.0, 6.0, 7.0]
        @test st.usage == [4.0, 4.0, 4.0]
        @test st.axis_stats[:, 1] == st.axis_stats[:, 3] == [0.0, 1.5, 2.0]
        @test st.cluster_axes[:, 3] == st.cluster_axes[:, 1]
        @test st.nsplits == 1

        # Without axis information the copies would coincide: one ulp apart.
        st.axis_stats[:, 2] .= 0
        apply_splits!(st, [2], [1])
        @test st.centers[2:3, 1] == st.centers[2:3, 2]
        @test st.centers[1, 1] == nextfloat(st.centers[1, 2])
    end

    @testset "a dead cluster is revived during training" begin
        rng = MersenneTwister(8)
        X = randn(rng, Float32, 4, 4000)
        init = hcat(X[:, 1:7], fill(1.0f3, 4))        # the last centroid gets nothing
        dead = emeans(X, 8; init, revival=:none, rng=MersenneTwister(0))
        @test dead.nsplits == 0
        @test minimum(counts(dead)) == 0
        @test dead.centers[:, 8] == fill(1.0f3, 4)
        alive = emeans(X, 8; init, revival=0.1, rng=MersenneTwister(0))
        @test alive.nsplits >= 1
        @test minimum(counts(alive)) > 0
        @test sum(stat.nsplits for stat in alive.stats) == alive.nsplits
    end
end

@testset "cost-based revival" begin
    @testset "choice of donors and targets" begin
        #          1     2     3     4     5     6
        removal = [10.0, 0.5, 12.0, 0.0, 11.0, 1.0]     # median 5.5, limit 1.65
        usage = ones(6)
        axis = [3.0, 9.0, 1.0, 9.0, 2.0, 9.0]
        donors, targets = choose_cost_splits(removal, usage, axis)
        # Candidates cheapest first: 4 (R = 0), 2, 6. Donors longest axis first:
        # 1, 5, 3. Gains (2/π)‖U‖: 1.91, 1.27, 0.64.
        # 4 always moves; 2 moves since 1.27 > 0.5; 6 stays since 0.64 < 1.0.
        @test targets == [4, 2]
        @test donors == [1, 5]

        # Pairing stops at the first pair that does not pay, even if a later
        # one would.
        donors, targets = choose_cost_splits(removal, usage, [0.5, 9.0, 0.1, 9.0, 0.2, 9.0])
        @test (donors, targets) == ([1], [4])
        # A candidate with R ≤ 0 moves whatever the gain.
        donors, targets = choose_cost_splits([0.0, 5.0, 6.0], ones(3), zeros(3))
        @test (donors, targets) == ([2], [1])
        # Equal removal costs keep index order; so do equal axis norms.
        donors, targets = choose_cost_splits([0.0, 0.0, 5.0, 6.0, 7.0], ones(5), ones(5))
        @test (donors, targets) == ([3, 4], [1, 2])
        # A cluster without mass cannot be a donor.
        donors, targets = choose_cost_splits(
            [0.0, 5.0, 6.0], [1.0, 0.0, 1.0], [0.0, 9.0, 1.0]
        )
        @test (donors, targets) == ([3], [1])
        # Nothing to do: no candidate, or every cluster is one (the first check).
        @test choose_cost_splits([5.0, 6.0, 7.0], ones(3), ones(3)) == (Int[], Int[])
        @test choose_cost_splits(zeros(4), ones(4), ones(4)) == (Int[], Int[])
    end

    @testset "state" begin
        @test EmeansState(3, 4, 40).revival === :cost
        @test EmeansState(3, 1, 40).revival === :none      # needs a runner-up
        @test EmeansState(3, 4, 40; revival=0.1).revival === :mass
        @test EmeansState(3, 4, 40; revival=0).revival === :none
        @test EmeansState(3, 4, 40; revival=:none).removal === nothing
        @test EmeansState(3, 4, 40; revival=0.1).removal === nothing
    end

    @testset "removal cost follows its EMA" begin
        rng = MersenneTwister(20)
        X = randn(rng, Float64, 4, 200)
        st = EmeansState(4, 5, 200; batch_size=50, alpha0=0.4, eltype=Float64)
        begin!(st, X[:, 1:5])
        expected = zeros(5)
        for b in 0:1
            batch = X[:, (50b + 1):(50b + 50)]
            C = copy(st.centers)
            alpha = scheduled_alpha(st.recipe, st.step)
            margins = zeros(5)
            for i in 1:50
                dists = sort([sum(abs2, batch[:, i] .- C[:, j]) for j in 1:5])
                label = assign(C, batch[:, i:i])[1][1]
                margins[label] += dists[2] - dists[1]
            end
            expected .= (1 - alpha) .* expected .+ alpha .* margins
            step!(st, batch)
            @test st.removal ≈ expected rtol = 1e-8
        end
        @test all(iszero, st.batch_removal)
    end

    @testset "a split halves the removal cost and restarts the closing sums" begin
        st = EmeansState(2, 3, 12; batch_size=12, nepochs=1, eltype=Float64)
        begin!(st, [0.0 5.0 9.0; 0.0 5.0 9.0])
        st.usage .= [8.0, 4.0, 1.0]
        st.removal .= [6.0, 3.0, 0.0]
        st.pass_sums .= 1
        st.pass_counts .= [5.0, 6.0, 7.0]
        apply_splits!(st, [1], [3])
        @test st.removal == [3.0, 3.0, 3.0]
        @test st.pass_counts == [0.0, 6.0, 0.0]          # this is the last pass
        @test st.pass_sums == [0.0 1.0 0.0; 0.0 1.0 0.0]
    end

    @testset "a dead cluster is revived during training" begin
        rng = MersenneTwister(21)
        X = randn(rng, Float32, 4, 4000)
        init = hcat(X[:, 1:7], fill(1.0f3, 4))        # the last centroid gets nothing
        r = emeans(X, 8; init, rng=MersenneTwister(0))
        @test r.nsplits >= 1
        @test r.centers[:, 8] != fill(1.0f3, 4)
        labels, _ = assign(r, X)
        @test all(j -> count(==(j), labels) > 0, 1:8)
        # Two identical starting centroids are told apart as well.
        twins = hcat(X[:, 1:7], X[:, 1])
        r = emeans(X, 8; init=twins, rng=MersenneTwister(0))
        labels, _ = assign(r, X)
        @test all(j -> count(==(j), labels) > 0, 1:8)
    end

    @testset "quality" begin
        # Well-separated groups and a random start: several groups begin with
        # no centroid, and only revival can move one there.
        rng = MersenneTwister(22)
        centres = 8 .* randn(rng, Float32, 8, 40)
        X = repeat(centres; inner=(1, 250)) .+ randn(rng, Float32, 8, 10_000)
        cost(r) = sum(Float64, assign(r, X)[2])
        for seed in 1:4
            stuck = emeans(X, 40; revival=:none, rng=MersenneTwister(seed))
            moved = emeans(X, 40; revival=:cost, rng=MersenneTwister(seed))
            @test moved.nsplits >= 1
            @test cost(moved) < 0.6 * cost(stuck)
            # Points behind the closing means never exceed the points of the pass.
            @test sum(counts(moved)) <= 10_000
        end
    end
end
