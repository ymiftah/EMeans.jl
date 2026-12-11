using EMeans:
    balanced_revival_plan,
    balanced_schedule,
    band_step!,
    cap_first_pass!,
    cap_round_evict!,
    cap_rows,
    cosine_scale,
    multiplicative_split,
    split_epochs
using JLArrays: JLArray
using KernelAbstractions: KernelAbstractions
using Statistics: mean, std

@testset "balanced" begin
    @testset "recipe" begin
        @test split_epochs(25) == (15, 10)
        @test split_epochs(1) == (1, 0)
        @test split_epochs(2) == (1, 1)
        @test split_epochs(5) == (3, 2)
        @test split_epochs(10, 0) == (10, 0)
        @test_throws ArgumentError split_epochs(0)
        @test_throws ArgumentError split_epochs(4, 4)
        @test_throws ArgumentError split_epochs(4, -1)

        @test cosine_scale(0, 10) == 1
        @test cosine_scale(5, 10) ≈ 0.5
        @test cosine_scale(10, 10) ≈ 0 atol = 1e-12
        @test cosine_scale(99, 10) ≈ 0 atol = 1e-12
        @test cosine_scale(0, 0) == 1

        @test cap_rows(1024, 64, 2.0) == 32
        @test cap_rows(1000, 64, 2.0) == 32            # ceil(31.25)
        @test cap_rows(1024, 64, 2.0, 0.5) == 64
        @test cap_rows(1024, 64, 2.0, 0.5; anneal=false) == 32
        @test cap_rows(1024, 64, 2.0, 0.0) > 1024       # the cap is lifted
        @test cap_rows(10, 1000, 1.0) == 1

        r = BalancedRecipe(10_000, 8, 50; batch_size=768)
        @test (r.nepochs, r.train_epochs, r.polish_epochs) == (25, 15, 10)
        @test r.steps_per_pass == 13
        @test r.pass_rows == 13 * 768
        @test (r.train_steps, r.polish_steps, r.total_steps) == (195, 130, 325)
        @test r.batch_law === nothing
        @test r.alpha0 == Recipe(10_000, 8, 50; nepochs=15, batch_size=768).alpha0
        @test r.polish_u == 0.02
        @test BalancedRecipe(100, 2, 4; u=0.5).polish_u == 0.02
        @test BalancedRecipe(100, 2, 4; u=0.5, polish_u_cap=nothing).polish_u == 0.5
        @test BalancedRecipe(100, 2, 4; u=0.001).polish_u == 0.001
        # The laws are taken at the training passes, with the quality law.
        auto = BalancedRecipe(200_000, 64, 500; batch_law=:auto)
        @test auto.batch_law === :quality
        @test auto.batch_size ==
            Recipe(200_000, 64, 500; nepochs=15, batch_law=:quality).batch_size
        @test BalancedRecipe(200_000, 64, 500; batch_law=:throughput).batch_size ==
            Recipe(200_000, 64, 500; nepochs=15, batch_law=:throughput).batch_size

        training, scale, alpha = balanced_schedule(r, 0)
        @test training && scale == 1 && alpha == r.alpha0
        training, scale, alpha = balanced_schedule(r, 194)
        @test training && 0 < scale < 1e-3 && alpha ≈ r.alpha0 * scale
        training, scale, alpha = balanced_schedule(r, 195)
        @test !training && scale == 1 && alpha == 0     # the polish restarts
        @test balanced_schedule(r, 324)[2] < 1e-3
        floor = BalancedRecipe(10_000, 8, 50; batch_size=768, alpha_min_factor=0.1)
        @test balanced_schedule(floor, 194)[3] ≈ 0.1 * floor.alpha0 rtol = 1e-2

        for bad in (
            (; lower_factor=0),
            (; lower_factor=1.5),
            (; upper_factor=0.9),
            (; upper_factor=Inf),
            (; cap_phase=:never),
            (; donor_rule=:random),
            (; u=-1),
            (; alpha_min_factor=1),
            (; unused_threshold=-0.1),
            (; inplace_quantile=1.5),
            (; cap_factor=0.5),
            (; cap_rounds=-1),
            (; batch_law=:fast),
            (; batch_size=0),
            (; alpha0=0),
            (; nepochs=0),
        )
            @test_throws ArgumentError BalancedRecipe(100, 2, 4; bad...)
        end
    end

    @testset "first pass of the cap" begin
        #        1    2    3    4    5    6    7
        codes = [1, 1, 1, 1, 2, 1, 3]
        second = [2, 3, 2, 3, 1, 2, 1]
        margin = Float32[0.5, 0.1, 0.9, 0.1, 1.0, 0.7, 0.2]
        moved = fill(true, 7)
        # Cluster 1 holds five points and keeps the two of largest margin.
        @test cap_first_pass!(codes, moved, margin, second, 2, 3) == 3
        @test codes == [2, 3, 1, 3, 2, 1, 3]
        @test moved == [true, true, false, true, false, false, false]
        # Equal margins: the earlier position stays.
        codes = [1, 1, 1]
        @test cap_first_pass!(codes, moved[1:3], Float32[1, 1, 1], [2, 2, 2], 1, 2) == 2
        @test codes == [1, 2, 2]
        # Nothing over the cap: nothing moves.
        codes = [1, 2, 1, 2]
        moved = fill(true, 4)
        @test cap_first_pass!(codes, moved, zeros(Float32, 4), [2, 1, 2, 1], 2, 2) == 0
        @test codes == [1, 2, 1, 2] && !any(moved)
    end

    @testset "repair round" begin
        #        1    2    3    4    5    6
        codes = [1, 1, 1, 1, 2, 3]
        arrived = [true, false, true, true, false, false]
        score = Float32[0.3, 9.0, 0.1, 0.2, 0.0, 0.0]
        full = falses(3)
        # Cluster 1 keeps its own point 2, then the arrival of lowest score.
        @test cap_round_evict!(full, codes, arrived, score, 2, 3) == [1, 4]
        @test full == [true, false, false]
        @test cap_round_evict!(full, codes, arrived, score, 4, 3) == Int[]
        @test full == [true, false, false]
        # A cluster exactly at the cap is full, and loses nothing.
        @test cap_round_evict!(full, [1, 2, 2, 3], falses(4), zeros(Float32, 4), 1, 3) ==
            [3]
        @test full == [true, true, true]
        # Arrivals with equal scores: the earlier position stays.
        @test cap_round_evict!(falses(2), [1, 1, 1], trues(3), ones(Float32, 3), 2, 2) ==
            [3]
    end

    @testset "bias step" begin
        lam, mu, bias = zeros(Float32, 4), zeros(Float32, 4), zeros(Float32, 4)
        band_step!(lam, mu, bias, [10, 10, 10, 10], 0.5)
        @test bias == zeros(Float32, 4)
        # Share 10: cluster 1 is twice too large, cluster 2 is empty.
        band_step!(lam, mu, bias, [20, 0, 10, 10], 0.5)
        @test lam ≈ Float32[0.5, 0, 0, 0]
        @test mu ≈ Float32[0, 0.5, 0, 0]
        @test bias ≈ Float32[-0.5, 0.5, 0, 0]
        # The multipliers do not go below zero.
        band_step!(lam, mu, bias, [0, 20, 10, 10], 2.0)
        @test lam ≈ Float32[0, 2, 0, 0]
        @test mu ≈ Float32[2, 0, 0, 0]
        @test bias ≈ Float32[2, -2, 0, 0]
        # Inside a wider band nothing moves; outside, the nearer edge counts.
        lam, mu, bias = zeros(Float32, 4), zeros(Float32, 4), zeros(Float32, 4)
        band_step!(lam, mu, bias, [14, 6, 10, 10], 1.0, 0.5, 2.0)
        @test bias == zeros(Float32, 4)
        band_step!(lam, mu, bias, [30, 0, 5, 5], 1.0, 0.5, 2.0)
        @test bias ≈ Float32[-0.5, 1, 0, 0]
    end

    @testset "revival plan" begin
        rng = MersenneTwister(1)
        usage = Float32[10, 10, 10, 10, 0.01, 0.02]
        bias = Float32[1, 2, 3, 4, 0, 5]
        @test balanced_revival_plan(
            Float32[1, 1, 1, 1], bias[1:4], 0.1, 0.5, :largest, rng
        ) === nothing
        # Live biases 1..4: the lower median is 2. Cluster 5 is below it and
        # is revived in place; cluster 6 is not and takes a split.
        plan = balanced_revival_plan(usage, bias, 0.1, 0.5, :largest, rng)
        @test plan.inplace == [5]
        @test plan.reference == 2
        @test plan.mean ≈ sum(usage) / 6
        @test plan.targets == [6]
        @test plan.donors == [1]                # largest mass, lowest index
        @test balanced_revival_plan(usage, bias, 0.1, 0.0, :largest, rng).reference == 1
        @test balanced_revival_plan(usage, bias, 0.1, 1.0, :largest, rng).reference == 4
        # Without in-place revival every dead cluster takes a split.
        plan = balanced_revival_plan(usage, bias, 0.1, nothing, :largest, rng)
        @test isempty(plan.inplace)
        @test plan.targets == [5, 6] && plan.donors == [1, 2]
        usage[3] = 30
        plan = balanced_revival_plan(usage, bias, 0.1, nothing, :largest, rng)
        @test plan.donors == [3, 1]
        # Proportional donors: distinct, never a target, mostly the heavy one.
        heavy = 0
        for _ in 1:200
            plan = balanced_revival_plan(usage, bias, 0.1, nothing, :proportional, rng)
            @test plan.targets == [5, 6]
            @test allunique(plan.donors) && all(in(1:4), plan.donors)
            heavy += 3 in plan.donors
        end
        @test 150 < heavy < 200
        # More dead clusters than donors.
        plan = balanced_revival_plan(
            Float32[100, 0, 0, 0], zeros(Float32, 4), 0.1, nothing, :proportional, rng
        )
        @test plan.donors == [1] && plan.targets == [2]

        donor, child = multiplicative_split(Float32[1 0; 2 -4; 3 8], 0.5)
        @test donor == Float32[0.5 0; 3 -6; 1.5 4]
        @test child == Float32[1.5 0; 1 -2; 4.5 12]
    end

    rng = MersenneTwister(60)
    # Dense in the middle and sparse around it: plain clustering gives
    # clusters of very different sizes.
    n = 12_000
    scale = ifelse.(rand(rng, n) .< 0.6, 0.4f0, 2.0f0)
    X = randn(rng, Float32, 6, n) .* reshape(scale, 1, n)
    k = 24

    @testset "emeans_balanced" begin
        r = emeans_balanced(X, k; rng=MersenneTwister(1))
        @test r isa BalancedEmeansResult{Float32}
        @test r isa EMeans.Clustering.ClusteringResult
        @test size(r.centers) == (6, k)
        @test length(r.bias) == k && eltype(r.bias) == Float32
        @test nclusters(r) == k
        @test length(r.stats) == 25 == length(r.objective)
        @test [s.phase for s in r.stats] == vcat(fill(:train, 15), fill(:polish, 10))
        @test all(s -> s.nsplits == 0 && s.ninplace == 0, r.stats[16:end])
        @test sum(s -> s.nsplits, r.stats) == r.nsplits
        @test sum(s -> s.ninplace, r.stats) == r.ninplace
        @test issorted([s.time for s in r.stats])
        labels = assignments(r)
        @test all(in(1:k), labels)
        @test counts(r) == [count(==(j), labels) for j in 1:k]
        @test sum(counts(r)) == n
        @test wcounts(r) == Float64.(counts(r))
        # Balanced: sizes within a few percent of n / k, unlike plain e-means.
        @test last(r.stats).imbalance < 1.002
        spread(c) = std(c) / mean(c)
        @test spread(counts(r)) < 0.05
        plain = emeans(X, k; rng=MersenneTwister(1))
        @test spread(counts(plain)) > 0.5
        # The biased routing of the training points is balanced as well.
        routed, dists = assign(r, X)
        routed_counts = [count(==(j), routed) for j in 1:k]
        @test spread(routed_counts) < 0.05
        @test dists ≈ [sum(abs2, X[:, i] .- r.centers[:, routed[i]]) for i in 1:n] rtol = 1e-3
        @test minimum(dists) >= 0
        # Nearest-centroid assignment ignores the bias.
        nearest, nearest_dists = assign(r, X; biased=false)
        @test (nearest, nearest_dists) == assign(r.centers, X)
        @test sum(nearest_dists) <= sum(dists)
        @test nearest != routed
        # A zero bias routes like nearest-centroid assignment.
        @test EMeans.assign_biased(r.centers, zero(r.bias), X)[1] == nearest
        # A constant bias changes nothing either.
        @test EMeans.assign_biased(r.centers, fill(3.0f0, k), X)[1] == nearest
        @test occursin("BalancedEmeansResult(24 clusters", sprint(show, r))

        # Same generator, same result.
        again = emeans_balanced(X, k; rng=MersenneTwister(1))
        @test again.centers == r.centers && again.bias == r.bias
        @test assignments(again) == labels
        @test emeans_balanced(X, k; rng=MersenneTwister(2)).centers != r.centers

        # The chunk size changes memory use, not the clustering.
        chunked = emeans_balanced(X, k; rng=MersenneTwister(1), chunk_size=100)
        @test mean(assignments(chunked) .== labels) > 0.98
        @test chunked.centers ≈ r.centers rtol = 1e-3

        # The last pass skips n mod B points, which are routed afterwards.
        @test r.recipe.pass_rows < n

        uncaptured = emeans_balanced(
            X, k; rng=MersenneTwister(1), capture_assignments=false
        )
        @test uncaptured.assignments === nothing
        @test_throws ArgumentError assignments(uncaptured)
        @test sum(counts(uncaptured)) == r.recipe.pass_rows
        @test uncaptured.centers == r.centers

        @test_throws ArgumentError emeans_balanced(X, 0)
        @test_throws ArgumentError emeans_balanced(X, n + 1)
        @test_throws ArgumentError emeans_balanced(X, k; display=:loud)
        @test_throws ArgumentError emeans_balanced(X, k; cap_factor=0.1)
        @test_throws MethodError emeans_balanced(X, k; spherical=true)
    end

    @testset "options" begin
        spread(c) = std(c) / mean(c)
        # Float64 data gives a Float64 model.
        r64 = emeans_balanced(Float64.(X), k; rng=MersenneTwister(1), nepochs=10)
        @test eltype(r64.centers) == Float64 == eltype(r64.bias)
        @test spread(counts(r64)) < 0.1
        # Initial centroids as a matrix or as indices.
        r = emeans_balanced(X, k; rng=MersenneTwister(1), init=X[:, 1:k], nepochs=10)
        @test spread(counts(r)) < 0.1
        @test emeans_balanced(
            X, k; rng=MersenneTwister(1), init=collect(1:k), nepochs=10
        ).centers == r.centers
        # No polish: every pass trains.
        r = emeans_balanced(X, k; rng=MersenneTwister(1), nepochs=6, polish_epochs=0)
        @test all(s -> s.phase === :train, r.stats)
        # Without balancing the sizes stay uneven.
        loose = emeans_balanced(X, k; rng=MersenneTwister(1), u=0, cap=false)
        @test loose.bias == zeros(Float32, k)
        @test loose.cap_stats.steps == 0
        @test spread(counts(loose)) > 0.5
        # The bias alone balances; the cap is a safeguard for the early steps.
        uncapped = emeans_balanced(X, k; rng=MersenneTwister(1), cap=false)
        @test uncapped.cap_stats.steps == 0
        @test spread(counts(uncapped)) < 0.1
        capped = emeans_balanced(X, k; rng=MersenneTwister(1))
        @test capped.cap_stats.steps > 0
        @test capped.cap_stats.moved > 0
        train_only = emeans_balanced(X, k; rng=MersenneTwister(1), cap_phase=:train)
        polish_only = emeans_balanced(X, k; rng=MersenneTwister(1), cap_phase=:polish)
        @test train_only.cap_stats.steps + polish_only.cap_stats.steps ==
            capped.cap_stats.steps
        # A wide band leaves room: sizes inside it, less even than the exact band.
        wide = emeans_balanced(
            X, k; rng=MersenneTwister(1), lower_factor=0.5, upper_factor=2
        )
        share = n / k
        @test minimum(counts(wide)) > 0.45 * share
        @test maximum(counts(wide)) < 2.2 * share
        @test spread(counts(wide)) > spread(counts(capped))
        @test last(wide.objective) < last(capped.objective)
        # Other revival settings run and balance.
        for kw in
            ((; donor_rule=:largest), (; inplace_quantile=nothing), (; unused_threshold=0))
            r = emeans_balanced(X, k; rng=MersenneTwister(1), kw...)
            @test spread(counts(r)) < 0.1
        end
        @test emeans_balanced(X, k; rng=MersenneTwister(1), unused_threshold=0).nsplits == 0
        # Training on a subset: the other points have no label.
        sub = emeans_balanced(X, k; rng=MersenneTwister(1), max_points_per_centroid=200)
        @test sub.recipe.n == 200k
        @test count(>(0), assignments(sub)) == 200k == sum(counts(sub))
        @test spread(counts(sub)) < 0.1
        # A single cluster, and as many clusters as points.
        one = emeans_balanced(X, 1; rng=MersenneTwister(1), nepochs=3)
        @test counts(one) == [n]
        @test vec(one.centers) ≈ vec(mean(X; dims=2)) atol = 0.2
        tiny = X[:, 1:40]
        all_k = emeans_balanced(tiny, 40; rng=MersenneTwister(1), nepochs=3)
        @test sum(counts(all_k)) == 40
        # Printing.
        text = mktemp() do _, io
            redirect_stdout(io) do
                emeans_balanced(X, k; rng=MersenneTwister(1), nepochs=3, display=:iter)
            end
            flush(io)
            seekstart(io)
            return read(io, String)
        end
        @test occursin("balanced e-means: $n points", text)
        @test occursin("pass 3 / 3 (polish", text)
        @test occursin("balanced e-means finished", text)
    end

    @testset "state" begin
        batch = 512
        st = BalancedEmeansState(
            6, k, n; batch_size=batch, nepochs=5, rng=MersenneTwister(3)
        )
        @test occursin("phase=:new", sprint(show, st))
        @test_throws ArgumentError step!(st, X[:, 1:batch])
        @test_throws DimensionMismatch begin!(st, X[:, 1:(k + 1)])
        begin!(st, X[:, 1:k])
        @test_throws ArgumentError begin!(st, X[:, 1:k])
        @test_throws ArgumentError step!(st, X[:, 1:(batch - 1)])
        @test_throws DimensionMismatch step!(st, X[1:5, 1:batch])
        @test_throws ArgumentError step!(st, JLArray(X[:, 1:batch]))
        @test_throws ArgumentError end_epoch!(st)
        @test_throws ArgumentError finalize!(st)
        recipe = st.recipe
        @test (recipe.train_epochs, recipe.polish_epochs) == (3, 2)
        shuffle = MersenneTwister(4)
        frozen = nothing
        for epoch in 1:5
            order = randperm(shuffle, n)
            for s in 1:(recipe.steps_per_pass)
                index = order[((s - 1) * batch + 1):(s * batch)]
                before = st.cap_stats.left_over
                step = st.step
                labels = step!(st, X[:, index])
                @test length(labels) == batch && all(in(1:k), labels)
                # Unless a batch is reported as left over, the cap holds.
                training, scale, _ = balanced_schedule(recipe, step)
                cap = cap_rows(batch, k, 2.0, scale)
                if st.cap_stats.left_over == before
                    @test maximum(count(==(j), labels) for j in 1:k) <= min(cap, batch)
                end
            end
            @test_throws ArgumentError step!(st, X[:, 1:batch])
            stat = end_epoch!(st)
            @test stat.phase === (epoch <= 3 ? :train : :polish)
            @test stat.imbalance >= 1
            epoch == 3 && (frozen = copy(st.centers))
            # The polish moves the bias, not the centroids.
            epoch > 3 && @test st.centers == frozen
        end
        @test_throws ArgumentError step!(st, X[:, 1:batch])
        @test_throws ArgumentError end_epoch!(st)
        centers = finalize!(st)
        @test centers == frozen
        @test finalize!(st) === centers
        @test any(!iszero, st.bias)
        @test st.bias ≈ st.mu .- st.lam
        @test all(>=(0), st.lam) && all(>=(0), st.mu)
        @test_throws ArgumentError step!(st, X[:, 1:batch])
        @test_throws ArgumentError BalancedEmeansState(6, k, n; eltype=Float16)

        # Revival on a state, on the host and on a device.
        for convert_array in (identity, JLArray)
            st = BalancedEmeansState(
                6,
                4,
                n;
                batch_size=batch,
                donor_rule=:largest,
                backend=KernelAbstractions.get_backend(convert_array(X)),
            )
            begin!(st, Float32[1 2 3 4; 1 2 3 4; 1 2 3 4; 1 2 3 4; 1 2 3 4; 1 2 3 4])
            copyto!(st.usage, Float32[8, 0.001, 4, 0.002])
            st.bias .= Float32[1, -3, 2, 5]
            st.lam .= Float32[0, 3, 0, 0]
            st.mu .= Float32[1, 0, 2, 5]
            # Live biases 1 and 2: the reference is 1. Cluster 2 is below it
            # and is revived in place; cluster 4 takes a split of cluster 1.
            @test EMeans.revive!(st) == 2
            @test (st.ninplace, st.nsplits) == (1, 1)
            mean_usage = (8 + 0.001f0 + 4 + 0.002f0) / 4
            @test Array(st.usage) ≈ Float32[4, mean_usage, 4, 4]
            @test st.bias == Float32[1, 1, 2, 1]
            @test st.lam == Float32[0, 0, 0, 0]
            @test st.mu == Float32[1, 1, 2, 1]
            centers = Array(st.centers)
            @test centers[:, 2] == fill(2.0f0, 6) && centers[:, 3] == fill(3.0f0, 6)
            @test centers[:, 1] ≈ 1 .- 1.0f-4 .* [1, -1, 1, -1, 1, -1]
            @test centers[:, 4] ≈ 1 .+ 1.0f-4 .* [1, -1, 1, -1, 1, -1]
            @test EMeans.revive!(st) == 0
        end
    end

    @testset "backends" begin
        host = emeans_balanced(X, k; rng=MersenneTwister(5), nepochs=8)
        cpu_kernels = emeans_balanced(X, k; rng=MersenneTwister(5), nepochs=8, kernels=true)
        device = emeans_balanced(JLArray(X), k; rng=MersenneTwister(5), nepochs=8)
        @test device.centers isa JLArray{Float32}
        @test device.bias isa Vector{Float32}
        @test assignments(device) isa Vector{Int}
        for other in (cpu_kernels, device)
            @test mean(assignments(other) .== assignments(host)) > 0.98
            @test Array(other.centers) ≈ host.centers rtol = 1e-2
            @test other.bias ≈ host.bias rtol = 1e-2 atol = 1e-2
            @test last(other.stats).imbalance < 1.01
        end
        @test device.cap_stats.moved == cpu_kernels.cap_stats.moved
        labels, dists = assign(device, JLArray(X))
        @test labels isa JLArray{Int} && dists isa JLArray{Float32}
        host_labels, host_dists = assign(cpu_kernels, X)
        @test mean(Array(labels) .== host_labels) > 0.98
        # Several chunks per batch on a device, with repair rounds.
        chunked = emeans_balanced(
            JLArray(X), k; rng=MersenneTwister(5), nepochs=8, chunk_size=300
        )
        @test chunked.cap_stats.evicted > 0
        @test mean(assignments(chunked) .== assignments(host)) > 0.98
    end
end
