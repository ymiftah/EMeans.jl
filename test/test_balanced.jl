# Balanced e-means. The first testsets mirror TestBalanced of faiss
# tests/test_e_means_balanced.py; the others cover the pieces it reaches only
# through full runs, and what is specific to this package.
using EMeans: balanced_revival_plan, balanced_schedule, band_step!, cap_rows, split_epochs
using JLArrays: JLArray
using KernelAbstractions: KernelAbstractions

"""
Slow sequential definition of the capacity cap, for `scores[j, i]` of point
`i` against cluster `j` (lower is better).

Every point takes its best cluster (ties to the lower label). A cluster over
the cap keeps its points of largest margin (runner-up minus best, ties to the
earlier position); the others move to their runner-up. Then, up to `rounds`
times while some cluster is over the cap: in every cluster, own first-choice
points first, then arrivals by lowest score with the point norm dropped (ties
by position); points past the cap are evicted and each takes its best cluster
among those holding fewer than `cap` points.
"""
function rounds_reference(scores, point_norms, cap, rounds)
    k, n = size(scores)
    order = [sortperm(scores[:, i]) for i in 1:n]
    best, second = getindex.(order, 1), getindex.(order, 2)
    margin = Float32[scores[second[i], i] - scores[best[i], i] for i in 1:n]
    score = Float32[scores[second[i], i] - point_norms[i] for i in 1:n]
    codes = copy(best)
    arrived = falses(n)
    for j in 1:k
        mine = sort(findall(==(j), best); by = i -> (-margin[i], i))
        for i in mine[(cap + 1):end]
            codes[i] = second[i]
            arrived[i] = true
        end
    end
    for _ in 1:rounds
        sizes = [count(==(j), codes) for j in 1:k]
        maximum(sizes) <= cap && break
        evicted = Int[]
        for j in 1:k
            mine = sort(findall(==(j), codes); by = i -> (arrived[i], score[i], i))
            append!(evicted, mine[(cap + 1):end])
        end
        full = sizes .>= cap
        for i in evicted
            j = argmin(ifelse.(full, Inf, scores[:, i]))
            codes[i] = j
            arrived[i] = true
            score[i] = scores[j, i] - point_norms[i]
        end
    end
    return codes
end

"Gaussian groups with Zipf-like masses, so that plain k-means is uneven."
function skewed_data(rng; n = 20_000, d = 16, groups = 32)
    centres = 3 .* randn(rng, Float32, d, groups)
    cumulative = cumsum(1 ./ (1:groups))
    labels = [searchsortedfirst(cumulative, rand(rng) * last(cumulative)) for _ in 1:n]
    return centres[:, labels] .+ randn(rng, Float32, d, n)
end

"Run the single batch of a one-pass state and finish it."
function one_batch!(st, init, X)
    start_training!(st, init)
    labels = train_on_batch!(st, X)
    finish_pass!(st)
    finish_training!(st)
    return labels
end

@testset "balanced" begin
    @testset "capped batch matches the reference" begin
        values = repeat(Float32[0, 0, 0, 2, 2, 2, 9, 9, 9, 7, 7, 7], 2)
        points = vcat(values', values')
        init = Float32[0 4 9 -4; 0 4 9 -4]
        st = BalancedEmeansState(
            2,
            4,
            24;
            nepochs = 1,
            polish_epochs = 0,
            batch_size = 24,
            alpha0 = 1,
            cap_factor = 1,
            cap_anneal = false,
            unused_threshold = 0,
        )
        labels = one_batch!(st, init, points)
        expected = rounds_reference(
            all_distances(init, points), vec(sum(abs2, points; dims = 1)), 6, 2
        )
        @test labels == expected
        @test st.cap_stats.moved > 0 && st.cap_stats.evicted > 0
        @test maximum(count(==(j), labels) for j in 1:4) == 6
    end

    @testset "the public fit balances the data" begin
        data = skewed_data(MersenneTwister(0))
        train(; kwargs...) = emeans_balanced(
            data, 64; nepochs = 8, polish_epochs = 4, rng = MersenneTwister(0), kwargs...
        )
        plain, model = train(; u = 0, cap = false), train()
        imbalance = map((plain, model)) do r
            tally = [count(==(j), assign(r, data)[1]) for j in 1:64]
            return 64 * sum(abs2, tally) / sum(tally)^2
        end
        @test imbalance[2] - 1 < 0.5 * (imbalance[1] - 1)
        @test model.nsplits + model.ninplace > 0
        # Without balancing there is neither bias nor cap.
        @test iszero(plain.bias) && plain.cap_stats.steps == 0
    end

    @testset "learned bias reaches small queries" begin
        st = BalancedEmeansState(
            1,
            2,
            5;
            nepochs = 1,
            polish_epochs = 0,
            batch_size = 5,
            alpha0 = 1,
            u = 1,
            cap = false,
            unused_threshold = 0,
        )
        one_batch!(st, Float32[0 4], Float32[1 1 1 1 3])
        @test st.centers == Float32[1 3]
        @test st.bias ≈ Float32[-0.6, 0.6]  # four points and one, for a share of 2.5
        queries = fill(2.0f0, 1, 5)
        labels, distances = EMeans.assign_biased(st.centers, st.bias, queries)
        full = all_distances(st.centers, queries)
        @test labels ==
            [argmin(column .- st.bias) for column in eachcol(full)] ==
            fill(2, 5)
        @test distances ≈ full[2, :]                # the bias is not part of the distance
    end

    @testset "wide bias and centroids" begin
        # A batch beyond 2²⁴ points: Float32 sums and counts would stop increasing.
        m = 2^24 + 2
        points = fill(1.0f0, 1, m)
        points[1, end] = 99.0f0
        st = BalancedEmeansState(
            1,
            2,
            m;
            nepochs = 3,
            polish_epochs = 2,
            batch_size = m,
            alpha0 = 1,
            u = 1,
            cap = false,
            unused_threshold = 0,
        )
        @test st.batch_sums isa Matrix{Float64}
        @test st.batch_counts isa Vector{Float64}
        start_training!(st, Float32[0 100])
        train_on_batch!(st, points)
        finish_pass!(st)
        @test st.centers == Float32[1 99]
        bias_after_train = copy(st.bias)
        @test bias_after_train == Float32[-(2^23) / (2^23 + 1), 2^23 / (2^23 + 1)]
        for _ in 2:3
            train_on_batch!(st, points)
            finish_pass!(st)
        end
        @test finish_training!(st) == Float32[1 99]
        @test st.bias[1] < bias_after_train[1]
        @test st.bias[2] > bias_after_train[2]
        @test st.bias[1] ≈ -st.bias[2]
    end

    @testset "partial batches are refused" begin
        st = BalancedEmeansState(1, 2, 4; nepochs = 1, polish_epochs = 0, batch_size = 4)
        start_training!(st, Float32[0 4])
        @test_throws ArgumentError train_on_batch!(st, zeros(Float32, 1, 3))
    end

    @testset "recipe" begin
        @test split_epochs.([25, 1, 2, 5]) == [(15, 10), (1, 0), (1, 1), (3, 2)]
        @test split_epochs(10, 0) == (10, 0)

        @test cap_rows(1000, 64, 2.0) == 32             # ceil(31.25)
        @test cap_rows(1024, 64, 2.0, 0.5) == 64        # the cap widens with the schedule
        @test cap_rows(1024, 64, 2.0, 0.5; anneal = false) == 32
        @test cap_rows(1024, 64, 2.0, 0.0) > 1024       # and is lifted at its end
        @test cap_rows(10, 1000, 1.0) == 1

        recipe = BalancedRecipe(10_000, 8, 50; batch_size = 768)
        @test (recipe.nepochs, recipe.train_epochs, recipe.polish_epochs) == (25, 15, 10)
        # A pass skips the points beyond its last whole batch.
        @test (recipe.steps_per_pass, recipe.pass_rows) == (13, 13 * 768)
        @test (recipe.train_steps, recipe.polish_steps, recipe.total_steps) ==
            (195, 130, 325)
        # The laws are taken at the training passes, with the quality law.
        @test recipe.alpha0 == Recipe(10_000, 8, 50; nepochs = 15, batch_size = 768).alpha0
        auto = BalancedRecipe(200_000, 64, 500; batch_law = :auto)
        @test (auto.batch_law, auto.batch_size) == (
            :quality, Recipe(200_000, 64, 500; nepochs = 15, batch_law = :quality).batch_size,
        )
        @test BalancedRecipe(200_000, 64, 500; batch_law = :throughput).batch_size >
            auto.batch_size
        # The balancing rate of the polish is capped.
        polish_u(; kwargs...) = BalancedRecipe(100, 2, 4; kwargs...).polish_u
        @test (
            polish_u(; u = 0.5), polish_u(; u = 0.5, polish_u_cap = nothing), polish_u(; u = 0.001),
        ) == (0.02, 0.5, 0.001)

        # The schedule restarts for the polish, where the centroids are frozen.
        @test balanced_schedule(recipe, 0) == (true, 1.0, recipe.alpha0)
        training, scale, alpha = balanced_schedule(recipe, 194)
        @test training && 0 < scale < 1.0e-3 && alpha ≈ recipe.alpha0 * scale
        @test balanced_schedule(recipe, 195) == (false, 1.0, 0.0)
        @test balanced_schedule(recipe, 324)[2] < 1.0e-3
        floored = BalancedRecipe(10_000, 8, 50; batch_size = 768, alpha_min_factor = 0.1)
        @test balanced_schedule(floored, 194)[3] ≈ 0.1 * floored.alpha0 rtol = 1.0e-2

        for bad in (
                (; nepochs = 0),
                (; nepochs = 4, polish_epochs = 4),
                (; lower_factor = 0),
                (; upper_factor = 0.9),
                (; cap_phase = :never),
                (; donor_rule = :random),
                (; u = -1),
                (; polish_u_cap = -1),
                (; alpha_min_factor = 1),
                (; unused_threshold = -0.1),
                (; inplace_quantile = 1.5),
                (; cap_factor = 0.5),
                (; cap_rounds = -1),
                (; batch_law = :fast),
                (; batch_size = 0),
                (; alpha0 = 0),
                (; alpha0 = 1.5),
            )
            @test_throws ArgumentError BalancedRecipe(100, 2, 4; bad...)
        end
        @test_throws ArgumentError BalancedRecipe(0, 2, 4)
        @test_throws ArgumentError BalancedRecipe(100, 0, 4)
        @test_throws ArgumentError BalancedRecipe(100, 2, 0)
    end

    @testset "bias step" begin
        lam, mu, bias = zeros(Float32, 4), zeros(Float32, 4), zeros(Float32, 4)
        # Share 10: cluster 1 is twice too large, cluster 2 is empty.
        band_step!(lam, mu, bias, [20, 0, 10, 10], 0.5)
        @test (lam, mu, bias) ==
            (Float32[0.5, 0, 0, 0], Float32[0, 0.5, 0, 0], Float32[-0.5, 0.5, 0, 0])
        # The multipliers do not go below zero.
        band_step!(lam, mu, bias, [0, 20, 10, 10], 2.0)
        @test (lam, mu, bias) ==
            (Float32[0, 2, 0, 0], Float32[2, 0, 0, 0], Float32[2, -2, 0, 0])
        # Inside a wider band nothing moves; outside, the nearer edge counts.
        lam, mu, bias = zeros(Float32, 4), zeros(Float32, 4), zeros(Float32, 4)
        band_step!(lam, mu, bias, [14, 6, 10, 10], 1.0, 0.5, 2.0)
        @test iszero(bias)
        band_step!(lam, mu, bias, [30, 0, 5, 5], 1.0, 0.5, 2.0)
        @test bias ≈ Float32[-0.5, 1, 0, 0]
    end

    @testset "revival plan" begin
        draws = MersenneTwister(1)
        usage = Float32[10, 10, 10, 10, 0.01, 0.02]
        bias = Float32[1, 2, 3, 4, 0, 5]
        plan(args...) = balanced_revival_plan(usage, bias, 0.1, args..., draws)
        @test balanced_revival_plan(
            ones(Float32, 4), bias[1:4], 0.1, 0.5, :largest, draws
        ) === nothing
        # Live biases 1..4: the lower median is 2. Cluster 5 is below it and
        # is revived in place; cluster 6 is not and takes a split of the
        # cluster of largest mass, the lowest index among equals.
        p = plan(0.5, :largest)
        @test (p.inplace, p.reference, p.targets, p.donors) == ([5], 2, [6], [1])
        @test p.mean ≈ sum(usage) / 6
        @test (plan(0.0, :largest).reference, plan(1.0, :largest).reference) == (1, 4)
        # Without in-place revival every dead cluster takes a split.
        usage[3] = 30
        p = plan(nothing, :largest)
        @test (p.inplace, p.targets, p.donors) == (Int[], [5, 6], [3, 1])
        # Proportional donors: distinct, live, mostly the heavy one.
        plans = [plan(nothing, :proportional) for _ in 1:200]
        @test all(p -> p.targets == [5, 6], plans)
        @test all(p -> allunique(p.donors) && p.donors ⊆ 1:4, plans)
        @test 150 < count(p -> 3 in p.donors, plans) < 200
        # More dead clusters than donors.
        p = balanced_revival_plan(
            Float32[100, 0, 0, 0], zeros(Float32, 4), 0.1, nothing, :proportional, draws
        )
        @test (p.donors, p.targets) == ([1], [2])
    end

    @testset "revival on a state: $(nameof(to_device))" for to_device in (identity, JLArray)
        st = BalancedEmeansState(
            6,
            4,
            1000;
            batch_size = 100,
            donor_rule = :largest,
            backend = KernelAbstractions.get_backend(to_device(zeros(1))),
        )
        start_training!(st, repeat(Float32[1 2 3 4]; inner = (6, 1)))
        copyto!(st.usage, Float32[8, 0.001, 4, 0.002])
        st.bias .= Float32[1, -3, 2, 5]
        st.lam .= Float32[0, 3, 0, 0]
        st.mu .= Float32[1, 0, 2, 5]
        # Live biases 1 and 2: the reference is 1. Cluster 2 is below it and
        # is revived in place; cluster 4 takes a split of cluster 1.
        @test EMeans.revive!(st) == 2
        @test (st.progress.ninplace, st.progress.nsplits) == (1, 1)
        @test Array(st.usage) ≈ Float32[4, (8 + 0.001f0 + 4 + 0.002f0) / 4, 4, 4]
        @test (st.bias, st.lam, st.mu) ==
            (Float32[1, 1, 2, 1], Float32[0, 0, 0, 0], Float32[1, 1, 2, 1])
        # The halves of the split differ by a relative 1e-4, alternating in sign.
        signs = [1, -1, 1, -1, 1, -1]
        @test Array(st.centers) ≈
            hcat(1 .- 1.0f-4 .* signs, fill(2, 6), fill(3, 6), 1 .+ 1.0f-4 .* signs)
        @test EMeans.revive!(st) == 0
    end

    # Dense in the middle and sparse around it: plain clustering gives
    # clusters of very different sizes.
    rng = MersenneTwister(60)
    n, k = 12_000, 24
    X = randn(rng, Float32, 6, n) .* ifelse.(rand(rng, 1, n) .< 0.6, 0.4f0, 2.0f0)
    sizes(labels) = [count(==(j), labels) for j in 1:k]
    fit(data = X, clusters = k; kwargs...) =
        emeans_balanced(data, clusters; nepochs = 10, rng = MersenneTwister(1), kwargs...)
    base = fit()

    @testset "result" begin
        labels = base.assignments
        @test base isa BalancedEmeansResult{Float32}
        @test size(base.centers) == (6, k) && base.bias isa Vector{Float32}
        @test base.counts == sizes(labels) && all(in(1:k), labels)
        @test [s.phase for s in base.stats] == [fill(:train, 6); fill(:polish, 4)]
        @test all(s -> s.nsplits == 0 && s.ninplace == 0, base.stats[7:end])
        @test (sum(s -> s.nsplits, base.stats), sum(s -> s.ninplace, base.stats)) ==
            (base.nsplits, base.ninplace)
        @test base.objective == [s.objective for s in base.stats]
        @test occursin("BalancedEmeansResult($k clusters", sprint(show, base))
        # The last pass skips n mod B points, which are routed afterwards.
        @test base.recipe.pass_rows < n
        # Sizes are even, in the last pass and for the biased routing of the data.
        routed, routed_distances = assign(base, X)
        @test last(base.stats).imbalance < 1.002
        @test size_spread(base.counts) < 0.05 && size_spread(sizes(routed)) < 0.05
        # The distances returned do not include the bias.
        distances = all_distances(base.centers, X)
        @test routed_distances ≈ [distances[routed[i], i] for i in 1:n] rtol = 1.0e-3
        # Nearest-centroid assignment ignores the bias, and is not balanced.
        nearest = assign(base, X; biased = false)
        @test nearest == assign(base.centers, X)
        @test size_spread(sizes(nearest[1])) > 0.2
        # A constant bias routes like nearest-centroid assignment.
        @test EMeans.assign_biased(base.centers, fill(3.0f0, k), X)[1] == nearest[1]
        @test_throws DimensionMismatch EMeans.assign_biased(base.centers, base.bias[1:3], X)
        @test_throws DimensionMismatch assign(base, X[1:3, :])

        # Same generator, same training; without the labels, the counts are
        # those of the last pass.
        unlabelled = fit(; capture_assignments = false)
        @test (unlabelled.centers, unlabelled.bias) == (base.centers, base.bias)
        @test unlabelled.assignments === nothing
        @test sum(unlabelled.counts) == base.recipe.pass_rows
    end

    @testset "options" begin
        @test base.cap_stats.steps > 0 && base.cap_stats.moved > 0
        # Float64 data gives a Float64 model.
        wide = fit(Float64.(X))
        @test wide.centers isa Matrix{Float64} && wide.bias isa Vector{Float64}
        @test size_spread(wide.counts) < 0.05
        # Initial centroids as a matrix or as indices.
        @test fit(; init = X[:, 1:k]).centers == fit(; init = collect(1:k)).centers
        # The chunk size changes memory use, not the clustering.
        chunked = fit(; chunk_size = 100)
        @test mean(chunked.assignments .== base.assignments) > 0.98
        @test chunked.centers ≈ base.centers rtol = 1.0e-3
        # Without balancing the sizes stay uneven; the bias alone balances,
        # the cap being a safeguard for the early steps.
        @test size_spread(fit(; u = 0, cap = false).counts) > 0.5
        uncapped = fit(; cap = false)
        @test uncapped.cap_stats.steps == 0 && size_spread(uncapped.counts) < 0.05
        # The cap can be limited to one phase.
        @test fit(; cap_phase = :train).cap_stats.steps +
            fit(; cap_phase = :polish).cap_stats.steps == base.cap_stats.steps
        # A wide band leaves room: sizes inside it, less even than the exact band.
        band = fit(; lower_factor = 0.5, upper_factor = 2)
        @test all(s -> 0.45 < s / (n / k) < 2.2, band.counts)
        @test size_spread(band.counts) > 0.3
        # Other revival settings balance as well.
        @test size_spread(fit(; donor_rule = :largest).counts) < 0.05
        @test size_spread(fit(; inplace_quantile = nothing).counts) < 0.05
        @test fit(; unused_threshold = 0).nsplits == 0
        # Training on a subset: the other points have no label.
        subset = fit(; max_points_per_centroid = 200)
        @test subset.recipe.n == 200k
        @test count(>(0), subset.assignments) == 200k == sum(subset.counts)
        # A single cluster, and as many clusters as points.
        @test fit(X, 1).counts == [n]
        @test sum(fit(X[:, 1:40], 40).counts) == 40

        @test_throws ArgumentError emeans_balanced(X, 0)
        @test_throws ArgumentError emeans_balanced(X, n + 1)
        @test_throws ArgumentError emeans_balanced(X, k; display = :loud)
        # Only training keywords are forwarded: no typo, no internal keyword.
        @test_throws ArgumentError emeans_balanced(X, k; spherical = true)
        @test_throws ArgumentError emeans_balanced(X, k; eltype = Float64)
    end

    @testset "display" begin
        text = mktemp() do path, io
            redirect_stdout(() -> fit(; nepochs = 3, display = :iter), io)
            flush(io)
            return readlines(path)
        end
        @test length(text) == 5
        @test startswith(text[1], "balanced e-means: $n points")
        @test startswith(text[4], "  pass 3 / 3 (polish")
        @test startswith(text[5], "balanced e-means finished")
    end

    @testset "state" begin
        batch = 512
        st = BalancedEmeansState(
            6, k, n; batch_size = batch, nepochs = 5, rng = MersenneTwister(3)
        )
        @test occursin("phase=:new", sprint(show, st))
        @test_throws ArgumentError train_on_batch!(st, X[:, 1:batch])         # before start_training!
        @test_throws DimensionMismatch start_training!(st, X[:, 1:(k + 1)])
        start_training!(st, X[:, 1:k])
        @test_throws ArgumentError start_training!(st, X[:, 1:k])
        @test_throws DimensionMismatch train_on_batch!(st, X[1:5, 1:batch])
        @test_throws ArgumentError train_on_batch!(st, JLArray(X[:, 1:batch]))
        @test_throws ArgumentError finish_pass!(st)  # the pass is not finished
        @test_throws ArgumentError finish_training!(st)
        recipe = st.recipe
        shuffle = MersenneTwister(4)
        frozen = nothing
        capped = polished = true
        for epoch in 1:5
            order = randperm(shuffle, n)
            for s in 1:(recipe.steps_per_pass)
                left_over = st.cap_stats.left_over
                cap = cap_rows(batch, k, 2.0, balanced_schedule(recipe, st.progress.step)[2])
                labels = train_on_batch!(st, X[:, order[((s - 1) * batch + 1):(s * batch)]])
                # Unless a batch is reported as left over, the cap holds.
                capped &=
                    st.cap_stats.left_over > left_over || maximum(sizes(labels)) <= cap
            end
            # The pass is complete.
            epoch == 1 && @test_throws ArgumentError train_on_batch!(st, X[:, 1:batch])
            stat = finish_pass!(st)
            epoch == 3 && (frozen = copy(st.centers))
            # The polish moves the bias, not the centroids.
            polished &= stat.phase === (epoch <= 3 ? :train : :polish)
            polished &= epoch <= 3 || st.centers == frozen
        end
        @test capped
        @test polished
        @test_throws ArgumentError finish_pass!(st)
        @test_throws ArgumentError train_on_batch!(st, X[:, 1:batch])  # all passes are complete
        centers = finish_training!(st)
        @test centers == frozen && finish_training!(st) === centers
        @test any(!iszero, st.bias) && st.bias ≈ st.mu .- st.lam
        @test_throws ArgumentError train_on_batch!(st, X[:, 1:batch])         # finished
        @test_throws ArgumentError BalancedEmeansState(6, k, n; eltype = Float16)
    end

    @testset "repair workspace" begin
        chunk(st) = EMeans.chunk_length(st.repair_workspace)
        # Small even when the main workspace is large, or given a large chunk.
        st = BalancedEmeansState(6, k, n; batch_size = 8192, chunk_size = 8192)
        @test EMeans.chunk_length(st.workspace) == 8192
        @test chunk(st) == EMeans.REPAIR_CHUNK
        @test chunk(BalancedEmeansState(6, k, n; batch_size = 512)) == 512
        @test chunk(BalancedEmeansState(6, k, n; batch_size = 512, chunk_size = 100)) == 100
        @test chunk(BalancedEmeansState(6, k, n; batch_size = 512, chunk_size = 8192)) == 512
        for bs in (64, 512, 8192), cs in (1, 17, 512, 8192), cb in (1, 5, 4096)
            s = BalancedEmeansState(
                6, k, max(n, bs); batch_size = bs, chunk_size = cs, centroid_block = cb
            )
            @test chunk(s) <= EMeans.chunk_length(s.workspace)
            @test chunk(s) <= s.recipe.batch_size
            @test chunk(s) <= EMeans.REPAIR_CHUNK
        end
        # Its inner products stay within budget for many centroids.
        wide = BalancedEmeansState(4, 5000, 20_000; batch_size = 1024)
        @test chunk(wide) < 1024
        @test length(wide.repair_workspace.gram) <= EMeans.REPAIR_GRAM_BUDGET
        # None without repair rounds.
        @test BalancedEmeansState(6, k, n; cap = false).repair_workspace === nothing
        @test BalancedEmeansState(6, k, n; cap_rounds = 0).repair_workspace === nothing
        r = emeans_balanced(X, k; nepochs = 4, cap_rounds = 0, rng = MersenneTwister(5))
        @test r.cap_stats.rounds == 0 && sum(r.counts) == n
    end

    @testset "chunk sizes and hyperparameters" begin
        # Different centroid_block values must give bit-identical results.
        ref = fit(; batch_size = 512, nepochs = 5, polish_epochs = 2)
        for cb in (1, 5, k)
            r = fit(; batch_size = 512, nepochs = 5, polish_epochs = 2, centroid_block = cb)
            @test r.centers == ref.centers
            @test r.bias == ref.bias
            @test r.assignments == ref.assignments
            @test r.objective == ref.objective
        end
        # Different chunk_size values (smaller, equal, larger than batch_size).
        for cs in (1, 17, 64, 512, 2048)
            r = fit(; batch_size = 512, nepochs = 5, polish_epochs = 2, chunk_size = cs)
            @test mean(r.assignments .== ref.assignments) > 0.98
            @test r.centers ≈ ref.centers rtol = 1.0e-3
            @test r.bias ≈ ref.bias rtol = 1.0e-3 atol = 1.0e-3
        end
        # Hyperparameter combinations with small chunk_size and centroid_block.
        for kw in (
                (; cap_rounds = 0),
                (; cap_rounds = 3, chunk_size = 64, centroid_block = 5),
                (; cap_anneal = false, polish_epochs = 0, chunk_size = 100),
                (; cap_phase = :polish, chunk_size = 100),
            )
            r = fit(; batch_size = 512, nepochs = 4, kw...)
            @test sum(r.counts) == n
            @test all(isfinite, r.centers) && all(isfinite, r.bias)
        end
        # Kernel path with small chunk_size and centroid_block.
        kr = fit(;
            batch_size = 512, nepochs = 4, chunk_size = 64, centroid_block = 5, kernels = true
        )
        @test sum(kr.counts) == n && all(isfinite, kr.centers)
    end

    @testset "backends" begin
        # Label by label over a short run. In a long one, a point tied between
        # two clusters to the last bit of a Float32 may go either way, and the
        # runs then drift apart: moving the data by one ulp does the same on
        # the host alone. Full runs are compared by their quality.
        short(data = X; kwargs...) = fit(data; nepochs = 3, polish_epochs = 1, kwargs...)
        ref = short()
        for other in (short(; kernels = true), short(JLArray(X); chunk_size = 300))
            @test mean(other.assignments .== ref.assignments) > 0.999
            @test Array(other.centers) ≈ ref.centers rtol = 1.0e-4
            @test other.bias ≈ ref.bias rtol = 1.0e-4 atol = 1.0e-4
            @test other.objective ≈ ref.objective rtol = 1.0e-4
        end
        cpu_kernels = fit(; kernels = true)
        # Several chunks per batch on a device, with repair rounds.
        device = fit(JLArray(X); chunk_size = 300)
        @test device.centers isa JLArray{Float32}
        @test device.bias isa Vector{Float32} && device.assignments isa Vector{Int}
        @test device.cap_stats.evicted > 0
        for other in (cpu_kernels, device)
            @test last(other.objective) ≈ last(base.objective) rtol = 1.0e-2
            @test last(other.stats).imbalance ≈ last(base.stats).imbalance atol = 1.0e-2
            @test size_spread(other.counts) < 0.05
        end
        labels, distances = assign(device, JLArray(X))
        @test labels isa JLArray{Int} && distances isa JLArray{Float32}
        # The same routing as on the host, with the same centroids and bias.
        host_labels, host_distances = assign(
            EMeans.BalancedEmeansResult(
                Array(device.centers), device.bias, device.assignments, device.counts,
                device.objective, device.stats, device.recipe, device.nsplits,
                device.ninplace, device.cap_stats,
            ), X
        )
        @test mean(Array(labels) .== host_labels) > 0.999
        @test Array(distances) ≈ host_distances rtol = 1.0e-4
        unbiased_labels, unbiased_distances = assign(device, JLArray(X); biased = false)
        @test unbiased_labels isa JLArray{Int} && unbiased_distances isa JLArray{Float32}
        @test Array(unbiased_labels) == Array(assign(device.centers, JLArray(X))[1])
        empty_labels, empty_distances = assign(device, JLArray(zeros(Float32, 6, 0)))
        @test empty_labels isa JLArray{Int} && empty_distances isa JLArray{Float32}
        @test isempty(empty_labels) && isempty(empty_distances)
    end
end
