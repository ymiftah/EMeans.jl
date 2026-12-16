# The caller-driven loop and the revival rules behind it. The first testsets
# mirror EmeansReferenceContracts and TestEmeans of the Python reference.
using EMeans: choose_mass_splits, choose_cost_splits, apply_splits!, INIT_USAGE

@testset "EmeansState" begin
    line(values...) = reshape(Float32[values...], 1, :)     # points on a line

    @testset "statistics, closing mean and result ownership" begin
        init = line(0, 10)
        st = EmeansState(1, 2, 4; nepochs = 1, batch_size = 4, alpha0 = 0.5, revival = :none)
        start_training!(st, init)
        init .= 7                                   # start_training! copied the centroids
        @test st.centers == line(0, 10)
        @test st.usage == fill(Float32(INIT_USAGE), 2)
        stats = assign_batch_and_accumulate_statistics!(st, line(1, 1, 3, 3))
        @test (stats.n, stats.objective, stats.labels) == (4, 20.0, [1, 1, 1, 1])
        @test st.centers == line(0, 10)             # accumulating moves nothing
        move_centroids_toward_batch_means!(st, stats); revive_underused_clusters_when_due!(st)
        # EMA of sums over EMA of counts: 0.5 · 8 / (0.5 · 2⁻¹⁶ + 0.5 · 4).
        @test st.centers ≈ line(8 / (4 + 2.0^-16), 10) rtol = 2.0e-7
        finish_pass!(st)
        centers = finish_training!(st)
        @test centers == line(2, 10)                # the exact mean; untouched stays
        @test finish_training!(st) === centers
    end

    @testset "single-run guard and misuse" begin
        X = randn(MersenneTwister(5), Float32, 3, 40)
        st = EmeansState(3, 4, 40; batch_size = 16, nepochs = 1, revival = :none)
        @test_throws ArgumentError assign_batch_and_accumulate_statistics!(st, X[:, 1:16])      # before start_training!
        @test_throws DimensionMismatch start_training!(st, X[:, 1:5])
        start_training!(st, X[:, 1:4])
        @test_throws ArgumentError start_training!(st, X[:, 1:4])
        @test_throws DimensionMismatch assign_batch_and_accumulate_statistics!(st, X[1:2, 1:16])
        @test_throws ArgumentError assign_batch_and_accumulate_statistics!(st, X[:, 1:17])      # more than a batch
        partial = assign_batch_and_accumulate_statistics!(st, X[:, 1:10])
        @test_throws ArgumentError move_centroids_toward_batch_means!(st, partial)             # incomplete batch
        complete = assign_batch_and_accumulate_statistics!(st, X[:, 11:16])
        @test_throws ArgumentError move_centroids_toward_batch_means!(st, partial)  # not the last statistics
        @test_throws ArgumentError finish_pass!(st)                   # a batch is pending
        move_centroids_toward_batch_means!(st, complete); revive_underused_clusters_when_due!(st)
        train_on_batch!(st, X[:, 17:32])
        @test_throws ArgumentError finish_training!(st)  # the pass is not finished
        @test length(train_on_batch!(st, X[:, 33:40])) == 8  # the remainder of the pass
        @test_throws ArgumentError assign_batch_and_accumulate_statistics!(st, X[:, 1:1])       # the pass is complete
        finish_pass!(st)
        @test_throws ArgumentError finish_pass!(st)
        @test_throws ArgumentError assign_batch_and_accumulate_statistics!(st, X[:, 1:1])  # all passes are complete
        centers = copy(finish_training!(st))
        # A finished state refuses a second run and keeps its result.
        @test_throws ArgumentError start_training!(st, X[:, 1:4])
        @test_throws ArgumentError assign_batch_and_accumulate_statistics!(st, X[:, 1:16])
        @test finish_training!(st) == centers
        @test occursin("phase=:done", sprint(show, st))

        @test_throws ArgumentError EmeansState(3, 4, 40; revival = :sometimes)
        @test_throws ArgumentError EmeansState(3, 4, 40; eltype = Float16)
        @test_throws ArgumentError EmeansState(3, 4, 40; chunk_size = 0)
    end

    @testset "supplied chunks share one frozen batch" begin
        X = Float32[
            0.25 10 0.5 10.25 0 10.5 0.5 10 0.25 10.25 0.5 10.5 0
            0 10.25 0.25 10 0.25 10.25 0 10.5 0.5 10.5 0.5 10.5 0
        ]
        make() = start_training!(
            EmeansState(2, 2, 13; nepochs = 2, batch_size = 4, alpha0 = 0.3, chunk_size = 2),
            Float32[0 10; 0 10],
        )
        whole, chunked = make(), make()
        @test assign_batch_and_accumulate_statistics!(chunked, X[:, 1:0]).n == 0
        counted = frozen = labelled = summed = true
        for _ in 1:2
            for first in 1:4:13
                batch = X[:, first:min(first + 3, 13)]
                reference = assign_batch_and_accumulate_statistics!(whole, batch)
                before = copy(chunked.centers)
                stats = nothing
                for offset in 1:2:size(batch, 2)
                    part = batch[:, offset:min(offset + 1, end)]
                    stats = assign_batch_and_accumulate_statistics!(chunked, part)
                    counted &= stats.n == offset - 1 + size(part, 2)
                    frozen &= chunked.centers == before
                    nearest = [
                        argmin(column) for column in eachcol(all_distances(before, part))
                    ]
                    labelled &= stats.labels == nearest
                    # An empty piece changes nothing.
                    counted &= assign_batch_and_accumulate_statistics!(chunked, X[:, 1:0]).n == stats.n
                end
                summed &=
                    stats.objective ≈ reference.objective &&
                    chunked.batch_sums ≈ whole.batch_sums &&
                    chunked.batch_counts == whole.batch_counts
                move_centroids_toward_batch_means!(whole, reference); revive_underused_clusters_when_due!(whole)
                move_centroids_toward_batch_means!(chunked, stats); revive_underused_clusters_when_due!(chunked)
            end
            finish_pass!(whole)
            finish_pass!(chunked)
        end
        @test counted
        @test frozen
        @test labelled
        @test summed
        @test finish_training!(chunked) ≈ finish_training!(whole)
        @test [s.objective for s in chunked.stats] ≈ [s.objective for s in whole.stats]
    end

    @testset "the revival check is not skipped" begin
        # After the batch where a check is due, the next batch and the end of
        # the pass both wait for `revive_underused_clusters_when_due!`.
        every = EMeans.CHECK_UNUSED_EVERY
        X = randn(MersenneTwister(11), Float32, 2, 4 * every)
        st = start_training!(
            EmeansState(2, 3, 4 * every; nepochs = 1, batch_size = 4), X[:, 1:3]
        )
        for b in 1:every
            stats = assign_batch_and_accumulate_statistics!(st, X[:, (4b - 3):(4b)])
            move_centroids_toward_batch_means!(st, stats)
            b < every && @test revive_underused_clusters_when_due!(st) == 0
        end
        @test st.progress.revival_check_due
        @test_throws ArgumentError assign_batch_and_accumulate_statistics!(st, X[:, 1:4])
        @test_throws ArgumentError finish_pass!(st)
        @test revive_underused_clusters_when_due!(st) >= 0
        @test !st.progress.revival_check_due
        @test finish_pass!(st) isa EMeans.EpochStats
    end

    @testset "failed multi-chunk batch resets accumulators" begin
        st = start_training!(
            EmeansState(2, 2, 8; nepochs = 1, batch_size = 4, alpha0 = 1.0, chunk_size = 2),
            Float32[0 10; 0 10],
        )
        bad = Float32[0 10 0 NaN32; 0 10 0 0]
        @test_throws ArgumentError assign_batch_and_accumulate_statistics!(st, bad)
        @test st.progress.pending == 0
        @test iszero(st.batch_sums) && iszero(st.batch_counts)
        @test st.batch_removal === nothing || iszero(st.batch_removal)
        # A subsequent valid batch sees no leaked sums from chunk 1 of `bad`.
        good = Float32[1 1 9 9; 0 0 10 10]
        stats = assign_batch_and_accumulate_statistics!(st, good)
        @test st.batch_counts == Float32[2, 2]
        @test st.batch_sums == Float32[2 18; 0 20]
        move_centroids_toward_batch_means!(st, stats); revive_underused_clusters_when_due!(st)
    end

    @testset "closing statistics survive a mass-based revival" begin
        st = EmeansState(1, 2, 5; nepochs = 1, batch_size = 1, alpha0 = 0.5, revival = 0.1)
        start_training!(st, line(0, 100))
        for value in 0:4
            train_on_batch!(st, line(value))
        end
        @test st.progress.nsplits == 1                       # at the fifth update
        revived = st.centers[2]
        @test revived != 100
        stat = finish_pass!(st)
        @test (stat.imbalance, stat.nsplits) == (2.0, 1)
        @test finish_training!(st) == line(2, revived)
    end

    @testset "large batch sums and closing mean" begin
        # Beyond 2²⁴ points a Float32 count stops increasing: the statistics
        # of such a batch are kept in Float64.
        n = 2^24 + 2
        X = fill(0.25f0, 1, n)
        st = EmeansState(1, 1, n; nepochs = 1, batch_size = n, alpha0 = 1)
        start_training!(st, zeros(Float32, 1, 1))
        @test assign_batch_and_accumulate_statistics!(st, view(X, :, 1:(2^24))).n == 2^24
        stats = assign_batch_and_accumulate_statistics!(st, view(X, :, (2^24 + 1):n))
        @test st.batch_sums == fill(n * 0.25, 1, 1)
        @test st.batch_counts == [n]
        move_centroids_toward_batch_means!(st, stats); revive_underused_clusters_when_due!(st)
        finish_pass!(st)
        @test finish_training!(st) == fill(0.25f0, 1, 1)
    end

    @testset "mass-based revival" begin
        rng = MersenneTwister(6)
        # The limit is 0.1 times the mean mass, about 1.
        donors, targets = choose_mass_splits(Float32[10, 0.01, 20, 0.02, 30, 0], 0.1, rng)
        @test targets == [2, 4, 6] && sort(donors) == [1, 3, 5]
        # More unused clusters than donors: only as many splits as donors.
        @test choose_mass_splits(Float32[100, 0, 0, 0], 0.1, rng) == ([1], [2])
        @test choose_mass_splits(Float32[1, 1, 1], 0.1, rng) == (Int[], Int[])
        @test choose_mass_splits(Float32[0, 0, 0], 0.1, rng) == (Int[], Int[])
        # Donors are drawn in proportion to their mass.
        draws = [
            only(choose_mass_splits(Float32[1, 9, 90, 0], 0.01, rng)[1]) for _ in 1:2000
        ]
        @test count(==(3), draws) / 2000 ≈ 0.9 atol = 0.03
    end

    @testset "split geometry" begin
        st = EmeansState(3, 3, 100; revival = 0.1, eltype = Float64, rng = MersenneTwister(7))
        start_training!(st, [1.0 5.0 9.0; 2.0 6.0 9.0; 3.0 7.0 9.0])
        st.usage .= [8.0, 4.0, 0.0]
        st.axis_stats[:, 1] .= [0.0, 3.0, 4.0]        # ‖U‖ = 5 at axis_scale 1
        st.cluster_axes[:, 1] .= [0.0, 0.6, 0.8]
        @test apply_splits!(st, [1], [3]) == 1
        # The half-means of a Gaussian of variance ‖U‖ / N along the axis.
        spread = sqrt(2 * (5 / 8) / π)
        @test st.centers ≈
            [1.0 5.0 1.0; 2.0 6.0 2.0; 3.0 7.0 3.0] .+
            spread .* [0.0, 0.6, 0.8] .* [-1 0 1]
        @test st.usage == [4.0, 4.0, 4.0]
        @test st.axis_stats[:, 1] == st.axis_stats[:, 3] == [0.0, 1.5, 2.0]
        @test st.cluster_axes[:, 3] == st.cluster_axes[:, 1]
        # Without axis information the copies would coincide: one ulp apart.
        apply_splits!(st, [2], [1])
        @test st.centers[2:3, 1] == st.centers[2:3, 2]
        @test st.centers[1, 1] == nextfloat(st.centers[1, 2])
        @test st.progress.nsplits == 2
    end

    @testset "cost-based revival" begin
        #          1     2     3    4     5    6
        removal = [10.0, 0.5, 12.0, 0.0, 11.0, 1.0]     # median 5.5, limit 1.65
        axis = [3.0, 9.0, 1.0, 9.0, 2.0, 9.0]
        # Candidates cheapest first: 4 (R = 0), 2, 6. Donors longest axis first:
        # 1, 5, 3, with gains (2/π)‖U‖ of 1.91, 1.27, 0.64.
        # 4 always moves; 2 moves since 1.27 > 0.5; 6 stays since 0.64 < 1.0.
        @test choose_cost_splits(removal, ones(6), axis) == ([1, 5], [4, 2])
        # Pairing stops at the first pair that does not pay.
        @test choose_cost_splits(removal, ones(6), [0.5, 9, 0.1, 9, 0.2, 9]) == ([1], [4])
        # Equal removal costs and equal axis norms keep index order.
        @test choose_cost_splits([0.0, 0.0, 5.0, 6.0, 7.0], ones(5), ones(5)) ==
            ([3, 4], [1, 2])
        # A cluster without mass cannot be a donor.
        @test choose_cost_splits([0.0, 5.0, 6.0], [1.0, 0.0, 1.0], [0.0, 9.0, 1.0]) ==
            ([3], [1])
        # Nothing to do: no candidate, or every cluster is one.
        @test choose_cost_splits([5.0, 6.0, 7.0], ones(3), ones(3)) == (Int[], Int[])
        @test choose_cost_splits(zeros(4), ones(4), ones(4)) == (Int[], Int[])

        # The rule is the default; it needs a runner-up, hence two clusters.
        revival(k; kwargs...) = EmeansState(3, k, 40; kwargs...).revival
        @test (revival(4), revival(1), revival(4; revival = 0.1), revival(4; revival = 0)) ==
            (:cost, :none, :mass, :none)
    end

    @testset "removal costs" begin
        # R follows the EMA of the margins d2 − d1 summed per cluster.
        X = randn(MersenneTwister(20), Float64, 4, 100)
        st = EmeansState(4, 5, 100; batch_size = 50, alpha0 = 0.4, eltype = Float64)
        start_training!(st, X[:, 1:5])
        expected = zeros(5)
        for batch in (X[:, 1:50], X[:, 51:100])
            alpha = scheduled_alpha(st.recipe, st.progress.step)
            distances = sort(all_distances(st.centers, batch); dims = 1)
            labels, _ = assign(st.centers, batch)
            margins = [
                sum(
                    distances[2, i] - distances[1, i] for i in findall(==(j), labels);
                    init = 0.0,
                ) for j in 1:5
            ]
            expected .= (1 - alpha) .* expected .+ alpha .* margins
            train_on_batch!(st, batch)
        end
        @test st.removal ≈ expected rtol = 1.0e-8

        # A split halves the removal cost and, in the last pass of a
        # caller-driven run, restarts the closing sums of both ends.
        st = EmeansState(2, 3, 12; batch_size = 12, nepochs = 1, eltype = Float64)
        start_training!(st, [0.0 5.0 9.0; 0.0 5.0 9.0])
        st.usage .= [8.0, 4.0, 1.0]
        st.removal .= [6.0, 3.0, 0.0]
        st.progress.pass_sums .= 1
        st.pass_counts .= [5.0, 6.0, 7.0]
        apply_splits!(st, [1], [3])
        @test st.removal == [3.0, 3.0, 3.0]
        @test st.pass_counts == [0.0, 6.0, 0.0]
        @test st.progress.pass_sums == [0.0 1.0 0.0; 0.0 1.0 0.0]
    end
end
