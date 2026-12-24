# The closing handover: the repair of the last-pass labels around cost-based
# revivals. The Python tests reach it only through full runs (the closing
# means of test_fractional_epochs_...); here each rule is checked on a
# hand-built pass.
using EMeans: Handover, repair_labels_of_clusters_revived_in_last_pass!

"A one-pass state in dimension 1 whose pass is over, ready for the handover."
function closing_state(centers::Vector{Float64}, n::Integer)
    k = length(centers)
    st = EmeansState(1, k, n; nepochs = 1, batch_size = n, eltype = Float64)
    start_training!(st, reshape(centers, 1, k))
    st.progress.epoch = 2                      # the single pass is finished
    return st
end

@testset "closing handover" begin
    @testset "each rule on a hand-built pass" begin
        # Centroids at 0, 10, 20, 30. During the pass, centroid 3 was revived
        # from donor 2 after 4 points, then centroid 1 from donor 4 after 7.
        #          position:  1    2    3     4     5     6     7     8     9
        xs = [1.0, 2.0, 15.0, 19.0, 15.0, 28.0, 21.0, 11.0, 29.0]
        was = [3, 3, 2, 2, 4, 1, 3, 2, 4]          # label when assigned
        runner = [2, 1, 3, 3, 3, 0, 2, 3, 3]       # second-nearest then
        now = [2, 1, 2, 3, 1, 4, 3, 2, 4]          # expected final label
        # 1: its centroid moved away; the runner-up did not move: runner-up.
        # 2: the runner-up moved later as well: assigned afresh (nearest is 1).
        # 3: donor's point, equally far from 10 and 20: stays (lower label).
        # 4: donor's point nearer the new centroid 20: goes to 3.
        # 5: donor's point equally far from 30 and 0: goes to 1 (lower label).
        # 6: its centroid moved away, no runner-up recorded: assigned afresh.
        # 7: assigned to 3 after it moved: stays.
        # 8: assigned to donor 2 after its split: stays.
        # 9: assigned to donor 4 after its split: stays.
        order = [4, 9, 2, 7, 5, 1, 8, 3, 6]        # the pass visits X[:, order]
        X = zeros(1, 9)
        labels, second = zeros(Int, 9), zeros(Int32, 9)
        for p in 1:9
            X[1, order[p]] = xs[p]
            labels[order[p]] = was[p]
            second[order[p]] = runner[p]
        end
        st = closing_state([0.0, 10.0, 20.0, 30.0], 9)
        st.progress.handover = Handover(9, [7, 0, 4, 0], [(4, 7, 1), (2, 4, 3)])
        handled = repair_labels_of_clusters_revived_in_last_pass!(st, X, order, 9, labels, second)
        @test handled == (second = 1, searched = 2, twins = 2)
        @test [labels[order[p]] for p in 1:9] == now
        @test st.progress.handover === nothing
        @test st.pass_counts == [count(==(j), now) for j in 1:4]
        @test vec(finish_training!(st)) ≈ [mean(xs[now .== j]) for j in 1:4]
    end

    @testset "a new centroid that moved again takes no twin" begin
        # Centroid 3 was created from donor 2 after 2 points, then moved again
        # to donor 4 after 5: donor 2's early points have no twin left.
        xs = [19.0, 12.0, 29.0, 31.0, 28.0, 22.0]
        was = [2, 2, 4, 4, 4, 3]
        order = collect(1:6)
        X = reshape(copy(xs), 1, 6)
        labels = copy(was)
        st = closing_state([0.0, 10.0, 20.0, 30.0], 6)
        st.progress.handover = Handover(6, [0, 0, 5, 0], [(2, 2, 3), (4, 5, 3)])
        handled = repair_labels_of_clusters_revived_in_last_pass!(st, X, order, 6, labels, zeros(Int32, 6))
        @test labels[1:2] == [2, 2]              # 19 would have gone to 20
        @test labels[3:6] == [4, 4, 4, 3]        # donor 4's points are nearer 30
        @test handled == (second = 0, searched = 0, twins = 0)
    end

    @testset "only the visited part of a partial pass is touched" begin
        xs = [1.0, 19.0, 99.0]
        order = [2, 1, 3]                         # the pass visits 2 points
        X = reshape(xs[[2, 1, 3]], 1, 3)          # X[:, order[p]] == xs[p]
        labels = [2, 3, 0]                        # point 3 was never assigned
        st = closing_state([0.0, 10.0, 20.0], 3)
        st.progress.handover = Handover(2, [0, 0, 2], [(2, 2, 3)])
        repair_labels_of_clusters_revived_in_last_pass!(st, X, order, 2, labels, Int32[0, 2, 0])
        @test labels[3] == 0
        @test labels[order[1]] == 2               # position 1: stale, runner-up 2
        @test labels[order[2]] == 3               # position 2: donor's point, nearer 20
        @test sum(st.pass_counts) == 2
    end

    @testset "no revival in the last pass leaves everything in place" begin
        st = closing_state([0.0, 10.0], 4)
        st.pass_counts .= [3.0, 1.0]
        st.progress.pass_sums .= [3.0 9.0]
        st.progress.handover = Handover(4)
        labels = [1, 1, 1, 2]
        handled = repair_labels_of_clusters_revived_in_last_pass!(st, zeros(1, 4), 1:4, 4, labels, zeros(Int32, 4))
        @test handled == (second = 0, searched = 0, twins = 0)
        @test labels == [1, 1, 1, 2]
        @test st.pass_counts == [3.0, 1.0]
        @test st.progress.pass_sums == [3.0 9.0]
    end

    @testset "invariants after training with last-pass revivals" begin
        # One pass from a random start on separated groups: many revivals,
        # all of them in the last pass.
        X = blobs(MersenneTwister(30), 8, 40, 250)
        r = emeans(X, 40; nepochs = 1, rng = MersenneTwister(1))
        labels = r.assignments
        @test last(r.stats).nsplits > 0
        @test r.handover_stats !== nothing
        @test r.handover_stats.second + r.handover_stats.searched + r.handover_stats.twins > 0
        @test all(in(1:40), labels)
        @test r.counts == [count(==(j), labels) for j in 1:40]
        @test is_mean_of_members(r.centers, X, labels)
        # Without the handover, the points assigned before a split are dropped
        # from the closing means; so they are when no label is kept.
        plain = emeans(X, 40; nepochs = 1, rng = MersenneTwister(1), closing_handover = false)
        @test plain.handover_stats === nothing
        @test plain.nsplits == r.nsplits
        @test sum(plain.counts) < 10_000
        unlabelled = emeans(
            X, 40; nepochs = 1, rng = MersenneTwister(1), capture_assignments = false
        )
        @test unlabelled.handover_stats === nothing
        @test unlabelled.centers == plain.centers
        # Handover enabled with zero last-pass revivals reports all zeros;
        # non-cost revival modes do not run the handover.
        no_splits = emeans(
            X, 40; init = r.centers, nepochs = 1, batch_size = size(X, 2),
            rng = MersenneTwister(1),
        )
        @test no_splits.nsplits == 0
        @test no_splits.handover_stats == (second = 0, searched = 0, twins = 0)
        @test emeans(X, 40; nepochs = 1, revival = :none, rng = MersenneTwister(1)).handover_stats ===
            nothing
        @test emeans(X, 40; nepochs = 1, revival = 0.1, rng = MersenneTwister(1)).handover_stats ===
            nothing
    end

    @testset "spherical, fractional-epoch, and Float64 handover" begin
        X = blobs(MersenneTwister(30), 8, 40, 250)
        Xs = EMeans.normalize_columns!(copy(X), X)
        rs = emeans(Xs, 40; nepochs = 1, spherical = true, rng = MersenneTwister(1))
        @test last(rs.stats).nsplits > 0
        @test rs.handover_stats !== nothing
        @test rs.handover_stats.second + rs.handover_stats.searched + rs.handover_stats.twins > 0
        @test all(in(1:40), rs.assignments)
        @test rs.counts == [count(==(j), rs.assignments) for j in 1:40]
        @test is_mean_of_members(rs.centers, Xs, rs.assignments; direction = true)

        for (nepochs, batch_size) in ((0.6, nothing), (1.6, 2000))
            rf = emeans(X, 40; nepochs, batch_size, rng = MersenneTwister(1))
            @test last(rf.stats).nsplits > 0
            @test rf.handover_stats !== nothing
            @test rf.handover_stats.second + rf.handover_stats.searched + rf.handover_stats.twins >
                0
            @test count(>(0), rf.assignments) == last(rf.recipe.epoch_rows)
            @test rf.counts == [count(==(j), rf.assignments) for j in 1:40]
            @test is_mean_of_members(rf.centers, X, rf.assignments)
        end

        X64 = Float64.(X)
        r64 = emeans(X64, 40; nepochs = 1, rng = MersenneTwister(1))
        @test r64.centers isa Matrix{Float64}
        @test last(r64.stats).nsplits > 0
        @test r64.handover_stats !== nothing
        @test r64.handover_stats.second + r64.handover_stats.searched + r64.handover_stats.twins >
            0
        @test r64.counts == [count(==(j), r64.assignments) for j in 1:40]
        @test is_mean_of_members(r64.centers, X64, r64.assignments; rtol = 1.0e-10)
    end
end
