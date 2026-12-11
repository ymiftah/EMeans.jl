using EMeans: normalize_columns!
using JLArrays: JLArray
using LinearAlgebra: norm, normalize
using Statistics: mean

unit_columns(A) = A ./ sqrt.(sum(abs2, A; dims=1))

@testset "spherical mode" begin
    rng = MersenneTwister(50)
    X = unit_columns(
        randn(rng, Float32, 6, 3000) .+
        2 .* repeat(randn(rng, Float32, 6, 15); inner=(1, 200)),
    )
    n = size(X, 2)

    @testset "normalize_columns!" begin
        A = Float32[3 0 1.0f30 1.0f-30; 4 0 1.0f30 0]
        out = normalize_columns!(similar(A), A)
        @test out[:, 1] ≈ [0.6f0, 0.8f0]
        @test out[:, 2] == [0, 0]                     # zero stays zero
        @test out[:, 3] ≈ fill(sqrt(0.5f0), 2)        # squaring would overflow
        @test out[:, 4] ≈ [1, 0]                      # squaring would underflow
        @test normalize_columns!(A, A) == out         # in place
        @test Array(normalize_columns!(JLArray(zero(out)), JLArray(out))) ≈ out
    end

    @testset "assign" begin
        C = unit_columns(randn(rng, Float32, 6, 20))
        similarity = C' * X
        expected = [argmax(view(similarity, :, i)) for i in 1:n]
        labels, sims = assign(C, X; spherical=true)
        @test labels == expected
        @test sims ≈ [similarity[expected[i], i] for i in 1:n]
        @test all(<=(1 + 1.0f-5), sims)
        # The largest inner product is not the nearest centroid once norms differ.
        scaled = C .* reshape(Float32.(range(0.5, 3; length=20)), 1, :)
        by_product, _ = assign(scaled, X; spherical=true)
        @test by_product == [argmax(view(scaled' * X, :, i)) for i in 1:n]
        @test by_product != assign(scaled, X)[1]
        # Ties go to the lowest label; kernels agree with host code.
        D = hcat(C[:, 2], C)
        @test assign(D, D; spherical=true)[1][3] == 1
        for (centers, data, kernels) in ((C, X, true), (JLArray(C), JLArray(X), false))
            l, s = assign(centers, data; spherical=true, kernels)
            @test Array(l) == labels
            @test Array(s) ≈ sims
        end
    end

    @testset "one full batch with alpha 1 is a spherical Lloyd iteration" begin
        C0 = 3 .* X[:, 1:12]                         # not unit: begin! normalises
        r = emeans(
            X, 12; init=C0, batch_size=n, alpha0=1, nepochs=1, revival=:none, spherical=true
        )
        labels, _ = assign(X[:, 1:12], X; spherical=true)
        for j in 1:12
            members = findall(==(j), labels)
            @test r.centers[:, j] ≈ normalize(vec(mean(X[:, members]; dims=2))) rtol = 1e-4
        end
        @test assignments(r) == labels
    end

    @testset "emeans" begin
        r = emeans(X, 15; spherical=true, rng=MersenneTwister(1))
        @test r.spherical
        @test all(c -> isapprox(norm(c), 1; atol=1e-5), eachcol(r.centers))
        labels = assignments(r)
        @test sum(counts(r)) == n
        # Closing: each centroid is the direction of the mean of its points.
        for j in 1:15
            members = findall(==(j), labels)
            isempty(members) && continue
            @test r.centers[:, j] ≈ normalize(vec(mean(X[:, members]; dims=2))) rtol = 1e-3
        end
        # The objective of a pass is Σ (2 − 2⟨x, c⟩), which for unit vectors is
        # the squared distance: between 0 and 4 per point, and it decreases.
        @test all(o -> 0 <= o <= 4n, r.objective)
        @test r.objective[end] < r.objective[1]
        new_labels, sims = assign(r, X)              # similarities, not distances
        @test maximum(sims) <= 1 + 1.0f-5
        cosine_cost = sum(2 .- 2 .* Float64.(sims))
        @test cosine_cost <= r.objective[end]
        @test cosine_cost ≈ sum(Float64, assign(r.centers, X)[2]) rtol = 1e-4
        @test !emeans(X, 15; rng=MersenneTwister(1)).spherical

        # Better than a Euclidean clustering judged on the cosine objective.
        euclid = emeans(X, 15; rng=MersenneTwister(1))
        directions = unit_columns(euclid.centers)
        @test cosine_cost <=
            1.02 * sum(2 .- 2 .* Float64.(assign(directions, X; spherical=true)[2]))
    end

    @testset "revival and backends" begin
        for revival in (:cost, 0.1, :none), nepochs in (1, 3)
            host = emeans(X, 15; spherical=true, revival, nepochs, rng=MersenneTwister(2))
            device = emeans(
                JLArray(X), 15; spherical=true, revival, nepochs, rng=MersenneTwister(2)
            )
            @test assignments(device) == assignments(host)
            @test Array(device.centers) ≈ host.centers rtol = 1e-4
            @test device.objective ≈ host.objective rtol = 1e-5
            @test sum(counts(host)) == n
        end
        # A centroid started far from every point is revived.
        init = hcat(X[:, 1:14], -vec(mean(X; dims=2)))
        r = emeans(X, 15; init, spherical=true, rng=MersenneTwister(3))
        @test r.nsplits >= 1
        @test all(j -> count(==(j), assign(r, X)[1]) > 0, 1:15)
    end

    @testset "caller-driven loop" begin
        seed = 4
        r = emeans(X, 15; spherical=true, rng=MersenneTwister(seed), closing_handover=false)
        rng2 = MersenneTwister(seed)
        init = Clustering.initseeds(:rand, X, 15; rng=rng2)
        st = EmeansState(6, 15, n; spherical=true, rng=Random.Xoshiro(rand(rng2, UInt64)))
        begin!(st, X[:, init])
        batch_size = st.recipe.batch_size
        for rows in st.recipe.epoch_rows
            order = randperm(rng2, n)
            for first in 1:batch_size:rows
                step!(st, X[:, order[first:min(first + batch_size - 1, rows)]])
            end
            end_epoch!(st)
        end
        @test finalize!(st) == r.centers
    end
end

@testset "max_points_per_centroid" begin
    rng = MersenneTwister(60)
    X =
        randn(rng, Float32, 5, 4000) .+
        6 .* repeat(randn(rng, Float32, 5, 10); inner=(1, 400))
    n = size(X, 2)
    r = emeans(X, 10; max_points_per_centroid=50, rng=MersenneTwister(1))
    labels = assignments(r)
    @test r.recipe.n == 500                          # the recipe is for the subset
    @test count(>(0), labels) == 500
    @test count(==(0), labels) == n - 500
    @test sum(counts(r)) == 500
    @test counts(r) == [count(==(j), labels) for j in 1:10]
    for j in 1:10                                    # only the subset was trained on
        members = findall(==(j), labels)
        isempty(members) && continue
        @test r.centers[:, j] ≈ vec(mean(X[:, members]; dims=2)) rtol = 1e-3
    end
    # A subset still gives a usable clustering of the whole data.
    full = emeans(X, 10; rng=MersenneTwister(1))
    cost(result) = sum(Float64, assign(result, X)[2])
    @test cost(r) < 1.5 * cost(full)

    # Not binding: nothing changes.
    loose = emeans(X, 10; max_points_per_centroid=400, rng=MersenneTwister(1))
    @test loose.centers == full.centers
    @test assignments(loose) == assignments(full)

    different = emeans(X, 10; max_points_per_centroid=50, rng=MersenneTwister(2))
    @test findall(>(0), assignments(different)) != findall(>(0), labels)
    @test_throws ArgumentError emeans(X, 10; max_points_per_centroid=0)
    @test_throws ArgumentError KmeansResult(r, X)    # some points have no label

    device = emeans(JLArray(X), 10; max_points_per_centroid=50, rng=MersenneTwister(1))
    @test assignments(device) == labels
    @test Array(device.centers) ≈ r.centers rtol = 1e-4
end
