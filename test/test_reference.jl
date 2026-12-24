# Whole training runs against the faiss reference: the same points, initial
# centroids and random draws must give the same labels, the same revivals and
# the same centroids up to rounding. The golden values come from
# reference/dump_training.py.

using EMeans: train!
using KernelAbstractions: KernelAbstractions

"Replays the random draws of the reference: visiting orders, then donors."
mutable struct ReplayRNG <: AbstractRNG
    const orders::Vector{Vector{Int}}
    const uniforms::Vector{Float64}
end
Random.randperm(rng::ReplayRNG, ::Integer) = popfirst!(rng.orders)
Base.rand(rng::ReplayRNG) = popfirst!(rng.uniforms)
# The state draws its initial axes; the replay then overwrites them.
Random.randn(::ReplayRNG, ::Type{Float64}, d::Integer, k::Integer) = ones(d, k)

const REFERENCE_CASES = (
    cost = (nepochs = 3, batch_size = 24),
    cost_partial = (nepochs = 0.75, batch_size = 16),
    cost_fractional = (nepochs = 1.4, batch_size = 32),
    cost_restart = (nepochs = 1, batch_size = 16, closing_handover = false),
    cost_replace = (nepochs = 2, batch_size = 80, alpha0 = 1.0),
    mass = (nepochs = 2, batch_size = 24, revival = 0.4),
    none = (nepochs = 2, batch_size = 24, revival = :none),
    spherical = (nepochs = 1, batch_size = 16, spherical = true),
    balanced = (nepochs = 6, batch_size = 60),
    balanced_largest =
        (nepochs = 4, batch_size = 50, donor_rule = :largest, unused_threshold = 0.5),
    balanced_split =
        (nepochs = 4, batch_size = 50, inplace_quantile = nothing, unused_threshold = 0.5),
    balanced_band = (
        nepochs = 4, batch_size = 50, lower_factor = 0.7, upper_factor = 1.3, u = 0.1,
        cap_anneal = false, cap_factor = 1.2, unused_threshold = 0.5,
    ),
)

"The golden arrays, as `golden[case][name]`."
function read_golden(path)
    golden = Dict{String, Dict{String, Array{Float64}}}()
    for line in eachline(path)
        name, key, shape, text = split(line, '\t')
        values = parse.(Float64, split(text))
        get!(Dict{String, Array{Float64}}, golden, name)[key] =
            reshape(values, Tuple(parse.(Int, split(shape, ','))))
    end
    return golden
end

@testset "training runs of the reference on $(DEVICE.name)" begin
    golden = read_golden(joinpath(@__DIR__, "reference", "training_golden.tsv"))
    orders = Int.(golden["data"]["orders"])
    init = vec(Int.(golden["data"]["init"]))
    close(a, b) = isapprox(a, b; rtol = 1.0e-5)
    @testset "$name, $place" for (name, options) in pairs(REFERENCE_CASES),
            (place, to_place, kernels, chunk_size) in (
                ("host", identity, false, nothing),
                ("host, chunks of 7", identity, false, 7),
                ("host kernels", identity, true, nothing),
                ("device", DEVICE.array, false, nothing),
            )
        expected = golden[String(name)]
        is_balanced = startswith(String(name), "balanced")
        is_spherical = get(options, :spherical, false)
        points = Float32.(golden["data"][is_spherical ? "unit_points" : "points"])
        d, n = size(points)
        k = length(init)
        X = to_place(points)
        rng = ReplayRNG([orders[:, pass] for pass in axes(orders, 2)], copy(vec(expected["uniforms"])))
        settings = (; chunk_size, kernels, backend = KernelAbstractions.get_backend(X), rng)
        result = if is_balanced
            st = BalancedEmeansState(d, k, n; options..., settings...)
            train!(st, X, points[:, init], nothing, rng, true, chunk_size, kernels, :none)
        else
            handover = get(options, :closing_handover, true)
            st = EmeansState(d, k, n; Base.structdiff(options, (; closing_handover = 0))..., settings...)
            haskey(expected, "axes") && copyto!(st.cluster_axes, to_place(Float32.(expected["axes"])))
            train!(st, X, points[:, init], nothing, rng, true, handover, :none)
        end
        @test isempty(rng.uniforms)
        @test result.nsplits == expected["nsplits"][1]
        @test result.assignments == vec(expected["labels"])
        @test close(Array(result.centers), expected["centroids"])
        @test close(result.objective, vec(expected["objective"]))
        @test close([stat.imbalance for stat in result.stats], vec(expected["imbalance"]))
        if is_balanced
            @test close(result.bias, vec(expected["bias"]))
            @test result.ninplace == expected["ninplace"][1]
            caps = result.cap_stats
            @test [caps.steps, caps.moved, caps.evicted, caps.rounds, caps.left_over] ==
                vec(expected["cap"])
        elseif haskey(expected, "handover")
            @test [result.handover_stats.second, result.handover_stats.searched] ==
                vec(expected["handover"])
        end
    end
end
