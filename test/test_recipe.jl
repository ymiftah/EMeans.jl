using EMeans: round_power_of_two, step_law, resolve_batch_law, batch_law_size, epoch_rows

# Floats are compared to a relative tolerance, not exactly: `^` and `cos` may
# differ from Python's by an ulp.
const RTOL = 1e-12

parse_optional(T, field) = field == "-" ? nothing : parse(T, field)
parse_list(T, field) = [parse(T, x) for x in split(field, ',')]

@testset "round_power_of_two" begin
    @test round_power_of_two(0.3) == 1
    @test round_power_of_two(1) == 1
    @test round_power_of_two(2) == 2
    @test round_power_of_two(3) == 4       # 3/2 == 4/3 is false: 1.5 > 1.33
    @test round_power_of_two(2.8) == 2     # below the geometric mean 2.83
    @test round_power_of_two(2.9) == 4
    @test round_power_of_two(1024) == 1024
    @test round_power_of_two(1e9) == 2^30
end

@testset "epoch_rows" begin
    @test epoch_rows(100, 1) == [100]
    @test epoch_rows(100, 3) == [100, 100, 100]
    @test epoch_rows(100, 2.5) == [100, 50, 100]   # partial pass before the last
    @test epoch_rows(100, 0.3) == [30]
    @test epoch_rows(100, 1.001) == [100]          # remainder rounds to zero
    @test epoch_rows(5, 1.5) == [2, 5]             # 2.5 rounds to even
    @test epoch_rows(7, 1.5) == [4, 7]             # 3.5 rounds to even
end

@testset "batch law" begin
    @test resolve_batch_law(:auto, 16) === :quality
    @test resolve_batch_law(:auto, 17) === :throughput
    @test resolve_batch_law(:throughput, 2) === :throughput
    @test_throws ArgumentError resolve_batch_law(:fast, 2)
    # The quality law's coefficient is one eighth of the throughput law's.
    @test batch_law_size(10^7, 1000, 5, :throughput) ==
        8 * batch_law_size(10^7, 1000, 5, :quality)
    # Caps differ: a power of two near n/2, or exactly n ÷ 2.
    @test batch_law_size(1000, 10, 2500, :throughput) == 512
    @test batch_law_size(1000, 10, 2500, :quality) == 500
    @test batch_law_size(1, 1, 5, :quality) == 1
end

@testset "step law" begin
    @test step_law(10^6, 1000, 5, 1) == 1e-4       # clamped below
    @test step_law(1000, 1, 1, 1000) == 1.0        # clamped above
    @test 1e-4 < step_law(10^6, 1000, 5, 8192) < 1
end

@testset "schedule" begin
    @test scheduled_alpha(0.5, 0, 100) == 0.5
    @test scheduled_alpha(0.5, 100, 100) ≈ 0.05 rtol = RTOL
    @test scheduled_alpha(0.5, 1000, 100) ≈ 0.05 rtol = RTOL   # past the end
    @test scheduled_alpha(0.5, 50, 100) ≈ 0.5 * 0.55 rtol = RTOL
    @test scheduled_alpha(0.5, 100, 100; min_factor=0) ≈ 0 atol = 1e-15
    @test scheduled_alpha(0.5, 0, 0) == 0.5                    # no step at all
    alphas = [scheduled_alpha(0.3, s, 40) for s in 0:40]
    @test issorted(alphas; rev=true)
end

@testset "Recipe" begin
    r = Recipe(200_000, 64, 500)
    @test r.batch_law === :throughput
    @test ispow2(r.batch_size)
    @test r.epoch_rows == fill(200_000, 5)
    @test r.total_steps == sum(r.epoch_steps) == 5 * r.steps_per_pass
    @test !r.alpha0_given
    @test scheduled_alpha(r, 0) == r.alpha0
    @test scheduled_alpha(r, r.total_steps) ≈ 0.1 * r.alpha0 rtol = RTOL

    # A given batch size keeps the step law; the law is then not recorded.
    r = Recipe(200_000, 64, 500; batch_size=8192)
    @test r.batch_size == 8192
    @test r.batch_law === nothing
    @test r.alpha0 == step_law(200_000, 500, 5, 8192)
    @test Recipe(100, 4, 10; batch_size=8192).batch_size == 100

    r = Recipe(200_000, 64, 500; batch_size=8192, alpha0=0.05)
    @test r.alpha0 == 0.05
    @test r.alpha0_given

    # The last batch of a pass is the remainder.
    r = Recipe(1000, 4, 10; batch_size=300, nepochs=1.5)
    @test r.epoch_rows == [500, 1000]
    @test r.epoch_steps == [2, 4]
    @test r.steps_per_pass == 4

    @test_throws ArgumentError Recipe(0, 4, 10)
    @test_throws ArgumentError Recipe(100, 0, 10)
    @test_throws ArgumentError Recipe(100, 4, 0)
    @test_throws ArgumentError Recipe(100, 4, 10; nepochs=0)
    @test_throws ArgumentError Recipe(100, 4, 10; nepochs=Inf)
    @test_throws ArgumentError Recipe(100, 4, 10; nepochs=0.001)   # visits no point
    @test_throws ArgumentError Recipe(100, 4, 10; batch_law=:fast)
    @test_throws ArgumentError Recipe(100, 4, 10; batch_size=0)
    @test_throws ArgumentError Recipe(100, 4, 10; alpha0=0)
end

# Values dumped from the Python reference by test/reference/dump_recipe.py.
@testset "golden values" begin
    path = joinpath(@__DIR__, "reference", "recipe_golden.tsv")
    lines = readlines(path)
    header = split(lines[1], '\t')
    column = Dict(name => i for (i, name) in enumerate(header))
    @test length(lines) > 100
    mismatches = String[]
    for line in lines[2:end]
        f = split(line, '\t')
        get_field(name) = f[column[name]]
        n = parse(Int, get_field("n"))
        d = parse(Int, get_field("d"))
        k = parse(Int, get_field("k"))
        nepochs = parse(Float64, get_field("nepochs"))
        r = Recipe(
            n,
            d,
            k;
            nepochs,
            batch_law=Symbol(get_field("batch_law")),
            batch_size=parse_optional(Int, get_field("batch_size_in")),
            alpha0=parse_optional(Float64, get_field("alpha0_in")),
        )
        law = get_field("law") == "-" ? nothing : Symbol(get_field("law"))
        probes = parse_list(Float64, get_field("alphas"))
        ok =
            r.batch_law === law &&
            r.batch_size == parse(Int, get_field("batch_size")) &&
            isapprox(r.alpha0, parse(Float64, get_field("alpha0")); rtol=RTOL) &&
            r.epoch_rows == parse_list(Int, get_field("epoch_rows")) &&
            r.epoch_steps == parse_list(Int, get_field("epoch_steps")) &&
            r.steps_per_pass == parse(Int, get_field("steps_per_pass")) &&
            r.total_steps == parse(Int, get_field("total_steps")) &&
            all(
                isapprox(scheduled_alpha(r, Int(step)), alpha; rtol=RTOL) for
                (step, alpha) in Iterators.partition(probes, 2)
            )
        ok || push!(mismatches, line)
    end
    @test isempty(mismatches)
    isempty(mismatches) || @info "first mismatch" first(mismatches)
end
