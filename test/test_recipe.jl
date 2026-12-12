# The recipe: batch law, step law, pass budget and schedule.
# Mirrors TestEmeansRecipe of faiss tests/test_e_means.py.
using EMeans: batch_law_size, step_law, resolve_batch_law, epoch_rows

@testset "recipe" begin
    @testset "fractional epoch rounding" begin
        @test epoch_rows(10_000_000_000, 1.9999999995) == [9_999_999_995, 10_000_000_000]
        @test epoch_rows(3, 1.5) == [2, 3]          # 1.5 rounds to even
        @test epoch_rows(5, 1.5) == [2, 5]          # 2.5 rounds to even
        @test epoch_rows(3, 1.01) == [3]            # the remainder rounds to zero
    end

    @testset "reference values" begin
        cases = (
            (1_000_000, 16_384, :throughput, 262_144, 1.0),
            (1_000_000, 16_384, :quality, 32_768, 0.184342997002089),
            (100_000_000, 262_144, :throughput, 33_554_432, 1.0),
            (100_000_000, 262_144, :quality, 4_194_304, 0.5780885882773531),
        )
        for (n, k, batch_law, batch_size, alpha0) in cases
            r = Recipe(n, 64, k; nepochs = 25, batch_law)
            @test (r.batch_law, r.batch_size) == (batch_law, batch_size)
            @test r.alpha0 ≈ alpha0 rtol = 1.0e-7
        end
        # The caps of the two laws differ: a power of two near n / 2, or n ÷ 2.
        @test batch_law_size.(1000, 10, 2500, [:throughput, :quality]) == [512, 500]
    end

    @testset "golden values" begin
        # Dumped from the Python reference by test/reference/dump_recipe.py.
        # Floats may differ from Python's by an ulp of `^` and `cos`.
        optional(T, field) = field == "-" ? nothing : parse(T, field)
        list(T, field) = [parse(T, x) for x in split(field, ',')]
        lines = readlines(joinpath(@__DIR__, "reference", "recipe_golden.tsv"))
        column = Dict(name => i for (i, name) in enumerate(split(lines[1], '\t')))
        mismatches = filter(lines[2:end]) do line
            fields = split(line, '\t')
            f(name) = fields[column[name]]
            r = Recipe(
                parse(Int, f("n")),
                parse(Int, f("d")),
                parse(Int, f("k"));
                nepochs = parse(Float64, f("nepochs")),
                batch_law = Symbol(f("batch_law")),
                batch_size = optional(Int, f("batch_size_in")),
                alpha0 = optional(Float64, f("alpha0_in")),
            )
            law = f("law") == "-" ? nothing : Symbol(f("law"))
            return !(
                r.batch_law === law &&
                    r.batch_size == parse(Int, f("batch_size")) &&
                    isapprox(r.alpha0, parse(Float64, f("alpha0")); rtol = 1.0e-12) &&
                    r.epoch_rows == list(Int, f("epoch_rows")) &&
                    r.epoch_steps == list(Int, f("epoch_steps")) &&
                    r.steps_per_pass == parse(Int, f("steps_per_pass")) &&
                    r.total_steps == parse(Int, f("total_steps")) &&
                    all(
                    isapprox(scheduled_alpha(r, Int(step)), alpha; rtol = 1.0e-12) for
                        (step, alpha) in Iterators.partition(list(Float64, f("alphas")), 2)
                )
            )
        end
        @test length(lines) > 100 && isempty(mismatches)
    end

    @testset "batch size alone takes the step law" begin
        r = Recipe(1_000_000, 64, 16_384; nepochs = 3, batch_law = :throughput, batch_size = 8192)
        @test r.batch_size == 8192
        @test r.batch_law === nothing               # a given batch records no law
        @test !r.alpha0_given
        @test r.alpha0 == step_law(1_000_000, 16_384, 3, 8192)
        given = Recipe(32, 2, 4; nepochs = 1, batch_size = 8, alpha0 = 0.05)
        @test given.alpha0_given && given.alpha0 == 0.05
    end

    @testset "auto batch law" begin
        @test resolve_batch_law.(:auto, [2, 16, 17, 1024]) ==
            [:quality, :quality, :throughput, :throughput]
        @test resolve_batch_law(:throughput, 2) === :throughput
        @test resolve_batch_law(:quality, 128) === :quality
    end

    @testset "recipe records resolved defaults" begin
        low = Recipe(2048, 2, 4; nepochs = 2)
        @test low.batch_law === :quality
        @test low.batch_size == Recipe(2048, 2, 4; nepochs = 2, batch_law = :quality).batch_size
        high = Recipe(2048, 32, 4; nepochs = 2)
        @test high.batch_law === :throughput
        @test high.batch_size > low.batch_size
    end

    @testset "default nepochs and derived metadata" begin
        @test Recipe(32, 2, 4).epoch_rows == fill(32, 5)
        r = Recipe(31, 4, 3; nepochs = 3)
        @test r.steps_per_pass == cld(31, r.batch_size)
        @test r.total_steps == 3 * r.steps_per_pass
        # The last batch of a pass is the remainder.
        r = Recipe(1000, 4, 10; batch_size = 300, nepochs = 1.5)
        @test (r.epoch_rows, r.epoch_steps, r.total_steps) == ([500, 1000], [2, 4], 6)
    end

    @testset "schedule uses logical steps" begin
        @test scheduled_alpha(0.4, 0, 10) == 0.4
        @test scheduled_alpha(0.4, 10, 10) ≈ 0.04
        @test scheduled_alpha(0.4, 9, 10) ≈ 0.04880982706687237
        r = Recipe(1000, 4, 10; batch_size = 300, alpha0 = 0.4)
        @test scheduled_alpha(r, r.total_steps) ≈ 0.04
    end

    @testset "invalid arguments" begin
        for (n, k, kwargs) in (
                (0, 10, (;)),
                (100, 0, (;)),
                (100, 10, (; nepochs = 0)),
                (100, 10, (; nepochs = Inf)),
                (100, 10, (; nepochs = 0.001)),           # visits no point
                (100, 10, (; batch_law = :fast)),
                (100, 10, (; batch_size = 0)),
                (100, 10, (; alpha0 = 0)),
            )
            @test_throws ArgumentError Recipe(n, 4, k; kwargs...)
        end
        @test_throws ArgumentError Recipe(100, 0, 10)
    end
end
