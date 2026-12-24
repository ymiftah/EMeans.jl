# Benchmark of EMeans.jl on a GPU against the threaded host code.
#
#     julia --project=benchmark/gpu -t 4 benchmark/gpu/run.jl OUTDIR [DEVICE]
#
# DEVICE is the GPU package, Metal by default (CUDA, AMDGPU or oneAPI work
# once added to the active environment). Writes `<device>.tsv` to OUTDIR:
# for each dataset of benchmark/run.jl, the time and the sum of squared
# distances (SSE) of `emeans` (5 passes, both batch laws), `emeans_balanced`
# and `assign`, on the host and on the device; and `<device>_stages.tsv`, the
# time of one block of points through each stage of a pass. Every run starts
# from the same points and seeds as benchmark/run.jl.
using EMeans
using EMeans:
    KernelWorkspace,
    AssignWorkspace,
    load_points!,
    assign_block!,
    accumulate_loaded!,
    column_norms!
using KernelAbstractions: KernelAbstractions as KA
using LinearAlgebra: BLAS, mul!
using Random

include("../common.jl")

const ARRAY_TYPES = Dict(
    "Metal" => :MtlArray, "CUDA" => :CuArray, "AMDGPU" => :ROCArray, "oneAPI" => :oneArray
)

"The array type of the GPU package `name`, loaded."
function device_array(name)
    mod = Base.require(Main, Symbol(name))
    return getproperty(mod, ARRAY_TYPES[name])
end

"Best time of `repeats` runs of `f`, which ends with the device synchronized."
function timed_sync(f, repeats, backend)
    return timed(repeats) do
        result = f()
        KA.synchronize(backend)
        return result
    end
end

"SSE of `distances`, which may be on the device."
sse_of(distances) = sum(Float64, Array(distances))

"Time of a pass through each stage, host and device, in milliseconds."
function stages(Device, data, m)
    (; d, k, n) = data
    m = min(m, n)
    rng = MersenneTwister(1)
    X = randn(rng, Float32, d, n)
    C = X[:, 1:k]
    unit = randn(rng, Float32, d, k)
    index = randperm(rng, n)
    norms = column_norms!(zeros(Float32, k), C)
    Xd, Cd, ud, nd = Device(X), Device(C), Device(unit), Device(norms)
    backend = KA.get_backend(Xd)
    ws = KernelWorkspace{Float32}(backend, d, k, m)
    hs = AssignWorkspace{Float32}(d, k, m)
    zeros_on(b, dims...) = KA.zeros(b, Float32, dims...)
    dev = (
        zeros_on(backend, d, k),
        zeros_on(backend, k),
        zeros_on(backend, d, k),
        zeros_on(backend, k),
    )
    host = (
        zeros(Float32, d, k), zeros(Float32, k), zeros(Float32, d, k), zeros(Float32, k),
    )
    sync() = KA.synchronize(backend)
    # The stages queue their kernels: wait for them before stopping the clock.
    run_load(w, x) = () -> (load_points!(w, x, index, 1, m); sync())
    run_assign(w, c, cn) = () -> assign_block!(w, m, c, cn; second = true)
    # Both workspaces keep the inner products point-major: chunk × centroids.
    run_product(w, c) = () -> (mul!(view(w.gram, 1:m, :), view(w.rows, :, 1:m)', c); sync())
    function run_accumulate(w, s, c, u)
        return () -> (accumulate_loaded!(w, m, s[1], s[2], s[3], c, u, s[4]); sync())
    end
    steps = (
        ("load", run_load(hs, X), run_load(ws, Xd)),
        ("product", run_product(hs, C), run_product(ws, Cd)),
        ("assign", run_assign(hs, C, norms), run_assign(ws, Cd, nd)),
        ("accumulate", run_accumulate(hs, host, C, unit), run_accumulate(ws, dev, Cd, ud)),
    )
    best(f) = minimum(_ -> (@elapsed f()), 1:30)
    for (_, h, g) in steps         # compile, and fill the labels
        h()
        g()
    end
    times = Dict(name => (best(h), best(g)) for (name, h, g) in steps)
    # `assign_block!` is the product and the selection of the nearest centroids.
    # The host alternates the two tile by tile, in less time than the single
    # product measured here may take: its selection then shows as 0.
    return [
        ("load", times["load"]...),
        ("product", times["product"]...),
        ("select", max.(times["assign"] .- times["product"], 0)...),
        ("accumulate", times["accumulate"]...),
    ]
end

function main(outdir, device = "Metal")
    BLAS.set_num_threads(Threads.nthreads())
    mkpath(outdir)
    Device = device_array(device)
    return Base.invokelatest(run, outdir, Device, lowercase(device))
end

function run(outdir, Device, prefix = "metal")
    backend = KA.get_backend(Device(zeros(Float32, 1)))
    results = open(joinpath(outdir, "$(prefix).tsv"), "w")
    println(results, "dataset\tmethod\thost_seconds\tdevice_seconds\thost_sse\tdevice_sse")
    function report(dataset, method, host_seconds, device_seconds, host_sse, device_sse)
        line = join(
            (
                dataset,
                method,
                round(host_seconds; digits = 3),
                round(device_seconds; digits = 3),
                host_sse,
                device_sse,
            ),
            '\t',
        )
        println(results, line)
        flush(results)
        return println(line)
    end
    # Compile everything once on a small problem.
    warm = randn(MersenneTwister(0), Float32, 8, 4000)
    for data in (warm, Device(warm))
        emeans(data, 16)
        emeans_balanced(data, 16)
        assign(Device(warm[:, 1:16]), data)
    end
    # The stages first: a device that has been busy for minutes may run slower.
    stage_rows = Tuple[]
    for data in DATASETS
        for (stage, h, g) in stages(Device, data, 16384)
            push!(stage_rows, (data.name, data.d, data.k, stage, h, g))
        end
    end
    for data in DATASETS
        (; name, d, n, k) = data
        X = mixture(MersenneTwister(1), d, n, data.components, data.spread)
        Xd = Device(X)
        init = randperm(MersenneTwister(2), n)[1:k]
        host_result = nothing
        for law in (:throughput, :quality)
            run_on(data) =
                () ->
            emeans(data, k; nepochs = 5, batch_law = law, init, rng = MersenneTwister(3))
            th, rh = timed_sync(run_on(X), 2, KA.CPU())
            td, rd = timed_sync(run_on(Xd), 2, backend)
            law === :throughput && (host_result = rh)
            report(
                name,
                "emeans-$law-5",
                th,
                td,
                sse_of(assign(rh.centers, X)[2]),
                sse_of(assign(rd.centers, Xd)[2]),
            )
        end
        recipe_run(data) = () -> emeans_balanced(data, k; init, rng = MersenneTwister(3))
        th, rh = timed_sync(recipe_run(X), 2, KA.CPU())
        td, rd = timed_sync(recipe_run(Xd), 2, backend)
        report(
            name, "balanced-25", th, td, sse_of(assign(rh, X)[2]), sse_of(assign(rd, Xd)[2])
        )
        centers = host_result.centers
        centers_d = Device(centers)
        th, rh = timed_sync(() -> assign(centers, X), 2, KA.CPU())
        td, rd = timed_sync(() -> assign(centers_d, Xd), 2, backend)
        report(name, "assign", th, td, sse_of(rh[2]), sse_of(rd[2]))
    end
    close(results)
    open(joinpath(outdir, "$(prefix)_stages.tsv"), "w") do io
        header = "dataset\td\tk\tstage\thost_ms\tdevice_ms"
        println(io, header)
        println(header)
        for (name, d, k, stage, h, g) in stage_rows
            line = join(
                (name, d, k, stage, round(1.0e3h; digits = 3), round(1.0e3g; digits = 3)), '\t'
            )
            println(io, line)
            println(line)
        end
    end
    return nothing
end

main(get(ARGS, 1, "benchmark-results"), get(ARGS, 2, "Metal"))
