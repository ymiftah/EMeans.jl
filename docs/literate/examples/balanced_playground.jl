# # Balanced e-means playground
#
# This page is a static version of the interactive browser demo
# [e-means-balanced vs Lloyd k-means, in 2-D](https://e-means.github.io/balanced-playground.html).
# The demo trains Lloyd's k-means and balanced e-means on 2-D synthetic
# distributions and shows, side by side, the cells, the cluster sizes, and how
# the loss and the imbalance change during training. Here the same experiment
# is run with `EMeans.jl`: [`emeans_balanced`](@ref) for balanced e-means,
# `Clustering.kmeans` for Lloyd, and the stepwise API
# ([`BalancedEmeansState`](@ref)) to look inside the training.
#
# Balanced e-means gives every cluster `j` a bias `b_j` and sends a point `x`
# to the cluster that minimises `‖x − c_j‖² − b_j`. After each batch, the bias
# of a cluster that received more than its share goes down and the bias of a
# cluster that received less goes up (a gradient step on the dual of the
# balanced-assignment problem). The boundary between two cells is therefore
# still a straight line, but it is shifted away from the bisector of the two
# centroids: a *power diagram* instead of a Voronoi diagram.
#
# The script needs `CairoMakie`, `Clustering`, `EMeans`, `Random` and
# `Statistics`.

using CairoMakie, Clustering, EMeans, Random, Statistics
CairoMakie.activate!(; type="png", px_per_unit=1.5) #hide
set_theme!(; fontsize=12, Axis=(; xgridvisible=false, ygridvisible=false)) #hide

# ## The datasets
#
# The demo offers nine presets, each with its default number of clusters `k`.
# The generators below follow the demo's definitions (the random streams
# differ from the JavaScript ones, so the clouds are the same distributions,
# not the same points). All of them live in a window of about 10×10 units.

struct Preset
    key::Symbol
    label::String
    k::Int
end

const PRESETS = [
    Preset(:grid16, "16 blobs on a grid", 16),
    Preset(:blobs_equal, "8 equal blobs on a circle", 8),
    Preset(:checkerboard, "Checkerboard", 16),
    Preset(:uniform_blocks, "4 separated squares", 8),
    Preset(:blocks_big_small, "A big and a small square", 16),
    Preset(:moons, "Two moons", 8),
    Preset(:spiral, "Spiral", 16),
    Preset(:grid64, "64 blobs on a grid", 32),
    Preset(:checker32, "Fine checkerboard", 32),
]
preset(key) = PRESETS[findfirst(p -> p.key === key, PRESETS)]

"Draw `n` points of a preset as the columns of a `2×n` matrix."
function generate(key::Symbol, n::Integer, rng::AbstractRNG)
    X = Matrix{Float64}(undef, 2, n)
    function blobs!(centers, s)
        for i in 1:n
            c = centers[rand(rng, eachindex(centers))]
            X[1, i] = c[1] + s * randn(rng)
            X[2, i] = c[2] + s * randn(rng)
        end
    end
    function uniform!(draw)
        for i in 1:n
            X[1, i], X[2, i] = draw()
        end
    end
    if key === :grid16
        blobs!([((a - 1.5) * 3, (b - 1.5) * 3) for a in 0:3 for b in 0:3], 0.4)
    elseif key === :grid64
        blobs!([((a - 3.5) * 1.2, (b - 3.5) * 1.2) for a in 0:7 for b in 0:7], 0.16)
    elseif key === :blobs_equal
        blobs!([(4cospi(j / 4), 4sinpi(j / 4)) for j in 0:7], 0.4)
    elseif key === :checkerboard        # 8 squares of side 2 on a 4×4 board
        uniform!() do
            c = rand(rng, 0:7)
            row, col = c ÷ 2, 2 * (c % 2) + (c ÷ 2) % 2
            return (-4 + 2col + 2rand(rng), -4 + 2row + 2rand(rng))
        end
    elseif key === :checker32           # 32 unit squares on an 8×8 board
        uniform!() do
            c = rand(rng, 0:31)
            row, col = c ÷ 4, 2 * (c % 4) + (c ÷ 4) % 2
            return (-4 + col + rand(rng), -4 + row + rand(rng))
        end
    elseif key === :uniform_blocks      # 4 separated squares of side 3
        uniform!() do
            q = rand(rng, 0:3)
            return (
                (isodd(q) ? 2.5 : -2.5) + 3rand(rng) - 1.5,
                (q >= 2 ? 2.5 : -2.5) + 3rand(rng) - 1.5,
            )
        end
    elseif key === :blocks_big_small    # 80 % of the points in the big square
        uniform!() do
            return if rand(rng) < 0.8
                (-5 + 6rand(rng), -3 + 6rand(rng))
            else
                (2.5 + 3rand(rng), -1.5 + 3rand(rng))
            end
        end
    elseif key === :moons
        uniform!() do
            t, up = π * rand(rng), rand(rng) < 0.5
            x, y = up ? (cos(t), sin(t)) : (1 - cos(t), 0.5 - sin(t))
            return (3 * (x - 0.5 + 0.08randn(rng)), 3 * (y - 0.25 + 0.08randn(rng)))
        end
    elseif key === :spiral              # two arms, denser towards the centre
        uniform!() do
            t = 3π * sqrt(rand(rng))
            arm = rand(rng) < 0.5 ? 0.0 : π
            r = 0.45t
            return (r * cos(t + arm) + 0.15randn(rng), r * sin(t + arm) + 0.15randn(rng))
        end
    else
        throw(ArgumentError("unknown preset $key"))
    end
    return X
end

# ## The controls of the demo
#
# The demo has controls for the shape, `k`, `n` (5 000, 20 000 or 50 000), the
# seed, the number of *training* epochs (default 15), the number of *polish*
# epochs (default 10, centroids frozen and only the biases move), the bias
# rate `u` (default 0.02) and the batch size `B`. Below, `fit` is the same
# experiment as a function with the same defaults: `n = 20 000` points
# (the demo evaluates on a second draw of 20 000 held-out points as well), the
# same random initial centroids for both methods, 25 passes for Lloyd, and
# `15 + 10` passes for balanced e-means. In the package, the budget is
# `nepochs = training + polish`, and `polish_epochs` is the polish share.
#
# The demo's *auto* batch size comes from a table pinned for each `(n, k)`
# and rescaled with the number of training epochs. It is reproduced here and
# passed as `batch_size`; the package's own default (`batch_law=:quality`) is
# printed next to it. The step size `alpha0` is left to the package.

const DEMO_BATCH = Dict(
    5_000 => Dict(8 => 128, 16 => 128, 32 => 128, 64 => 128),
    20_000 => Dict(8 => 256, 16 => 256, 32 => 512, 64 => 512),
    50_000 => Dict(8 => 512, 16 => 1024, 32 => 1024, 64 => 1024),
)

function demo_batch(n, k, train)
    b = DEMO_BATCH[n][k] * (train / 15)^0.569722
    return min(n ÷ 2, max(1, 2^round(Int, log2(b))))
end

# The metrics. The demo reports the *imbalance* `k·Σ sizeⱼ² / n²` (1 for
# perfectly equal clusters), the size of the largest cluster as a multiple of
# the mean size `n / k`, the number of empty clusters, and the *loss*, the
# mean squared distance of a point to the centroid of its cluster. For
# balanced e-means the loss uses the biased routing; the *nearest* variant
# routes the same centroids to the nearest one, ignoring the biases.
# `EMeans.assign_biased` does the routing for any centroids and biases
# (zero biases give Lloyd's cells).

"Route the columns of `X` with the biases `b` and measure size and loss."
function evaluate(C, b, X)
    labels, d2 = EMeans.assign_biased(C, b, X)
    k, n = size(C, 2), size(X, 2)
    sizes = zeros(Int, k)
    foreach(l -> sizes[l] += 1, labels)
    return (;
        labels,
        sizes,
        n,
        k,
        loss=mean(d2),
        imbalance=k * sum(abs2, sizes) / n^2,
        largest=maximum(sizes) / (n / k),
        smallest=minimum(sizes),
        biggest=maximum(sizes),
        cv=std(sizes) / mean(sizes),
        empty=count(iszero, sizes),
    )
end

# One run of the demo: data, held-out data, shared initial centroids, Lloyd and
# balanced e-means. `kwargs` go to `emeans_balanced`.

function fit(p::Preset; n=20_000, seed=0, train=15, polish=10, kwargs...)
    X = generate(p.key, n, Xoshiro(1_000_003 + seed))
    Xtest = generate(p.key, 20_000, Xoshiro(5_000_011 + seed))
    init = randperm(Xoshiro(777 + seed), n)[1:(p.k)]
    lloyd = kmeans(X, p.k; init, maxiter=train + polish, tol=0.0)
    opts = (; batch_size=demo_batch(n, p.k, train), kwargs...)
    bal = emeans_balanced(
        X,
        p.k;
        init=X[:, init],
        nepochs=train + polish,
        polish_epochs=polish,
        rng=Xoshiro(seed),
        opts...,
    )
    zero_bias = zeros(p.k)
    return (;
        preset=p,
        n,
        seed,
        X,
        Xtest,
        init,
        lloyd,
        bal,
        lloyd_train=evaluate(lloyd.centers, zero_bias, X),
        lloyd_test=evaluate(lloyd.centers, zero_bias, Xtest),
        bal_train=evaluate(bal.centers, bal.bias, X),
        bal_test=evaluate(bal.centers, bal.bias, Xtest),
        near_train=evaluate(bal.centers, zero_bias, X),
        near_test=evaluate(bal.centers, zero_bias, Xtest),
    )
end

# A small table printer, to keep the printed output readable.

function print_table(header, rows)
    cells = [string.(r) for r in [header; rows]]
    widths = [maximum(length(c[j]) for c in cells) for j in eachindex(header)]
    for (i, c) in enumerate(cells)
        println(
            join(
                [
                    j == 1 ? rpad(c[j], widths[j]) : lpad(c[j], widths[j]) for
                    j in eachindex(c)
                ],
                "  ",
            ),
        )
        i == 1 && println(join(("-"^w for w in widths), "  "))
    end
end #hide
r3(x) = round(x; digits=3) #hide

# ## Plotting helpers
#
# Colours are one hue per cluster; the cells are drawn in a light tint of the
# hue of their cluster and the points in a darker one. Because both methods
# start from the same initial centroids, cluster `j` has the same colour in
# the Lloyd and in the balanced panels.

hue(j, tone) = Makie.Colors.HSL(360 * mod(0.618034 * j, 1), tone[1], tone[2]) #hide
light_colors(k) = [hue(j, (0.7, 0.86)) for j in 1:k] #hide
dark_colors(k) = [hue(j, (0.75, 0.40)) for j in 1:k] #hide

"Window of the plots: the 0.1 %–99.9 % quantiles of the data, with 5 % margin."
function window(X) #hide
    lims = map(1:2) do i #hide
        lo, hi = quantile(X[i, :], (0.001, 0.999)) #hide
        pad = 0.05 * (hi - lo) #hide
        return (lo - pad, hi + pad) #hide
    end #hide
    return lims #hide
end #hide

"Colour the plane by the cluster that routes it: biased cells if `b ≠ 0`."
function draw_cells!(ax, C, b, lims; resolution=260) #hide
    xs = range(lims[1]..., resolution) #hide
    ys = range(lims[2]..., resolution) #hide
    grid = Matrix{Float64}(undef, 2, resolution^2) #hide
    for (j, (x, y)) in enumerate(Iterators.product(xs, ys)) #hide
        grid[1, j] = x #hide
        grid[2, j] = y #hide
    end #hide
    labels, _ = EMeans.assign_biased(C, b, grid) #hide
    img = light_colors(size(C, 2))[reshape(labels, resolution, resolution)] #hide
    image!(ax, lims[1][1] .. lims[1][2], lims[2][1] .. lims[2][2], img) #hide
    return ax #hide
end #hide

"One map: cells (optional), the first `m` points coloured by cluster, and the centroids."
function draw_map!(ax, run, C, b, labels; cells=true, m=3000) #hide
    k = size(C, 2) #hide
    lims = window(run.X) #hide
    cells && draw_cells!(ax, C, b, lims) #hide
    pts, cols = run.X[:, 1:m], dark_colors(k)[labels[1:m]] #hide
    scatter!(ax, pts[1, :], pts[2, :]; color=cols, markersize=3) #hide
    style = (; color=:white, strokecolor=:black, strokewidth=1.5, markersize=9) #hide
    scatter!(ax, C[1, :], C[2, :]; style...) #hide
    limits!(ax, lims[1]..., lims[2]...) #hide
    hidedecorations!(ax) #hide
    return ax #hide
end #hide

"Sorted cluster sizes, in multiples of the mean size, bars in the colour of their cluster."
function draw_sizes!(ax, ev, top) #hide
    k = ev.k #hide
    order = sortperm(ev.sizes; rev=true) #hide
    barplot!(ax, 1:k, ev.sizes[order] ./ (ev.n / k); color=dark_colors(k)[order]) #hide
    hlines!(ax, [1.0]; color=:black, linewidth=1.5) #hide
    ylims!(ax, 0, top) #hide
    ax.xlabel = "clusters, largest first" #hide
    ax.ylabel = "size / (n/k)" #hide
    return ax #hide
end #hide

# ## Lloyd against e-means-balanced
#
# The first comparison is the demo's "A big and a small square" with
# `k = 16` clusters: 80 % of the points are in the big square, so the clusters
# of a well-spread quantiser would be unequal in area but equal in size.
# That is what balanced e-means looks for.

main = fit(preset(:blocks_big_small))
println(main.bal)
println(
    "batch_size used: ",
    main.bal.recipe.batch_size,
    " (the package's own default would be ",
    EMeans.BalancedRecipe(main.n, 2, main.preset.k; nepochs=25).batch_size,
    ")",
)
println(
    "alpha0 = ",
    r3(main.bal.recipe.alpha0),
    ", steps per pass = ",
    main.bal.recipe.steps_per_pass,
    ", training + polish passes = ",
    main.bal.recipe.train_epochs,
    " + ",
    main.bal.recipe.polish_epochs,
)

# Plain e-means (which has no bias) is a third reference, run for its default
# budget of 5 passes from the same initial centroids. The table collects the
# demo's readout for the training points and for the held-out points.

plain = emeans(main.X, main.preset.k; init=main.X[:, main.init], rng=Xoshiro(0))
plain_train = evaluate(plain.centers, zeros(main.preset.k), main.X)
plain_test = evaluate(plain.centers, zeros(main.preset.k), main.Xtest)

function metrics_row(name, tr, te)
    return (
        name,
        tr.smallest,
        tr.biggest,
        r3(tr.largest),
        r3(tr.imbalance),
        r3(tr.cv),
        tr.empty,
        r3(tr.loss),
        r3(te.imbalance),
        r3(te.loss),
    )
end
print_table(
    (
        "method",
        "min",
        "max",
        "max/ideal",
        "imbalance",
        "CV",
        "empty",
        "loss",
        "test imb.",
        "test loss",
    ),
    [
        metrics_row("Lloyd k-means", main.lloyd_train, main.lloyd_test),
        metrics_row("e-means (plain, 5 passes)", plain_train, plain_test),
        metrics_row("e-means-balanced, biased", main.bal_train, main.bal_test),
        metrics_row("  same centroids, nearest", main.near_train, main.near_test),
    ],
)
println("ideal size n/k = ", main.n / main.preset.k)

# The figure follows the demo's two panels. Top: Lloyd's Voronoi cells, the
# *cells with bias* of e-means-balanced (the regions the algorithm actually
# routes with, `assign(result, X)`), and, for the same centroids, the *plain
# cells* the demo can switch to (`assign(result, X; biased=false)`). The
# centroids are the white dots. Bottom: the sorted cluster sizes against the
# ideal size (the black line), and the learned biases: each cluster is placed by
# the size its plain Voronoi cell would have and by its bias.

function comparison_figure(run)
    k = run.preset.k
    top = max(run.lloyd_train.largest, run.bal_train.largest, run.near_train.largest)
    top = ceil(top * 1.05 * 2) / 2
    fig = Figure(; size=(1100, 640))
    titles = (
        "Lloyd k-means: Voronoi cells, imbalance $(r3(run.lloyd_train.imbalance)), loss $(r3(run.lloyd_train.loss))",
        "e-means-balanced: cells with bias, imbalance $(r3(run.bal_train.imbalance)), loss $(r3(run.bal_train.loss))",
        "same centroids, plain cells: imbalance $(r3(run.near_train.imbalance)), loss $(r3(run.near_train.loss))",
    )
    maps = (
        (run.lloyd.centers, zeros(k), run.lloyd_train.labels),
        (run.bal.centers, run.bal.bias, run.bal_train.labels),
        (run.bal.centers, zeros(k), run.near_train.labels),
    )
    for (i, (title, (C, b, labels))) in enumerate(zip(titles, maps))
        ax = Axis(fig[1, i]; title, titlesize=11, aspect=DataAspect())
        draw_map!(ax, run, C, b, labels)
    end
    ax = Axis(fig[2, 1]; title="Lloyd: cluster sizes")
    draw_sizes!(ax, run.lloyd_train, top)
    ax = Axis(fig[2, 2]; title="e-means-balanced: cluster sizes (biased routing)")
    draw_sizes!(ax, run.bal_train, top)
    ax = Axis(
        fig[2, 3];
        title="learned biases",
        xlabel="size under plain routing / (n/k)",
        ylabel="bias bⱼ − mean(b)",
    )
    hlines!(ax, [0.0]; color=:gray, linestyle=:dash)
    vlines!(ax, [1.0]; color=:gray, linestyle=:dash)
    scatter!(
        ax,
        run.near_train.sizes ./ (run.n / k),
        run.bal.bias .- mean(run.bal.bias);
        color=dark_colors(k),
        markersize=11,
        strokecolor=:black,
        strokewidth=0.5,
    )
    rowsize!(fig.layout, 2, Fixed(270))
    return fig
end

fig_comparison = comparison_figure(main)

# What the figure shows. Lloyd's cells are the Voronoi cells of its centroids,
# and the number of points in them follows where the density happens to put the
# centroids, so the sorted bars are far from the line at the fair share
# `n / k`. For e-means-balanced the bars are nearly flat. The middle map is
# what makes this possible: the cells with bias have straight, shifted
# borders. Compare them to the right map, which shows the Voronoi cells of the
# very same centroids. In the bottom right panel, a cluster whose plain
# Voronoi cell would hold more than its share has a lower bias (it is made
# less attractive), a cluster whose plain cell is too small has a higher one.
# Only differences between biases matter (adding one constant to all of them
# changes no assignment), so the plot centres them. Where the data cannot be
# cut into equal clusters without a cluster spanning two groups, the biases of
# the clusters that stay below their share keep growing.
#
# The demo's loss is the mean squared distance of a point to *its* centroid.
# Balancing moves some points to a centroid that is not their nearest, so with
# the biased routing the loss is above the nearest-centroid loss of the same
# centroids (the last two rows of the table). The centroids are fitted to the
# balanced partition, though, and the comparison with Lloyd's loss, measured
# with its own nearest-centroid routing, is in the table. The held-out
# columns evaluate the very same model (centroids and biases) on 20 000 new
# points from the same distribution, as the demo does.

# ## Watching it train
#
# The demo replays the training. Here the same is done with the stepwise API:
# a `BalancedEmeansState` is fed batches of exactly `recipe.batch_size`
# points, the current centroids and biases are copied at the end of every pass
# (`end_epoch!`), and each snapshot is evaluated on all the points. With the
# same random number generator and the same initial centroids, this loop gives
# the very same model as `emeans_balanced`; the check is printed below. For
# Lloyd, which has no state to look into, `Clustering.kmeans` is rerun with an
# increasing `maxiter` from the same initial centroids.

function balanced_trace(run)
    p, X, n = run.preset, run.X, run.n
    d, k = size(X, 1), p.k
    rec = run.bal.recipe
    rng = Xoshiro(run.seed)
    st = BalancedEmeansState(
        d,
        k,
        n;
        eltype=Float64,
        rng=Xoshiro(rand(rng, UInt64)),
        nepochs=rec.nepochs,
        polish_epochs=rec.polish_epochs,
        batch_size=rec.batch_size,
    )
    begin!(st, X[:, run.init])
    zero_bias = zeros(k)
    snaps = [(; epoch=0, C=copy(st.centers), b=copy(st.bias))]
    for epoch in 1:(rec.nepochs)
        order = randperm(rng, n)
        for first in 1:(rec.batch_size):(rec.pass_rows)
            step!(st, X[:, view(order, first:(first + rec.batch_size - 1))])
        end
        end_epoch!(st)
        push!(snaps, (; epoch, C=copy(st.centers), b=copy(st.bias)))
    end
    finalize!(st)
    return st, snaps
end

st, snaps = balanced_trace(main)
println(
    "stepwise loop equals emeans_balanced: ",
    st.centers == main.bal.centers && st.bias == main.bal.bias,
)

lloyd_snaps = [
    (;
        epoch=t,
        C=if t == 0
            main.X[:, main.init]
        else
            kmeans(main.X, main.preset.k; init=main.init, maxiter=t, tol=0.0).centers
        end,
    ) for t in 0:25
]

function trace_curves(run, snaps, lloyd_snaps)
    zb = zeros(run.preset.k)
    lloyd = [evaluate(s.C, zb, run.X) for s in lloyd_snaps]
    biased = [evaluate(s.C, s.b, run.X) for s in snaps]
    nearest = [evaluate(s.C, zb, run.X) for s in snaps]
    return (; lloyd, biased, nearest)
end
curves = trace_curves(main, snaps, lloyd_snaps)

# Snapshots of the biased cells, the sorted sizes and the biases (against the
# size of the plain Voronoi cell) after a few passes. The last ten are the polish, where the centroids no
# longer move and only the biases do.

function snapshots_figure(run, snaps, curves, epochs)
    k = run.preset.k
    rec = run.bal.recipe
    top = ceil(maximum(curves.biased[e + 1].largest for e in epochs) * 1.05 * 2) / 2
    sizes_top = max(top, 2.0)
    fig = Figure(; size=(1250, 760))
    for (col, e) in enumerate(epochs)
        s, ev, ne = snaps[e + 1], curves.biased[e + 1], curves.nearest[e + 1]
        phase = if e == 0
            "initial centroids"
        elseif e <= rec.train_epochs
            "pass $e (training)"
        else
            "pass $e (polish)"
        end
        ax = Axis(
            fig[1, col];
            title=phase * "\nimbalance $(r3(ev.imbalance))",
            titlesize=11,
            aspect=DataAspect(),
        )
        draw_map!(ax, run, s.C, s.b, ev.labels)
        ax = Axis(
            fig[2, col]; title="sizes, largest $(r3(ev.largest))× the mean", titlesize=11
        )
        draw_sizes!(ax, ev, sizes_top)
        ax = Axis(
            fig[3, col];
            xlabel="plain-cell size / (n/k)",
            ylabel="bⱼ − mean(b)",
            title="loss $(r3(ev.loss))",
            titlesize=11,
        )
        hlines!(ax, [0.0]; color=:gray, linestyle=:dash)
        vlines!(ax, [1.0]; color=:gray, linestyle=:dash)
        scatter!(
            ax,
            ne.sizes ./ (run.n / k),
            s.b .- mean(s.b);
            color=dark_colors(k),
            markersize=9,
            strokecolor=:black,
            strokewidth=0.5,
        )
    end
    linkyaxes!([content(fig[3, c]) for c in eachindex(epochs)]...)
    linkxaxes!([content(fig[3, c]) for c in eachindex(epochs)]...)
    rowsize!(fig.layout, 2, Fixed(200))
    rowsize!(fig.layout, 3, Fixed(200))
    return fig
end

fig_snapshots = snapshots_figure(main, snaps, curves, [0, 1, 3, 8, 15, 25])

# At the start the biases are zero, and the cells with bias are the Voronoi
# cells of the random initial centroids. As the biases are learned the sizes
# even out; as the centroids move to the middle of their (balanced) clusters,
# the plain cells of the centroids and the cells with bias remain different:
# the biases are what keeps the sizes even. (Only differences between biases
# matter, since adding one constant to every bias changes no assignment, so
# the plots show `bⱼ − mean(b)`.)
#
# The demo's chart, the imbalance and the loss against the epoch, comes next.
# The solid line is e-means-balanced with its biases, the dashed line the same
# centroids routed to the nearest one, and the shaded band marks the polish.
# The last panel shows the spread of the biases relative to the loss.

function curves_figure(run, curves)
    rec = run.bal.recipe
    epochs = 0:(rec.nepochs)
    fig = Figure(; size=(1150, 380))
    lcol, bcol = :gray35, :crimson
    panels = (
        ("imbalance (1 = perfectly even)", e -> e.imbalance),
        ("loss (mean squared distance)", e -> e.loss),
    )
    for (i, (title, f)) in enumerate(panels)
        ax = Axis(fig[1, i]; title, xlabel="epoch")
        vspan!(ax, rec.train_epochs, rec.nepochs; color=(:gray, 0.15))
        lines!(ax, 0:25, f.(curves.lloyd); color=lcol, linewidth=2, label="Lloyd")
        lines!(
            ax,
            epochs,
            f.(curves.biased);
            color=bcol,
            linewidth=2,
            label="e-means-balanced (with bias)",
        )
        i == 2 && lines!(
            ax,
            epochs,
            f.(curves.nearest);
            color=bcol,
            linewidth=2,
            linestyle=:dash,
            label="same centroids, nearest",
        )
        i == 1 && axislegend(ax; position=:rt, framevisible=false)
        i == 2 && axislegend(ax; position=:rt, framevisible=false)
    end
    ax = Axis(fig[1, 3]; title="spread of the biases, std(b) / loss", xlabel="epoch")
    vspan!(ax, rec.train_epochs, rec.nepochs; color=(:gray, 0.15))
    lines!(
        ax,
        epochs,
        [std(s.b) / e.loss for (s, e) in zip(snaps, curves.biased)];
        color=bcol,
        linewidth=2,
    )
    return fig
end

fig_curves = curves_figure(main, curves)

# Lloyd's imbalance hardly changes after the first few iterations. With
# e-means-balanced it falls within the training passes and the polish passes
# sharpen it further. The loss of the biased routing sits above the dashed
# curve by the price of the balance; during the polish the centroids are
# frozen while the biases keep growing, so that gap widens a little. The
# summary numbers below are read from the same curves.

lloyd_last, bal_last, near_last = curves.lloyd[end], curves.biased[end], curves.nearest[end]
println("after $(main.bal.recipe.nepochs) passes:")
println(
    "  imbalance  Lloyd ", r3(lloyd_last.imbalance), "   balanced ", r3(bal_last.imbalance)
)
println(
    "  loss       Lloyd ",
    r3(lloyd_last.loss),
    "   balanced ",
    r3(bal_last.loss),
    "   (nearest routing ",
    r3(near_last.loss),
    ")",
)
first_even = findfirst(e -> e.imbalance < 1.05, curves.biased)
println(
    "balanced run first reaches imbalance < 1.05 after pass ",
    first_even === nothing ? "never" : first_even - 1,
    " of ",
    main.bal.recipe.nepochs,
    " (",
    main.bal.recipe.train_epochs,
    " training + ",
    main.bal.recipe.polish_epochs,
    " polish)",
)

# ## The other presets
#
# The same experiment on every preset of the demo, with the demo's number of
# clusters. The maps show the biased cells of e-means-balanced.

runs = [fit(p) for p in PRESETS]

function gallery_figure(runs)
    fig = Figure(; size=(1050, 1100))
    for (i, run) in enumerate(runs)
        row, col = fldmod1(i, 3)
        ax = Axis(
            fig[row, col];
            title="$(run.preset.label), k = $(run.preset.k)\nimbalance $(r3(run.lloyd_train.imbalance)) (Lloyd) → $(r3(run.bal_train.imbalance))",
            titlesize=11,
            aspect=DataAspect(),
        )
        draw_map!(ax, run, run.bal.centers, run.bal.bias, run.bal_train.labels; m=2000)
    end
    return fig
end

fig_gallery = gallery_figure(runs)

print_table(
    (
        "preset",
        "k",
        "B",
        "Lloyd imb.",
        "balanced imb.",
        "largest/ideal",
        "loss ratio",
        "test imb.",
        "test loss ratio",
    ),
    [
        (
            run.preset.label,
            run.preset.k,
            run.bal.recipe.batch_size,
            r3(run.lloyd_train.imbalance),
            r3(run.bal_train.imbalance),
            r3(run.bal_train.largest),
            r3(run.bal_train.loss / run.lloyd_train.loss),
            r3(run.bal_test.imbalance),
            r3(run.bal_test.loss / run.lloyd_test.loss),
        ) for run in runs
    ],
)

# The loss ratio is the loss of balanced e-means (biased routing) divided by
# Lloyd's; a ratio below 1 means that balanced e-means is not only more even
# but also fits the points better, which happens when Lloyd gets stuck in a
# poor local minimum from its random start. A ratio above 1 is the price of
# the balance.

# ## When a run does not balance
#
# The demo adds a tip under the chart: *the run probably did not have time to
# converge; try a lower batch size `B`, which allows more iterations, or a
# higher bias rate `u`*. The first preset of the demo, the 16 blobs on a grid,
# with its default seed, is such a case. The sizes of the 16 blobs are equal,
# so a perfect solution exists, but after the budget some clusters are still
# off. Here are the settings of the package that map to the controls of the
# demo, plus those that the demo does not expose:
#
# | demo control | `emeans_balanced` keyword |
# |:-------------|:--------------------------|
# | training epochs, polish epochs | `nepochs = training + polish`, `polish_epochs` |
# | bias rate `u` | `u` (the polish uses `min(u, polish_u_cap)`) |
# | batch `B` | `batch_size` (or `batch_law`) |
# | peak centroid step | `alpha0` |
# | n/a | `lower_factor`, `upper_factor`: allowed size band |
# | n/a | `cap`, `cap_factor`, `cap_rounds`: capacity cap of a batch |
#
# The demo's *auto* batch comes from a pinned table; the package has a
# `batch_law` (`:quality` is the default for balanced e-means) that gives a
# different value, as printed earlier, and a step law for `alpha0`. The demo's
# play-speed slider and scrubber, and its choice of `n` and `k`, are
# interface features; in the script they are the arguments `n`, `seed`, `train`
# and `polish` of `fit` and the `k` of the preset.

hard = fit(preset(:grid16))
struct Setting
    name::String
    kwargs::NamedTuple
    group::Symbol
end
settings = [
    Setting("defaults", (;), :all),
    Setting("u = 0 (no balancing)", (; u=0.0), :u),
    Setting("u = 0.005", (; u=0.005), :u),
    Setting("u = 0.05", (; u=0.05), :u),
    Setting("u = 0.2", (; u=0.2), :u),
    Setting("polish_epochs = 0 (25 training)", (; polish=0), :polish),
    Setting("polish_epochs = 5 (20 training)", (; polish=5, train=20), :polish),
    Setting("polish_epochs = 20 (5 training)", (; polish=20, train=5), :polish),
    Setting("batch_size = 64", (; batch_size=64), :batch),
    Setting("batch_size = 128", (; batch_size=128), :batch),
    Setting("batch_size = 1024", (; batch_size=1024), :batch),
    Setting("batch_size = 4096", (; batch_size=4096), :batch),
    Setting("band 0.8 … 1.25", (; lower_factor=0.8, upper_factor=1.25), :band),
    Setting("band 0.5 … 2", (; lower_factor=0.5, upper_factor=2.0), :band),
    Setting("band 0.25 … 4", (; lower_factor=0.25, upper_factor=4.0), :band),
    Setting("cap = false", (; cap=false), :cap),
]
sweep = [(s, s.name == "defaults" ? hard : fit(hard.preset; s.kwargs...)) for s in settings]

print_table(
    (
        "setting",
        "B",
        "alpha0",
        "imbalance",
        "largest/ideal",
        "loss",
        "loss nearest",
        "test imb.",
    ),
    [
        (
            s.name,
            r.bal.recipe.batch_size,
            r3(r.bal.recipe.alpha0),
            r3(r.bal_train.imbalance),
            r3(r.bal_train.largest),
            r3(r.bal_train.loss),
            r3(r.near_train.loss),
            r3(r.bal_test.imbalance),
        ) for (s, r) in sweep
    ],
)
println(
    "Lloyd on the same data: imbalance ",
    r3(hard.lloyd_train.imbalance),
    ", loss ",
    r3(hard.lloyd_train.loss),
)

# `r.stats` holds one `BalancedEpochStats` per pass, with the imbalance of the
# pass measured on the points as they were routed during that pass (so it
# lags the end-of-pass evaluation used above a little). The four groups of
# settings are plotted against the pass; the polish begins where the curve of
# the setting changes phase. The black line is the default of the demo.

function sweep_figure(sweep)
    fig = Figure(; size=(1150, 760))
    groups = [
        (:u, "bias rate u"),
        (:polish, "polish epochs"),
        (:batch, "batch size B"),
        (:band, "size band and cap"),
    ]
    for (i, (g, title)) in enumerate(groups)
        row, col = fldmod1(i, 2)
        ax = Axis(fig[row, col]; title, xlabel="pass", ylabel="imbalance of the pass")
        members = [(s, r) for (s, r) in sweep if s.group === g]
        base = sweep[1]
        lines!(
            ax,
            [st.imbalance for st in base[2].bal.stats];
            color=:black,
            linewidth=3,
            label="defaults",
        )
        for (j, (s, r)) in enumerate(members)
            lines!(
                ax,
                [st.imbalance for st in r.bal.stats];
                linewidth=2,
                label=s.name,
                color=Cycled(j),
                linestyle=:solid,
            )
        end
        axislegend(
            ax;
            position=:rt,
            framevisible=true,
            backgroundcolor=(:white, 0.85),
            labelsize=10,
        )
    end
    return fig
end

fig_sweep = sweep_figure(sweep)

# Reading the table and the curves, with the same logic as the demo's tip:
#
# * `u = 0` switches the balancing off: the biases stay zero and the clusters
#   stay uneven.
# * A larger bias rate `u` or a smaller batch (more steps per pass) lets the
#   biases catch up inside the budget. A batch far larger than the default has
#   too few steps per pass, and a run can end before it has balanced.
# * The polish passes freeze the centroids and let only the biases move; they
#   are what lowers the imbalance at the end of the run (compare
#   `polish_epochs = 0` and the default), at the cost of a larger loss gap
#   between biased and nearest routing.
# * `lower_factor` and `upper_factor` relax the equal-size target into a band
#   (the `0.5 … 2` setting lets sizes vary fourfold); a wider band asks less
#   of the biases and can leave the clusters uneven. The demo only uses the
#   strict `1 … 1` band.
# * `cap = false` removes the capacity cap, the per-batch limit that stops a
#   few clusters from swallowing a whole batch early in training.
#
# The biased cells of the hard case with defaults, then with a higher bias
# rate, show what the extra bias movement buys:

function compare_two(run_a, run_b, title_a, title_b)
    fig = Figure(; size=(900, 460))
    for (i, (run, title)) in enumerate(((run_a, title_a), (run_b, title_b)))
        ax = Axis(
            fig[1, i];
            title="$title: imbalance $(r3(run.bal_train.imbalance)), largest $(r3(run.bal_train.largest))×",
            titlesize=11,
            aspect=DataAspect(),
        )
        draw_map!(ax, run, run.bal.centers, run.bal.bias, run.bal_train.labels)
    end
    return fig
end

fig_tip = compare_two(hard, fit(hard.preset; u=0.05), "defaults (u = 0.02)", "u = 0.05")

# ## What is not reproduced
#
# The interactive controls (play, pause, scrubbing, replay speed) have no
# counterpart on a static page, the snapshots above replace them. The demo's
# `n` and `k` selectors are the arguments of `fit` and `Preset`: change
# `n = 5_000` or `n = 50_000` (the pinned batch table has those entries) to
# see them. The demo's own scaling-law batch table and peak-step law are
# its own: the package computes `batch_size` and `alpha0` from its own laws
# unless they are passed, and only the batch size is taken from the demo here.
