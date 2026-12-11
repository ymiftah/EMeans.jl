# # Getting started
#
# This tutorial installs EMeans.jl, clusters a small synthetic data set, reads
# the result through the [Clustering.jl](https://github.com/JuliaStats/Clustering.jl)
# interface, assigns new points to the learned centroids and draws the outcome.
#
# ## Installation
#
# The package is not registered yet. It needs Julia 1.10 or later.
#
# ```julia
# using Pkg
# Pkg.add(url="https://github.com/ymiftah/EMeans.jl")
# ```

using EMeans
using CairoMakie
using Random

# ## Data
#
# Data is a `d×n` matrix with one point per column, as in Clustering.jl. We
# draw 6000 points in the plane around 6 centres.

rng = Xoshiro(1)
centres = Float32[-4 4 0 -3 3 0; -2 -3 4 3 2 -5]
X = reduce(hcat, centres[:, j] .+ 0.9f0 .* randn(rng, Float32, 2, 1000) for j in 1:6)
size(X)

# ## First call
#
# [`emeans`](@ref) takes the data and the number of clusters. By default it
# makes 5 passes over the data. Pass an `rng` to make the run reproducible.

r = emeans(X, 6; rng)
size(r.centers)

# `r.centers` holds one centroid per column.

# ## Reading the result
#
# The result is an [`EmeansResult`](@ref), which implements the
# Clustering.jl `ClusteringResult` interface.

assignments(r)[1:8]

# The labels come from the last pass over the data. The size of each cluster
# is given by `counts`, and `nclusters` returns `k`.

counts(r), nclusters(r)

# ## Assigning new points
#
# [`assign`](@ref) finds the nearest final centroid of any points, and returns
# the labels together with the squared distances.

Xnew = centres[:, [1, 3, 5]] .+ 0.9f0 .* randn(rng, Float32, 2, 3)
labels, distances = assign(r, Xnew)
labels, round.(distances; digits=2)

# ## A picture
#
# The points are coloured by their label, and the centroids are drawn as
# black crosses.

fig = Figure(; size=(560, 420))
ax = Axis(fig[1, 1]; xlabel="x₁", ylabel="x₂", title="e-means, k = 6")
scatter!(
    ax,
    X[1, :],
    X[2, :];
    color=assignments(r),
    colormap=:tab10,
    colorrange=(1, 10),
    markersize=4,
)
scatter!(ax, r.centers[1, :], r.centers[2, :]; color=:black, marker=:xcross, markersize=16)
fig

# ## Where next
#
# - The [Guide](@ref) covers the settings, the training loop and the data
#   layout.
# - [Balanced clustering](@ref) gives clusters of nearly equal size.
# - [GPU arrays](@ref) runs the same functions on GPU arrays.
