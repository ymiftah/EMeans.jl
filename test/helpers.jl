# Helpers shared by the test suite and by the device suites in test/metal and test/cuda.
using EMeans: Recipe, begin!, accumulate!, update!, step!, end_epoch!, finalize!
using LinearAlgebra: norm
using Random
using Statistics: mean, std

"Squared distances of every column of `X` to every column of `C`, in Float64."
function all_distances(C, X)
    C, X = Float64.(Array(C)), Float64.(Array(X))
    return [sum(abs2, X[:, i] .- C[:, j]) for j in axes(C, 2), i in axes(X, 2)]
end

"""
Whether each centroid with points is the mean of the points labelled with it,
or with `direction` the unit vector along that mean.
"""
function is_mean_of_members(centers, X, labels; rtol = 1.0e-3, direction = false)
    centers, X = Array(centers), Array(X)
    return all(axes(centers, 2)) do j
        members = findall(==(j), labels)
        isempty(members) && return true
        target = vec(mean(Float64.(X[:, members]); dims = 2))
        direction && (target ./= norm(target))
        return isapprox(centers[:, j], target; rtol)
    end
end

"Well-separated Gaussian blobs: `per` points around each of `c` centres."
function blobs(rng, d, c, per; spread = 8)
    centres = spread .* randn(rng, Float32, d, c)
    return repeat(centres; inner = (1, per)) .+ randn(rng, Float32, d, c * per)
end

"Standard deviation of cluster sizes over their mean."
size_spread(sizes) = std(sizes) / mean(sizes)
