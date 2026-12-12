# Approximate nearest-centroid assignment via an inverted-file index (IVF-Flat).
#
# Coarse centroids partition the `k` fine centroids into `nlist` inverted lists.
# Each query routes to its `nprobe` nearest coarse centroids and searches only
# the fine centroids stored in those lists (exact 1-NN or 2-NN, with lowest-ID
# tie-breaking). Works on CPU and any KernelAbstractions GPU backend.

"""
    IndexIVFFlat

Inverted-file flat index for approximate 1-NN and 2-NN assignment over large
sets of centroids.

# Constructors
- `IndexIVFFlat(coarse_centers; nprobe = 8)`: create an empty index from
  `d × nlist` coarse centroids (populate with [`EMeans.add!`](@ref)).
- `IndexIVFFlat(centers, nlist; nprobe = 8, coarse_nepochs = 5, rng = Random.default_rng())`:
  train `nlist` coarse centroids on `centers` with [`emeans`](@ref) and index
  `centers` in one call.

Use [`assign`](@ref)`(index, X; nprobe = index.nprobe)` for 1-NN search and
[`EMeans.search_2nn`](@ref)`(index, X; nprobe = index.nprobe)` for 2-NN search.
When `nprobe == nlist`, results match exact exhaustive search.
"""
mutable struct IndexIVFFlat{
        T <: AbstractFloat, B, M <: AbstractMatrix{T}, V <: AbstractVector{T}, VI <: AbstractVector{Int32},
    }
    const backend::B
    const coarse_centers::M         # d × nlist
    const coarse_norms::V           # nlist
    nprobe::Int
    fine_centers::M                 # d × k (reordered by coarse list)
    fine_ids::VI                    # k: slot -> original 1-based centroid ID
    list_offsets::VI                # nlist + 1: CSR offsets into fine_centers
end

function IndexIVFFlat(
        coarse_centers::AbstractMatrix{<:Real}; nprobe::Integer = 8
    )
    coarse_centers = one_based(coarse_centers)
    d, nlist = size(coarse_centers)
    nlist >= 1 || throw(ArgumentError("nlist must be positive, got $nlist"))
    nprobe >= 1 || throw(ArgumentError("nprobe must be positive, got $nprobe"))
    T = state_eltype(eltype(coarse_centers))
    backend = KA.get_backend(coarse_centers)
    C = centers_on(backend, T, coarse_centers)
    cnorm = KA.zeros(backend, T, nlist)
    column_norms!(cnorm, C)
    fine = KA.zeros(backend, T, d, 0)
    ids = KA.zeros(backend, Int32, 0)
    offsets = fill!(KA.zeros(backend, Int32, nlist + 1), Int32(1))
    return IndexIVFFlat{T, typeof(backend), typeof(C), typeof(cnorm), typeof(ids)}(
        backend, C, cnorm, min(Int(nprobe), nlist), fine, ids, offsets
    )
end

function IndexIVFFlat(
        centers::AbstractMatrix{<:Real},
        nlist::Integer;
        nprobe::Integer = 8,
        coarse_nepochs::Real = 5,
        rng::AbstractRNG = Random.default_rng(),
    )
    centers = one_based(centers)
    k = size(centers, 2)
    1 <= nlist <= k ||
        throw(ArgumentError("nlist must be between 1 and $k, got $nlist"))
    coarse = emeans(
        centers,
        nlist;
        nepochs = coarse_nepochs,
        capture_assignments = false,
        rng,
    )
    idx = IndexIVFFlat(coarse.centers; nprobe)
    add!(idx, centers)
    return idx
end

function Base.show(io::IO, idx::IndexIVFFlat{T}) where {T}
    d, nlist = size(idx.coarse_centers)
    k = size(idx.fine_centers, 2)
    return print(
        io,
        "IndexIVFFlat{$T}($k centroids in dimension $d, $nlist lists, nprobe=$(idx.nprobe))",
    )
end

"""
    add!(index::IndexIVFFlat, centers) -> index

Populate (or replace) the inverted lists of `index` with the `d × k` columns of
`centers`, grouping them contiguously by their nearest coarse centroid.
"""
function add!(index::IndexIVFFlat{T}, centers::AbstractMatrix{<:Real}) where {T}
    centers = one_based(centers)
    d, nlist = size(index.coarse_centers)
    size(centers, 1) == d || throw(
        DimensionMismatch(
            "centers has dimension $(size(centers, 1)), index has $d"
        ),
    )
    k = size(centers, 2)
    C = centers_on(index.backend, T, centers)
    coarse_labels_dev, _ = assign_scored(index.coarse_centers, index.coarse_norms, C)
    coarse_labels = host_array(coarse_labels_dev)
    # Stable counting sort by coarse list on the host.
    offsets = zeros(Int32, nlist + 1)
    @inbounds for j in 1:k
        offsets[coarse_labels[j] + 1] += Int32(1)
    end
    offsets[1] = Int32(1)
    cursor = Vector{Int32}(undef, nlist)
    @inbounds for c in 1:nlist
        offsets[c + 1] += offsets[c]
        cursor[c] = offsets[c]
    end
    ids = Vector{Int32}(undef, k)
    @inbounds for j in 1:k
        c = coarse_labels[j]
        pos = cursor[c]
        ids[pos] = Int32(j)
        cursor[c] = pos + Int32(1)
    end
    # Reorder fine centroids contiguously by coarse list.
    ids_dev = to_backend(index.backend, ids)
    offsets_dev = to_backend(index.backend, offsets)
    fine = KA.zeros(index.backend, T, d, k)
    if k > 0
        if index.backend isa KA.CPU
            C_host = host_array(C)
            fine_host = host_array(fine)
            Threads.@threads for p in 1:k
                src = ids[p]
                @inbounds @simd for l in 1:d
                    fine_host[l, p] = C_host[l, src]
                end
            end
        else
            gather_kernel!(index.backend)(fine, C, ids_dev; ndrange = (d, k))
        end
    end
    index.fine_centers = fine
    index.fine_ids = ids_dev
    index.list_offsets = offsets_dev
    return index
end

# Select the `p` lowest-scoring coarse lists for each query point `i`.
@kernel function coarse_topp_kernel!(
        probes, @Const(gram), @Const(cnorm), p::Int32
    )
    i = @index(Global, Linear)
    @inbounds begin
        T = eltype(gram)
        nlist = Int32(size(gram, 2))
        # Insertion-sort top-p directly into `probes[i, 1:p]`.
        # Use `probes` for indices and maintain a small top-p scan:
        # For typical nprobe (1..64), keeping `p` passes or a local array works;
        # here we select `p` minima iteratively, skipping already-selected lists.
        for r in Int32(1):p
            best_s = T(Inf)
            best_c = Int32(0)
            for c in Int32(1):nlist
                # Skip coarse lists already chosen in slots 1:(r-1).
                seen = false
                for prev in Int32(1):(r - Int32(1))
                    if probes[i, prev] == c
                        seen = true
                        break
                    end
                end
                seen && continue
                s = cnorm[c] + gram[i, c]
                if s < best_s
                    best_s = s
                    best_c = c
                end
            end
            probes[i, r] = best_c
        end
    end
end

# One workgroup of B threads per query `i`:
# - When `d <= B`, each thread caches `x_l = rows[tid, i]` in a single register
#   once and never reloads `rows` inside the list scan.
# - All threads in the workgroup read `fine_centers[:, s]` coalesced along `l`
#   and reduce via `@groupreduce` (hardware warp shuffle).
@kernel function ivf_fine_kernel!(
        labels,
        distances,
        second_labels,
        second_distances,
        @Const(rows),
        @Const(probes),
        @Const(fine_centers),
        @Const(fine_ids),
        @Const(list_offsets),
        p::Int32,
        ::Val{SECOND},
        ::Val{CACHED},
    ) where {SECOND, CACHED}
    tid = @index(Local, Linear)
    i = @uniform @index(Group, Linear)
    B = @uniform @groupsize()[1]
    d = @uniform size(rows, 1)
    T = eltype(distances)
    x_reg = if CACHED && tid <= d
        @inbounds rows[tid, i]
    else
        zero(T)
    end
    best_d = T(Inf)
    best_id = Int32(0)
    sec_d = T(Inf)
    sec_id = Int32(0)
    for r in Int32(1):p
        c = @uniform @inbounds probes[i, r]
        if c != Int32(0)
            lo = @uniform @inbounds list_offsets[c]
            hi = @uniform @inbounds list_offsets[c + Int32(1)] - Int32(1)
            for s in lo:hi
                partial = zero(T)
                @inbounds if CACHED
                    if tid <= d
                        diff = x_reg - fine_centers[tid, s]
                        partial = diff * diff
                    end
                else
                    l = tid
                    while l <= d
                        diff = rows[l, i] - fine_centers[l, s]
                        partial += diff * diff
                        l += B
                    end
                end
                dist = @groupreduce(+, partial, zero(T))
                if tid == 1
                    id = @inbounds fine_ids[s]
                    if SECOND
                        if dist < sec_d || (dist == sec_d && id < sec_id)
                            if dist < best_d || (dist == best_d && id < best_id)
                                sec_d, sec_id = best_d, best_id
                                best_d, best_id = dist, id
                            else
                                sec_d, sec_id = dist, id
                            end
                        end
                    else
                        if dist < best_d || (dist == best_d && id < best_id)
                            best_d, best_id = dist, id
                        end
                    end
                end
            end
        end
    end
    if tid == 1
        @inbounds begin
            if best_id != Int32(0) && isfinite(best_d)
                distances[i] = max(best_d, zero(T))
                labels[i] = Int(best_id)
            else
                distances[i] = T(Inf)
                labels[i] = 0
            end
            if SECOND
                if sec_id != Int32(0) && isfinite(sec_d)
                    second_distances[i] = max(sec_d, zero(T))
                    second_labels[i] = Int(sec_id)
                else
                    second_distances[i] = T(Inf)
                    second_labels[i] = 0
                end
            end
        end
    end
end

function launch_ivf_fine!(
        backend,
        lbl_v,
        dst_v,
        slbl_v,
        sdst_v,
        rows,
        probes_v,
        fine_centers,
        fine_ids,
        list_offsets,
        p::Int32,
        m::Integer,
        d::Integer,
        ::Val{SECOND},
    ) where {SECOND}
    if d <= 32
        ivf_fine_kernel!(backend, 32)(
            lbl_v, dst_v, slbl_v, sdst_v, rows, probes_v, fine_centers, fine_ids,
            list_offsets, p, Val(SECOND), Val(true); ndrange = (32 * m,)
        )
    elseif d <= 64
        ivf_fine_kernel!(backend, 64)(
            lbl_v, dst_v, slbl_v, sdst_v, rows, probes_v, fine_centers, fine_ids,
            list_offsets, p, Val(SECOND), Val(true); ndrange = (64 * m,)
        )
    elseif d <= 128
        ivf_fine_kernel!(backend, 128)(
            lbl_v, dst_v, slbl_v, sdst_v, rows, probes_v, fine_centers, fine_ids,
            list_offsets, p, Val(SECOND), Val(true); ndrange = (128 * m,)
        )
    else
        ivf_fine_kernel!(backend, 128)(
            lbl_v, dst_v, slbl_v, sdst_v, rows, probes_v, fine_centers, fine_ids,
            list_offsets, p, Val(SECOND), Val(false); ndrange = (128 * m,)
        )
    end
    return nothing
end

function ivf_search_cpu!(
        labels::Vector{Int},
        distances::Vector{T},
        second_labels::Vector{Int},
        second_distances::Vector{T},
        rows::AbstractMatrix{T},
        coarse_centers::Matrix{T},
        coarse_norms::Vector{T},
        fine_centers::Matrix{T},
        fine_ids::Vector{Int32},
        list_offsets::Vector{Int32},
        gram::Matrix{T},
        probes::Matrix{Int32},
        p::Int,
        first_out::Int,
        second::Bool,
    ) where {T}
    d, m = size(rows)
    nlist = size(coarse_centers, 2)
    gram_v = view(gram, 1:nlist, 1:m)
    mul!(gram_v, coarse_centers', rows, T(-2), T(0))
    Threads.@threads for i in 1:m
        @inbounds begin
            # Select top-p coarse lists for query `i`.
            for r in 1:p
                best_s = T(Inf)
                best_c = Int32(0)
                for c in 1:nlist
                    seen = false
                    for prev in 1:(r - 1)
                        if probes[prev, i] == Int32(c)
                            seen = true
                            break
                        end
                    end
                    seen && continue
                    s = coarse_norms[c] + gram_v[c, i]
                    if s < best_s
                        best_s = s
                        best_c = Int32(c)
                    end
                end
                probes[r, i] = best_c
            end
            best_d, best_id = T(Inf), Int32(0)
            sec_d, sec_id = T(Inf), Int32(0)
            for r in 1:p
                c = probes[r, i]
                c == Int32(0) && continue
                lo = list_offsets[c]
                hi = list_offsets[c + Int32(1)] - Int32(1)
                for s in lo:hi
                    dist = zero(T)
                    @simd for l in 1:d
                        diff = rows[l, i] - fine_centers[l, s]
                        dist += diff * diff
                    end
                    id = fine_ids[s]
                    if second
                        if dist < sec_d || (dist == sec_d && id < sec_id)
                            if dist < best_d || (dist == best_d && id < best_id)
                                sec_d, sec_id = best_d, best_id
                                best_d, best_id = dist, id
                            else
                                sec_d, sec_id = dist, id
                            end
                        end
                    else
                        if dist < best_d || (dist == best_d && id < best_id)
                            best_d, best_id = dist, id
                        end
                    end
                end
            end
            out_i = first_out + i - 1
            if best_id != Int32(0) && isfinite(best_d)
                distances[out_i] = max(best_d, zero(T))
                labels[out_i] = Int(best_id)
            else
                distances[out_i] = T(Inf)
                labels[out_i] = 0
            end
            if second
                if sec_id != Int32(0) && isfinite(sec_d)
                    second_distances[out_i] = max(sec_d, zero(T))
                    second_labels[out_i] = Int(sec_id)
                else
                    second_distances[out_i] = T(Inf)
                    second_labels[out_i] = 0
                end
            end
        end
    end
    return nothing
end

function ivf_search(
        index::IndexIVFFlat{T},
        X::AbstractMatrix{<:Real};
        second::Bool = false,
        nprobe::Integer = index.nprobe,
        chunk_size::Union{Nothing, Integer} = nothing,
    ) where {T}
    X = one_based(X)
    d, nlist = size(index.coarse_centers)
    size(X, 1) == d ||
        throw(DimensionMismatch("X has dimension $(size(X, 1)), the index has $d"))
    nprobe >= 1 || throw(ArgumentError("nprobe must be positive, got $nprobe"))
    backend = KA.get_backend(X)
    backend == index.backend || throw(
        ArgumentError(
            "X is on $backend, the index is on $(index.backend); move X first"
        ),
    )
    p = min(Int(nprobe), nlist)
    n = size(X, 2)
    labels = KA.zeros(backend, Int, n)
    distances = KA.zeros(backend, T, n)
    second_labels = second ? KA.zeros(backend, Int, n) : KA.zeros(backend, Int, 0)
    second_distances = second ? KA.zeros(backend, T, n) : KA.zeros(backend, T, 0)
    n == 0 && return labels, distances, second_labels, second_distances
    chunk = if chunk_size === nothing
        min(clamp(DEVICE_GRAM_BUDGET ÷ nlist, 1024, 65536), max(n, 1))
    else
        chunk_size >= 1 ||
            throw(ArgumentError("chunk_size must be positive, got $chunk_size"))
        Int(chunk_size)
    end
    if backend isa KA.CPU && index.coarse_centers isa Matrix{T}
        gram = Matrix{T}(undef, nlist, chunk)
        probes = Matrix{Int32}(undef, p, chunk)
        direct = X isa DenseMatrix{T}
        buf = direct ? Matrix{T}(undef, 0, 0) : Matrix{T}(undef, d, chunk)
        for first in 1:chunk:n
            m = min(chunk, n - first + 1)
            rows = if direct
                view(X, :, first:(first + m - 1))
            else
                rows_v = view(buf, :, 1:m)
                copyto!(rows_v, view(X, :, first:(first + m - 1)))
                rows_v
            end
            ivf_search_cpu!(
                labels,
                distances,
                second_labels,
                second_distances,
                rows,
                index.coarse_centers,
                index.coarse_norms,
                index.fine_centers,
                index.fine_ids,
                index.list_offsets,
                gram,
                probes,
                p,
                first,
                second,
            )
        end
    else
        gram = KA.zeros(backend, T, chunk, nlist)
        probes = KA.zeros(backend, Int32, chunk, p)
        direct = X isa DenseMatrix{T}
        buf = direct ? KA.zeros(backend, T, 0, 0) : KA.zeros(backend, T, d, chunk)
        for first in 1:chunk:n
            m = min(chunk, n - first + 1)
            rows = if direct
                view(X, :, first:(first + m - 1))
            else
                rows_v = view(buf, :, 1:m)
                copyto!(rows_v, view(X, :, first:(first + m - 1)))
                rows_v
            end
            gram_v = reshape(view(vec(gram), 1:(m * nlist)), m, nlist)
            mul!(gram_v, rows', index.coarse_centers, T(-2), T(0))
            probes_v = reshape(view(vec(probes), 1:(m * p)), m, p)
            coarse_topp_kernel!(backend, 128)(
                probes_v, gram_v, index.coarse_norms, Int32(p); ndrange = m
            )
            lbl_v = view(labels, first:(first + m - 1))
            dst_v = view(distances, first:(first + m - 1))
            if second
                slbl_v = view(second_labels, first:(first + m - 1))
                sdst_v = view(second_distances, first:(first + m - 1))
                launch_ivf_fine!(
                    backend, lbl_v, dst_v, slbl_v, sdst_v, rows, probes_v,
                    index.fine_centers, index.fine_ids, index.list_offsets,
                    Int32(p), m, d, Val(true),
                )
            else
                launch_ivf_fine!(
                    backend, lbl_v, dst_v, second_labels, second_distances, rows, probes_v,
                    index.fine_centers, index.fine_ids, index.list_offsets,
                    Int32(p), m, d, Val(false),
                )
            end
            backend isa KA.CPU && KA.synchronize(backend)
        end
    end
    return labels, distances, second_labels, second_distances
end

"""
    assign(index::IndexIVFFlat, X; nprobe = index.nprobe, chunk_size = nothing) -> (labels, distances)

Approximate 1-NN assignment of each column of `X` using `index`. Returns
1-based centroid labels (0 if all probed lists are empty) and squared Euclidean
distances on the backend of `X`.
"""
function assign(
        index::IndexIVFFlat,
        X::AbstractMatrix{<:Real};
        nprobe::Integer = index.nprobe,
        chunk_size::Union{Nothing, Integer} = nothing,
    )
    labels, distances, _, _ = ivf_search(index, X; second = false, nprobe, chunk_size)
    return labels, distances
end

"""
    search_2nn(index::IndexIVFFlat, X; nprobe = index.nprobe, chunk_size = nothing) -> (labels, distances, second_labels, second_distances)

Approximate 2-NN assignment of each column of `X` using `index`.
"""
function search_2nn(
        index::IndexIVFFlat,
        X::AbstractMatrix{<:Real};
        nprobe::Integer = index.nprobe,
        chunk_size::Union{Nothing, Integer} = nothing,
    )
    return ivf_search(index, X; second = true, nprobe, chunk_size)
end
