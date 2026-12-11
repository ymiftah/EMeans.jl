"""The faiss reference on the datasets written by run.jl.

    python benchmark/reference.py OUTDIR

Reads OUTDIR/recipes.tsv and the datasets, runs the reference e-means with
the batch size and initial step that EMeans.jl used, and faiss's own k-means,
and writes OUTDIR/python.tsv. The score is the sum of squared distances of
all points to their nearest final centroid.
"""
import csv
import sys
import time

import faiss
import numpy as np
from faiss.contrib.e_means import NumpyEmeans, NumpyEmeansBalanced


def sse(centroids, x):
    index = faiss.IndexFlatL2(x.shape[1])
    index.add(centroids)
    distances, _ = index.search(x, 1)
    return float(distances.sum(dtype="float64"))


def spread(counts):
    return float(counts.std(ddof=1) / counts.mean())


def main(outdir):
    rows = list(csv.DictReader(open(f"{outdir}/recipes.tsv"), delimiter="\t"))
    out = open(f"{outdir}/python.tsv", "w")
    print("dataset\tmethod\tseconds\tsse\tspread", file=out)

    def report(*fields):
        line = "\t".join(str(f) for f in fields)
        print(line, file=out, flush=True)
        print(line)

    seen = set()
    for row in rows:
        name, d, n, k = row["dataset"], int(row["d"]), int(row["n"]), int(row["k"])
        x = np.fromfile(f"{outdir}/{name}.f32", dtype="float32").reshape(n, d)
        batch, alpha0 = int(row["batch_size"]), float(row["alpha0"])
        nepochs = int(row["nepochs"])
        if row["method"].startswith("balanced"):
            best = np.inf
            for _ in range(2):
                model = NumpyEmeansBalanced(d, k, nepochs=nepochs, batch_size=batch, alpha0=alpha0)
                t = time.perf_counter()
                model.train(x)
                best = min(best, time.perf_counter() - t)
            distances, labels = model.assign(x)
            report(name, "faiss-" + row["method"], round(best, 3),
                   float(distances.sum(dtype="float64")), spread(np.bincount(labels, minlength=k)))
        else:
            best = np.inf
            for _ in range(2):
                model = NumpyEmeans(d, k, nepochs=nepochs, batch_size=batch, alpha0=alpha0)
                t = time.perf_counter()
                model.train(x)
                best = min(best, time.perf_counter() - t)
            _, labels = model.assign(x)
            report(name, "faiss-" + row["method"], round(best, 3), sse(model.centroids, x),
                   spread(np.bincount(labels, minlength=k)))
        if name not in seen:
            seen.add(name)
            for niter in (10, 25):
                km = faiss.Kmeans(d, k, niter=niter, seed=3, max_points_per_centroid=n)
                t = time.perf_counter()
                km.train(x)
                elapsed = time.perf_counter() - t
                _, labels = km.index.search(x, 1)
                report(name, f"faiss-kmeans-{niter}", round(elapsed, 3), sse(km.centroids, x),
                       spread(np.bincount(labels.ravel(), minlength=k)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "benchmark-results")
