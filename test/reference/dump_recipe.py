"""Dump golden recipe values from the faiss e-means reference.

Usage:
    python dump_recipe.py /path/to/faiss/contrib/e_means/base.py > recipe_golden.tsv

Only base.py is loaded (it needs NumPy, not faiss). The values in
recipe_golden.tsv were produced from faiss commit
0fd8cc808e9005b84e04b0ec788a19386ce0df19.
"""

import importlib.util
import itertools
import sys


def load_base(path):
    spec = importlib.util.spec_from_file_location("e_means_base", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fmt(value):
    if value is None:
        return "-"
    if isinstance(value, (list, tuple)):
        return ",".join(fmt(v) for v in value)
    return value if isinstance(value, str) else repr(value)


def main():
    base = load_base(sys.argv[1])
    ns = [1, 7, 4097, 1_000_000, 10_000_000_000]
    # "auto" resolves to the quality law at d = 16 and to throughput at d = 17.
    ds = [16, 17]
    ks = [1, 10, 65_536]
    ts = [0.3, 2.5, 5]
    overrides = [(None, None), (8192, None), (300, 0.05), (None, 0.5)]
    laws = ["auto"]
    print("\t".join([
        "n", "d", "k", "nepochs", "batch_law", "batch_size_in", "alpha0_in",
        "law", "batch_size", "alpha0", "epoch_rows", "epoch_steps",
        "steps_per_pass", "total_steps", "alphas"]))
    for n, d, k, t in itertools.product(ns, ds, ks, ts):
        if k > n:
            continue
        rows = base._epoch_rows(n, t)
        if sum(rows) == 0:
            continue
        for (batch_in, alpha_in), requested in itertools.product(overrides, laws):
            if batch_in is not None and requested != "auto":
                continue
            law, _ = base._resolve_batch_law(requested, d)
            batch, alpha0 = base._resolve_recipe(n, k, t, law, batch_in, alpha_in)
            steps = [(r + batch - 1) // batch for r in rows]
            total = sum(steps)
            probes = sorted({0, total // 3, max(total - 1, 0), total + 5})
            alphas = [base._scheduled_alpha(alpha0, s, total) for s in probes]
            print("\t".join(fmt(v) for v in [
                n, d, k, t, requested, batch_in, alpha_in,
                None if batch_in is not None else law, batch, alpha0, rows, steps,
                (n + batch - 1) // batch, total,
                [x for pair in zip(probes, alphas) for x in pair]]))


if __name__ == "__main__":
    main()
