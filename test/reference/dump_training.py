"""Dump golden training runs from the faiss e-means reference.

Usage:
    python dump_training.py /path/to/faiss/contrib/e_means > training_golden.tsv

Runs NumpyEmeans and NumpyEmeansBalanced on one small dataset, and writes what
a replay needs (points, initial centroids, visiting orders, initial axes, the
uniform draws of the donors) next to the results. The package is loaded from the path
given, on top of an installed faiss (1.16.1 or later) for its kernels: the
wheel may ship older batch and step laws. The values in training_golden.tsv
were produced from faiss commit b5f564c3caf134ca3a48bf52fd4d3200031829b1.

Each case is also run on data perturbed by a few float32 roundings, and must
give the same labels: no case hinges on a tie decided by the last bit.
"""

import importlib.util
import sys

import numpy as np


def load_reference(path):
    spec = importlib.util.spec_from_file_location(
        "e_means_reference", path + "/__init__.py", submodule_search_locations=[path])
    package = importlib.util.module_from_spec(spec)
    sys.modules["e_means_reference"] = package
    spec.loader.exec_module(package)
    from e_means_reference import base, e_means, e_means_balanced_numpy
    return base, e_means, e_means_balanced_numpy


base, e_means, balanced = load_reference(sys.argv[1])

N, D, K = 480, 3, 12
CASES = {
    "cost": dict(nepochs=3, batch_size=24),
    "cost_partial": dict(nepochs=0.75, batch_size=16),
    "cost_fractional": dict(nepochs=1.4, batch_size=32),
    "cost_restart": dict(nepochs=1, batch_size=16, closing_handover=False),
    "cost_replace": dict(nepochs=2, batch_size=80, alpha0=1.0),
    "mass": dict(nepochs=2, batch_size=24, unused_threshold=0.4),
    "none": dict(nepochs=2, batch_size=24, unused_threshold=0.0),
    "spherical": dict(nepochs=1, batch_size=16, spherical=True),
    "balanced": dict(nepochs=6, batch_size=60),
    "balanced_largest": dict(nepochs=4, batch_size=50, donor_rule="largest", unused_threshold=0.5),
    "balanced_split": dict(nepochs=4, batch_size=50, inplace_quantile=None, unused_threshold=0.5),
    "balanced_band": dict(nepochs=4, batch_size=50, lower_factor=0.7, upper_factor=1.3, u=0.1,
                          cap_anneal=False, cap_factor=1.2, unused_threshold=0.5),
}


def dataset():
    rng = np.random.default_rng(3)
    centres = 4 * rng.standard_normal((20, D))
    weights = rng.random(20) ** 3
    x = centres[rng.choice(20, N, p=weights / weights.sum())] + rng.standard_normal((N, D))
    # Initial centroids in one corner of the data: most must be revived.
    near = np.argsort(((x - x[0]) ** 2).sum(axis=1))[:2 * K]
    return x.astype("float32"), near[rng.permutation(len(near))[:K]]


def train(x, init, options):
    is_balanced = options.pop("balanced", False)
    parent = balanced.NumpyEmeansBalanced if is_balanced else e_means.NumpyEmeans
    uniforms, record = [], {}

    class Recorder(parent):
        """Records the axes, and the draws that pick donors (the other draws are unused)."""

        def begin(self, n, centroids):
            super().begin(n, centroids)
            if self._axes is not None:
                record["axes"] = self._axes.copy()
            stream, model = self._split_rng, self

            class Stream:
                def random_sample(self, k):
                    draw = stream.random_sample(k)
                    uniforms.extend(draw[model.donors])
                    return draw

            self._split_rng = Stream()

        def _choose_splits(self, rng):
            if self._unused_threshold is not None:
                limit = e_means._numpy_unused_threshold(self._usage, self.k, self._unused_threshold)
                self.donors = ~(self._usage < limit) & (self._usage > 0)
            return super()._choose_splits(rng)

        def _draw_donors(self, weights, receivers):
            self.donors = ~receivers & (weights > 0)
            return super()._draw_donors(weights, receivers)

    model = Recorder(D, K, **options)
    centroids, labels = model.train(x, x[init])
    record.update(
        centroids=centroids, labels=labels + 1, uniforms=np.array(uniforms),
        objective=np.array([stat["obj"] for stat in model.iteration_stats]),
        imbalance=np.array([stat["imbalance_factor"] for stat in model.iteration_stats]),
        nsplits=np.array([model.n_splits]))
    if is_balanced:
        stats = model.cap_stats
        record.update(bias=model.bias, ninplace=np.array([model.n_inplace]), cap=np.array(
            [stats[key] for key in ("steps", "moved", "evicted", "rounds", "left_over")]))
    elif model.closing_handover_stats is not None:
        stats = model.closing_handover_stats
        record["handover"] = np.array([stats["second"], stats["searched"]])
    return record


def write(case, key, value):
    value = np.asarray(value)
    # Dimensions as Julia sees them: the array is written in row-major order.
    shape = ",".join(map(str, value.shape[::-1]))
    text = " ".join(map(str, value.ravel().tolist() if value.dtype != np.float32 else value.ravel()))
    print("\t".join([case, key, shape, text]))


def main():
    x, init = dataset()
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    write("data", "points", x)
    write("data", "unit_points", unit)
    write("data", "init", init + 1)
    # Visiting order of each pass: it depends on the default seed and the pass only.
    write("data", "orders", np.stack([
        np.random.RandomState(base._epoch_seed(1234, e)).permutation(N) + 1 for e in range(6)]))
    noise = np.random.default_rng(4)
    for name, options in CASES.items():
        options = dict(options, balanced=True) if name.startswith("balanced") else options
        points = unit if options.get("spherical") else x
        record = train(points, init, dict(options))
        for _ in range(5):
            jitter = 1 + 3e-7 * noise.uniform(-1, 1, points.shape)
            again = train((points * jitter).astype("float32"), init, dict(options))
            if not np.array_equal(again["labels"], record["labels"]):
                raise SystemExit("case %s hinges on rounding: change its data" % name)
        for key, value in record.items():
            write(name, key, value)
        print(name, {k: record[k].tolist() for k in ("nsplits", "handover", "ninplace", "cap") if k in record},
              file=sys.stderr)


if __name__ == "__main__":
    main()
