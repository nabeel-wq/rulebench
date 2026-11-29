"""Do feedback-alignment rules cope with noisy weights better than backprop?

Protocol: every rule gets the same learning-rate grid for every noise level,
chosen on validation data with a seed that is not reused. The test set is
touched only by the final runs.

    python experiments/cifar_noise.py --data path/to/cifar-10-batches-py
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import pickle
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rulebench import RULES, Noise, accuracy, cosine, forward, grads_from_deltas, softmax_error, train

SIZES = (3072, 256, 256, 10)
NOISE = {"clean": Noise(), "mild": Noise(0.1, 0.1), "harsh": Noise(0.5, 0.5)}
LRS = (0.003, 0.01, 0.03, 0.1)
TUNE_SEED, SEEDS = 100, (0, 1, 2)
N_VAL = 5000
_data = {}


def load(root):
    """CIFAR-10, split into train/val/test and standardized with train statistics."""

    def read(name):
        # The official files are pickles, so only point this at a copy you trust.
        with open(Path(root) / name, "rb") as f:
            d = pickle.load(f, encoding="bytes")
        return np.asarray(d[b"data"], dtype=np.float32) / 255, np.array(d[b"labels"])

    parts = [read(f"data_batch_{i}") for i in range(1, 6)]
    x, y = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    xt, yt = read("test_batch")
    cut = len(x) - N_VAL
    mean, std = x[:cut].mean(0), x[:cut].std(0) + 1e-6
    scale = lambda a: (a - mean) / std
    return {"train": (scale(x[:cut]), y[:cut]), "val": (scale(x[cut:]), y[cut:]), "test": (scale(xt), yt)}


def start_worker(cache):
    """Workers memory-map one shared copy of the data."""
    for split in ("train", "val", "test"):
        _data[split] = tuple(np.load(Path(cache) / f"{split}_{part}.npy", mmap_mode="r") for part in "xy")


def alignment(rule, net, x, y):
    """Cosine between the rule's gradient and the true one, per layer, without noise."""
    trace = forward(net.W, net.b, x)
    _, err = softmax_error(trace.logits, y)
    mine = grads_from_deltas(trace, rule.deltas(net.W, trace, err))
    true = grads_from_deltas(trace, RULES["backprop"]().deltas(net.W, trace, err))
    return [cosine(a[0], b[0]) for a, b in zip(mine, true)]


def run(job):
    name, noise_name, lr, seed, epochs, split = job
    rule, noise = RULES[name](), NOISE[noise_name]
    x, y = _data["train"]
    with np.errstate(all="ignore"):
        r = train(rule, SIZES, x, y, lr=lr, epochs=epochs, noise=noise, seed=seed)
        ok = bool(np.isfinite(r.losses[-1]))
        xe, ye = _data[split]
        acc = accuracy(r.net, xe, ye, noise, np.random.default_rng(1)) if ok else 0.0
        align = alignment(rule, r.net, *(a[:1000] for a in _data["val"])) if ok else None
    return dict(rule=name, noise=noise_name, lr=lr, seed=seed, split=split, acc=acc, diverged=not ok, alignment=align)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/cifar_noise.json")
    args = ap.parse_args()

    t0 = time.time()
    cells = [(r, n) for r in RULES for n in NOISE]
    cache = tempfile.mkdtemp(prefix="rulebench_")
    for split, arrays in load(args.data).items():
        for part, a in zip("xy", arrays):
            np.save(Path(cache) / f"{split}_{part}.npy", a)
    with ProcessPoolExecutor(args.workers, initializer=start_worker, initargs=(cache,)) as pool:
        tune = list(pool.map(run, [(r, n, lr, TUNE_SEED, args.epochs, "val") for r, n in cells for lr in LRS]))
        best = {}
        for r, n in cells:
            best[r, n] = max((t for t in tune if (t["rule"], t["noise"]) == (r, n)), key=lambda t: t["acc"])["lr"]
        print(f"tuning done in {time.time() - t0:.0f}s", flush=True)
        final = list(pool.map(run, [(r, n, best[r, n], s, args.epochs, "test") for r, n in cells for s in SEEDS]))

    print(f"{'rule':<10}{'noise':<8}{'lr':>7}{'mean':>8}{'min':>8}{'max':>8}  alignment by layer")
    for r, n in cells:
        rows = [f for f in final if (f["rule"], f["noise"]) == (r, n)]
        acc = [f["acc"] for f in rows]
        al = [f["alignment"] for f in rows if f["alignment"]]
        shown = np.round(np.mean(al, axis=0), 2).tolist() if al else "diverged"
        edge = " (edge of grid)" if best[r, n] in (LRS[0], LRS[-1]) else ""
        print(f"{r:<10}{n:<8}{best[r, n]:>7}{np.mean(acc):>8.3f}{min(acc):>8.3f}{max(acc):>8.3f}  {shown}{edge}")

    shutil.rmtree(cache, ignore_errors=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    config = dict(sizes=SIZES, lrs=LRS, epochs=args.epochs, seeds=SEEDS, tune_seed=TUNE_SEED,
                  noise={k: vars(v) for k, v in NOISE.items()})
    out.write_text(json.dumps(dict(config=config, tune=tune, final=final), indent=1))
    print(f"saved {out} after {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
