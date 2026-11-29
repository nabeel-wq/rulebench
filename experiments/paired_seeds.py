"""Fresh seeds, analysed in pairs: does dfa lose less to harsh noise than backprop?

The question, the primary comparison and the decision rule were fixed in
experiments/PLAN.md before any fresh seed was run. Seeds 0-2 suggested the
question, so here they only check that the earlier runs reproduce.

    python experiments/paired_seeds.py --data path/to/cifar-10-batches-py
    python experiments/paired_seeds.py --analyze results/paired_seeds.json

Every finished run is saved at once. Rerun the same command to resume.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from cifar_noise import NOISE, SEEDS, TUNE_SEED, load, run, start_worker  # noqa: E402

from rulebench import RULES, paired  # noqa: E402

BASELINE = "backprop"
PRIMARY = ("dfa", "harsh")
MAX_SEEDS = 20  # the exact test enumerates 2^n sign patterns


def tuned_lrs(base):
    """The learning rate cifar_noise.py picked for each rule and noise level, on validation data."""
    best = {}
    for t in base["tune"]:
        key = (t["rule"], t["noise"])
        if key not in best or t["acc"] > best[key]["acc"]:
            best[key] = t
    return {k: v["lr"] for k, v in best.items()}


def key(row):
    return row["rule"], row["noise"], row["seed"]


def table(final, seeds):
    """acc[rule][noise] in percentage points, one value per seed. Refuses incomplete data."""
    found = {key(f): 100 * f["acc"] for f in final}
    missing = [(r, n, s) for r in RULES for n in NOISE for s in seeds if (r, n, s) not in found]
    if missing:
        raise ValueError(f"{len(missing)} runs are missing, for example {missing[0]}")
    return {r: {n: np.array([found[r, n, s] for s in seeds]) for n in NOISE} for r in RULES}


def compare(a, b):
    # Accuracies are k/10000; rounding removes float dust so that ties count as ties.
    return paired(np.round(np.asarray(a) - np.asarray(b), 9))


def analyze(final, seeds) -> str:
    acc = table(final, seeds)
    rules = [r for r in RULES if r != BASELINE]
    noisy = [n for n in NOISE if n != "clean"]
    change = {r: {n: acc[r][n] - acc[r]["clean"] for n in noisy} for r in RULES}
    fresh = not set(seeds) & set(SEEDS)

    out = [f"Seeds: {', '.join(map(str, seeds))}", ""]
    if not fresh:
        out += ["**Exploratory only:** includes seeds that suggested the question.", ""]
    diverged = [f for f in final if f["diverged"] and f["seed"] in seeds]
    if diverged:
        out += [f"**Warning:** {len(diverged)} diverged runs are scored 0: "
                + ", ".join(f"{r}/{n}/{s}" for r, n, s in map(key, diverged)), ""]
    out += ["Differences are in percentage points: mean [95% t-interval], pairs above zero, "
            "exact two-sided sign-flip p.", ""]

    r, n = PRIMARY
    main = compare(change[r][n], change[BASELINE][n])
    out += [f"**Primary: {r} minus {BASELINE}, change in accuracy from clean to {n} "
            f"(positive = {r} lost less)**", "", str(main), "",
            f"Same pair, accuracy under {n} noise (positive = {r} more accurate): "
            f"{compare(acc[r][n], acc[BASELINE][n])}", ""]
    if fresh:
        verdict = "cannot be decided (diverged runs)" if diverged else \
            f"{r} lost less" if main.p < 0.05 and main.mean > 0 else \
            f"{r} lost more" if main.p < 0.05 else "no difference shown"
        out += [f"Decision by the rule in PLAN.md: **{verdict}**.", ""]

    def grid(title, rows, cols, cell):
        return [f"**{title}**", "", "| Rule | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)] + \
            [f"| {r} | " + " | ".join(cell(r, n) for n in cols) + " |" for r in rows] + [""]

    out += ["Everything below is secondary: 10 comparisons with the two above, not corrected for multiplicity.", ""]
    out += grid("Mean test accuracy (min to max)", RULES, list(NOISE),
                lambda r, n: f"{acc[r][n].mean():.2f} ({acc[r][n].min():.2f} to {acc[r][n].max():.2f})")
    out += grid("Change in accuracy from clean, mean (min to max)", RULES, noisy,
                lambda r, n: f"{change[r][n].mean():+.2f} ({change[r][n].min():+.2f} to {change[r][n].max():+.2f})")
    out += grid(f"That change minus {BASELINE}'s (positive = the rule lost less)", rules, noisy,
                lambda r, n: str(compare(change[r][n], change[BASELINE][n])))
    out += grid(f"Accuracy minus {BASELINE}'s at the same noise (positive = the rule is more accurate)", rules,
                list(NOISE), lambda r, n: str(compare(acc[r][n], acc[BASELINE][n])))
    return "\n".join(out).rstrip()


def mismatches(final, base):
    old = {key(f): f["acc"] for f in base["final"]}
    return [f for f in final if key(f) in old and f["acc"] != old[key(f)]]


def resume(path, config):
    """Finished runs from an interrupted attempt with the same settings."""
    if not path.exists():
        path.write_text(json.dumps(config) + "\n")
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break  # the line being written when the run was killed
    if not rows or rows[0] != config:
        raise SystemExit(f"{path} is from a run with other settings; move it away first")
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows[1:]


def check_seeds(seeds):
    if len(set(seeds)) != len(seeds):
        return "seeds must be distinct"
    if not 2 <= len(seeds) <= MAX_SEEDS:
        return f"need 2 to {MAX_SEEDS} seeds"
    if set(seeds) & ({TUNE_SEED} | set(SEEDS)):
        return f"seeds {SEEDS} suggested the question and {TUNE_SEED} tuned it; use fresh ones"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", help="results JSON to analyse; skips training")
    ap.add_argument("--data", help="path to cifar-10-batches-py")
    ap.add_argument("--base", default="results/cifar_noise.json", help="where the tuned learning rates come from")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(3, 13)))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/paired_seeds.json")
    args = ap.parse_args()

    if args.analyze:
        saved = json.loads(Path(args.analyze).read_text())
        print(analyze(saved["final"], saved["config"]["seeds"]))
        return
    if not args.data:
        ap.error("--data is required unless --analyze is given")
    if problem := check_seeds(args.seeds):
        ap.error(problem)

    t0 = time.time()
    base = json.loads(Path(args.base).read_text())
    lrs, epochs = tuned_lrs(base), base["config"]["epochs"]
    config = dict(seeds=args.seeds, reproduced_seeds=list(SEEDS), epochs=epochs, numpy=np.__version__,
                  python=sys.version.split()[0], lrs={f"{r}/{n}": lr for (r, n), lr in lrs.items()})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_suffix(".partial.jsonl")
    final = resume(log, config)
    done = {key(f) for f in final}

    cache = tempfile.mkdtemp(prefix="rulebench_")
    try:
        for split, arrays in load(args.data).items():
            for part, a in zip("xy", arrays):
                np.save(Path(cache) / f"{split}_{part}.npy", a)
        with ProcessPoolExecutor(args.workers, initializer=start_worker, initargs=(cache,)) as pool:
            # Old seeds first: fresh ones are only worth running if those reproduce.
            for phase, seeds in (("reproduce", SEEDS), ("fresh", args.seeds)):
                jobs = [(r, n, lrs[r, n], s, epochs, "test") for s in seeds for r in RULES for n in NOISE
                        if (r, n, s) not in done]
                for i, f in enumerate(as_completed([pool.submit(run, j) for j in jobs]), 1):
                    final.append(f.result())
                    with log.open("a") as fh:
                        fh.write(json.dumps(final[-1]) + "\n")
                    print(f"{phase} {i}/{len(jobs)} after {time.time() - t0:.0f}s", flush=True)
                if phase == "reproduce" and (bad := mismatches(final, base)):
                    raise SystemExit(f"{len(bad)} earlier runs did not reproduce, stopping: {[key(f) for f in bad]}")
    finally:
        shutil.rmtree(cache, ignore_errors=True)

    final.sort(key=lambda f: (f["seed"], list(RULES).index(f["rule"]), list(NOISE).index(f["noise"])))
    out.write_text(json.dumps(dict(config=config, final=final), indent=1))
    log.unlink()
    report = analyze(final, args.seeds)
    out.with_suffix(".md").write_text(report + "\n")
    print(report)
    print(f"saved {out} and {out.with_suffix('.md')} after {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
