import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import paired_seeds as ps  # noqa: E402

from rulebench import paired, sign_flip_p  # noqa: E402
from rulebench.stats import t95  # noqa: E402

SEEDS = list(range(3, 13))


def rows(seeds=SEEDS, effect=0.02):
    """backprop loses 5 points to harsh noise; dfa loses that minus `effect`. Every rule starts at 50%."""
    rng = np.random.default_rng(0)
    out = []
    for s in seeds:
        for r in ps.RULES:
            for n in ps.NOISE:
                acc = 0.50 + 0.001 * (s % 3)
                if n == "harsh":
                    acc -= 0.05 - (effect + 0.001 * rng.integers(-2, 3) if r == "dfa" and effect else 0)
                out.append(dict(rule=r, noise=n, seed=s, acc=round(acc, 4), diverged=False))
    return out


def decision(report):
    return report.split("Decision by the rule in PLAN.md: **")[1].split("**")[0]


def test_sign_flip_p_is_exact():
    assert sign_flip_p([1.0, 2.0, 3.0]) == pytest.approx(2 / 8)
    assert sign_flip_p([1.0, -1.0]) == pytest.approx(1.0)
    # 1, 2, -0.5: |sum| >= 2.5 for (+,+,+), (+,+,-) and their mirrors
    assert sign_flip_p([1.0, 2.0, -0.5]) == pytest.approx(4 / 8)


def test_paired_interval_and_counts():
    d = [0.8, 1.3, 1.5]
    p = paired(d)
    assert (p.n, p.positive) == (3, 3)
    assert p.mean == pytest.approx(1.2)
    half = 4.303 * np.std(d, ddof=1) / np.sqrt(3)
    assert (p.low, p.high) == (pytest.approx(1.2 - half), pytest.approx(1.2 + half))


def test_ties_are_not_wins():
    assert paired([0.0, 1.0, -1.0]).positive == 1


def test_float_dust_is_a_tie():
    assert ps.compare([45.6 - 43.5, 0.3], [2.1, 0.1 + 0.2]).positive == 0


@pytest.mark.parametrize("n", [0, 1, 21])
def test_paired_rejects_bad_sizes(n):
    with pytest.raises(ValueError):
        paired(np.ones(n))


def test_t95_is_never_too_narrow_past_the_table():
    assert t95(31) == pytest.approx(2.042)
    assert t95(22) == pytest.approx(2.086)


def test_primary_direction():
    assert decision(ps.analyze(rows(effect=0.02), SEEDS)) == "dfa lost less"
    assert decision(ps.analyze(rows(effect=-0.02), SEEDS)) == "dfa lost more"
    assert decision(ps.analyze(rows(effect=0), SEEDS)) == "no difference shown"


def test_diverged_run_blocks_the_decision():
    data = rows()
    data[0].update(diverged=True, acc=0.0)
    report = ps.analyze(data, SEEDS)
    assert decision(report).startswith("cannot be decided") and "Warning" in report


def test_old_seeds_never_get_a_decision():
    report = ps.analyze(rows([0, 1, 2]), [0, 1, 2])
    assert "Exploratory" in report and "Decision" not in report


def test_old_seeds_in_the_file_do_not_change_the_result():
    assert ps.analyze(rows([0, 1, 2]) + rows(), SEEDS) == ps.analyze(rows(), SEEDS)


def test_missing_run_is_an_error():
    with pytest.raises(ValueError, match="1 runs are missing"):
        ps.analyze(rows()[1:], SEEDS)


@pytest.mark.parametrize("bad", [[3], list(range(3, 24)), [2, 3], [3, 3], [99, 100]])
def test_bad_seeds_are_refused_up_front(bad):
    assert ps.check_seeds(bad)


def test_default_seeds_are_accepted():
    assert ps.check_seeds(SEEDS) is None


def test_mismatches():
    old, new = rows([0]), rows([0])
    assert ps.mismatches(new, dict(final=old)) == []
    new[4]["acc"] += 1e-4
    assert ps.mismatches(new, dict(final=old)) == [new[4]]


def test_resume_drops_a_torn_line_and_refuses_other_settings(tmp_path):
    log, config = tmp_path / "x.jsonl", {"epochs": 5}
    assert ps.resume(log, config) == []
    with log.open("a") as f:
        f.write(json.dumps({"seed": 3}) + "\n" + '{"seed": 4, "ac')
    assert ps.resume(log, config) == [{"seed": 3}]
    assert ps.resume(log, config) == [{"seed": 3}]
    with pytest.raises(SystemExit):
        ps.resume(log, {"epochs": 6})
