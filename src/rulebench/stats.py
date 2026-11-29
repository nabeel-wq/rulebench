"""Paired comparisons across seeds.

At a given seed, every rule and noise level starts from the same weights and
sees the same batches (see train()). Runs at the same seed are therefore
paired, and differences should be taken seed by seed rather than by comparing
each condition's spread.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np

# Two-sided 95% critical values of Student's t, by degrees of freedom.
_T95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
    9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042,
}


def t95(df: int) -> float:
    if df < 1:
        raise ValueError("need at least two pairs")
    if df in _T95:
        return _T95[df]
    return _T95[max(k for k in _T95 if k <= df)]  # conservative between and past table rows


def sign_flip_p(diffs) -> float:
    """Exact two-sided p-value of a paired sign-flip (randomization) test.

    Under the null that the two conditions are interchangeable, each paired
    difference is equally likely to have either sign. Counts how many of the
    2^n sign patterns give a mean at least as far from zero as the observed one.
    """
    d = np.asarray(diffs, dtype=float)
    if len(d) > 20:
        raise ValueError("exact test enumerates 2^n patterns; use n <= 20")
    observed = abs(d.mean())
    means = [abs((d * np.array(signs)).mean()) for signs in product((1, -1), repeat=len(d))]
    return sum(m >= observed - 1e-12 for m in means) / len(means)


@dataclass(frozen=True)
class Paired:
    n: int
    mean: float
    sd: float
    low: float  # 95% t-interval on the mean difference
    high: float
    positive: int  # pairs with a difference above zero
    p: float  # exact sign-flip p-value

    def __str__(self) -> str:
        return (f"{self.mean:+.2f} [{self.low:+.2f}, {self.high:+.2f}], "
                f"{self.positive}/{self.n} positive, p={self.p:.3f}")


def paired(diffs) -> Paired:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n < 2:
        raise ValueError("need at least two pairs")
    sd = float(d.std(ddof=1))
    half = t95(n - 1) * sd / np.sqrt(n)
    return Paired(n, float(d.mean()), sd, float(d.mean() - half), float(d.mean() + half),
                  int((d > 0).sum()), sign_flip_p(d))
