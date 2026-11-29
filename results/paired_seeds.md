Seeds: 3, 4, 5, 6, 7, 8, 9, 10, 11, 12

Differences are in percentage points: mean [95% t-interval], pairs above zero, exact two-sided sign-flip p.

**Primary: dfa minus backprop, change in accuracy from clean to harsh (positive = dfa lost less)**

+0.66 [+0.00, +1.31], 8/10 positive, p=0.049

Same pair, accuracy under harsh noise (positive = dfa more accurate): +0.31 [-0.14, +0.76], 6/10 positive, p=0.152

Decision by the rule in PLAN.md: **dfa lost less**.

Everything below is secondary: 10 comparisons with the two above, not corrected for multiplicity.

**Mean test accuracy (min to max)**

| Rule | clean | mild | harsh |
|---|---|---|---|
| backprop | 45.93 (45.12 to 46.70) | 46.13 (45.27 to 46.91) | 42.99 (42.28 to 43.91) |
| fa | 45.24 (44.26 to 45.79) | 45.14 (44.48 to 45.87) | 42.18 (41.35 to 42.96) |
| dfa | 45.59 (44.87 to 46.05) | 45.59 (45.04 to 46.02) | 43.30 (42.77 to 44.37) |

**Change in accuracy from clean, mean (min to max)**

| Rule | mild | harsh |
|---|---|---|
| backprop | +0.20 (-0.36 to +0.47) | -2.94 (-4.40 to -1.74) |
| fa | -0.09 (-0.61 to +0.43) | -3.05 (-3.63 to -2.72) |
| dfa | +0.00 (-0.48 to +0.73) | -2.29 (-3.28 to -1.55) |

**That change minus backprop's (positive = the rule lost less)**

| Rule | mild | harsh |
|---|---|---|
| fa | -0.30 [-0.68, +0.08], 4/10 positive, p=0.115 | -0.12 [-0.74, +0.51], 4/10 positive, p=0.688 |
| dfa | -0.20 [-0.58, +0.18], 2/10 positive, p=0.262 | +0.66 [+0.00, +1.31], 8/10 positive, p=0.049 |

**Accuracy minus backprop's at the same noise (positive = the rule is more accurate)**

| Rule | clean | mild | harsh |
|---|---|---|---|
| fa | -0.69 [-1.17, -0.22], 2/10 positive, p=0.020 | -0.99 [-1.47, -0.51], 1/10 positive, p=0.004 | -0.81 [-1.31, -0.30], 2/10 positive, p=0.010 |
| dfa | -0.35 [-0.75, +0.06], 2/10 positive, p=0.072 | -0.55 [-0.84, -0.25], 1/10 positive, p=0.006 | +0.31 [-0.14, +0.76], 6/10 positive, p=0.152 |
