# rulebench

Compare neural-network learning rules on **one shared network**, with simulated noisy weights.

Comparisons of backprop alternatives often change the architecture along with the rule.
Here the two cannot mix:

- **Substrate:** the weights, and nothing else.
- **Forward pass, optimizer, noise:** shared by every rule.
- **Rule:** turns the output error into one delta per layer. That is all it can do.

Included: backprop, feedback alignment (`fa`), direct feedback alignment (`dfa`).

## Add a rule

```python
from rulebench import Rule, register

@register("my_rule")
class MyRule(Rule):
    def bind(self, sizes, rng):
        ...                       # fixed feedback weights, if any

    def deltas(self, W, trace, err):
        return [...]              # one per layer, the last one is err
```

## Install and test

```bash
pip install -e ".[test]"
python -m pytest
```

NumPy only. Backprop is checked against finite differences.

## Experiment

`experiments/cifar_noise.py` trains every rule on CIFAR-10 (you supply the Python-version
batches) under clean, mild and harsh weight noise. Each rule gets the same learning-rate
grid per noise level, tuned on validation data. The test set is used only for final runs.

Test accuracy, mean of 3 seeds (min to max), 3072-256-256-10 tanh MLP, 5 epochs:

| Rule | Clean | Mild (10% read and write) | Harsh (50% read and write) |
|---|---|---|---|
| backprop | 46.3% (45.7 to 47.2) | 46.3% (46.1 to 46.5) | 43.0% (42.6 to 43.5) |
| fa | 45.4% (45.1 to 45.5) | 45.1% (44.9 to 45.3) | 42.8% (42.4 to 43.5) |
| dfa | 45.6% (45.4 to 45.8) | 45.8% (45.8 to 45.9) | 43.5% (43.2 to 44.1) |

- **Mild noise changed no rule's mean by more than 0.3 points.**
- **Harsh noise cost every rule 2 to 3.3 points.** Backprop lost the most and `dfa` the
  least, but the harsh accuracies overlap. Three seeds and one setup cannot show that any
  rule is more robust.
- **The feedback rules came close to backprop without following its gradient.** After
  training, their first-layer gradient had a cosine of 0.64 to 0.71 with the true one.

No run diverged and every chosen learning rate (0.01) was inside the grid. Each rate was
tuned on one seed. All 63 runs are in `results/cifar_noise.json`.

### Ten fresh seeds, compared in pairs

At a given seed every rule and noise level starts from the same weights and sees the same
batches, so runs can be compared seed by seed. Paired that way, the three seeds above hinted
that both feedback rules lose less to harsh noise than backprop. Seeds that suggest an idea
cannot confirm it, so one comparison and its decision rule were
[committed first](experiments/PLAN.md), then tested on seeds 3 to 12.

**Primary: `dfa` lost 0.66 points less than backprop to harsh noise** (95% t-interval 0.00 to
1.31, 8 of 10 seeds, exact sign-flip p = 0.049). That passes the planned 0.05 threshold, but
only just, and the effect is about half the 1.20 that the first three seeds suggested.

**`dfa` was not shown to be more accurate.** Differences from backprop, in test-accuracy points:

| Rule | Clean | Mild | Harsh |
|---|---|---|---|
| fa | -0.69 [-1.17, -0.22] | -0.99 [-1.47, -0.51] | -0.81 [-1.31, -0.30] |
| dfa | -0.35 [-0.75, +0.06] | -0.55 [-0.84, -0.25] | +0.31 [-0.14, +0.76] |

Mean and 95% t-interval, secondary and not corrected for multiplicity. Part of `dfa` losing
less is that it started lower.

**The `fa` hint did not hold up:** 0.12 points *more* lost than backprop [0.51 less to 0.74 more].

All 27 earlier runs reproduced exactly and no run diverged. Full tables are in
`results/paired_seeds.md`.

```bash
python experiments/paired_seeds.py --data path/to/cifar-10-batches-py   # resumable
python experiments/paired_seeds.py --analyze results/paired_seeds.json  # no training
```

## Limits

- One network, one noise model and five epochs, so the result above is about this setup only.
- Learning rates were tuned on one seed. Every run is evaluated with the same noise generator seed.
- A small tanh MLP, so accuracies are far below a CNN's.
- Noise is simulated Gaussian read and write noise, not a model of any particular device.
- Biases and optimizer state stay exact, and rules see the weights as read in the forward pass.
- A rule cannot use a different forward pass, which rules out forward-forward for now.
