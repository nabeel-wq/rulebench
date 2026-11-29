# Plan for the fresh-seed run

Written and committed before any fresh seed was run.

**Where the question comes from.** Seeds 0-2 in `results/cifar_noise.json`, compared pair by
pair, show both feedback rules losing less accuracy to harsh noise than backprop. Those
seeds suggested the question, so they cannot help answer it.

**Data.** Seeds 3 to 12, never run before. Same network, epochs and learning rates as the
earlier experiment. Seeds 0-2 are rerun only as a reproduction check: all 27 accuracies must
match exactly, or the run stops.

**Primary comparison (one).** For each seed, (dfa harsh - dfa clean) - (backprop harsh -
backprop clean), in test-accuracy points. Positive means dfa lost less.

**Decision rule.** Exact two-sided sign-flip test. If p < 0.05, the direction is the sign of
the mean. Otherwise no difference has been shown. If any fresh-seed run diverges, the primary
comparison is reported as undecided.

**Always reported next to it.** dfa minus backprop accuracy under harsh noise. Losing less
from a lower starting point is not the same as being better.

**Secondary.** All other comparisons, described without claims. They are not corrected for
multiplicity.

**No peeking.** The number of seeds is fixed. No seeds will be added after seeing the result.

**Known limits.** One network, one noise model, learning rates tuned on a single seed, and the
same evaluation-noise generator seed for every run.
