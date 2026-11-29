"""Learning rules. Each turns the output error into one delta per layer."""

import numpy as np

RULES: dict[str, type] = {}


def register(name):
    def add(cls):
        if name in RULES:
            raise ValueError(f"rule {name!r} is already registered")
        RULES[name] = cls
        return cls

    return add


class Rule:
    def bind(self, sizes, rng) -> None:
        """Create any fixed feedback weights. Called once before training."""

    def deltas(self, W, trace, err) -> list[np.ndarray]:
        """Return dLoss/d(pre-activation), or a stand-in for it, per layer.

        W is the weights as read (noise included), trace the forward pass, and
        err the exact gradient at the logits. The last delta is always err.
        """
        raise NotImplementedError


def _feedback(rows, cols, rng):
    return (rng.standard_normal((rows, cols)) * np.sqrt(1 / cols)).astype(np.float32)


def _layerwise(feedback, trace, err):
    """Carry the error back one layer at a time through `feedback`."""
    out = [err]
    for F, slope in zip(reversed(feedback), reversed(trace.slopes)):
        out.append((out[-1] @ F) * slope)
    return out[::-1]


@register("backprop")
class Backprop(Rule):
    """Error travels back through the transposed forward weights."""

    def deltas(self, W, trace, err):
        return _layerwise([w.T for w in W[1:]], trace, err)


@register("fa")
class FeedbackAlignment(Rule):
    """Error travels back layer by layer through fixed random weights."""

    def bind(self, sizes, rng):
        self.B = [_feedback(o, i, rng) for i, o in zip(sizes[1:-1], sizes[2:])]

    def deltas(self, W, trace, err):
        return _layerwise(self.B, trace, err)


@register("dfa")
class DirectFeedbackAlignment(Rule):
    """The output error jumps straight to each hidden layer."""

    def bind(self, sizes, rng):
        self.B = [_feedback(sizes[-1], h, rng) for h in sizes[1:-1]]

    def deltas(self, W, trace, err):
        return [(err @ B) * s for B, s in zip(self.B, trace.slopes)] + [err]
