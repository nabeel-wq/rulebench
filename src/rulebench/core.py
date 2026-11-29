"""Substrate, shared forward pass, shared optimizer and simulated weight noise.

Everything here is identical for every learning rule. A rule only decides how
the output error becomes a weight gradient (see rules.py).
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Substrate:
    """The weights, and nothing else."""

    W: list[np.ndarray]
    b: list[np.ndarray]

    @classmethod
    def mlp(cls, sizes, rng) -> "Substrate":
        pairs = list(zip(sizes[:-1], sizes[1:]))
        return cls(
            [(rng.standard_normal((i, o)) * np.sqrt(1 / i)).astype(np.float32) for i, o in pairs],
            [np.zeros(o, dtype=np.float32) for _, o in pairs],
        )


@dataclass
class Trace:
    """What the forward pass leaves behind for a rule to use."""

    inputs: list[np.ndarray]  # input to each layer
    slopes: list[np.ndarray]  # activation derivative at each hidden layer
    logits: np.ndarray


def forward(W, b, x) -> Trace:
    inputs, slopes = [x], []
    for w, c in zip(W[:-1], b[:-1]):
        h = np.tanh(inputs[-1] @ w + c)
        inputs.append(h)
        slopes.append(1 - h * h)
    return Trace(inputs, slopes, inputs[-1] @ W[-1] + b[-1])


def softmax_error(logits, y):
    """Mean cross-entropy, and its gradient with respect to the logits."""
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    rows = np.arange(len(y))
    loss = float(-np.log(p[rows, y] + 1e-12).mean())
    p[rows, y] -= 1
    return loss, p / len(y)


def grads_from_deltas(trace, deltas):
    """Every rule ends here: gradient = layer input times that layer's delta."""
    return [(x.T @ d, d.sum(axis=0)) for x, d in zip(trace.inputs, deltas)]


@dataclass(frozen=True)
class Noise:
    """Simulated analog weights.

    read:  each use of a weight matrix sees fresh Gaussian noise, scaled to
           the matrix's RMS. Applies in training and evaluation.
    write: each element of an update lands scaled by 1 + N(0, write).

    Biases and optimizer state stay exact.
    """

    read: float = 0.0
    write: float = 0.0

    def readout(self, W, rng):
        if not self.read:
            return W
        return [
            w + rng.standard_normal(w.shape, dtype=np.float32) * np.float32(self.read * np.sqrt((w**2).mean()))
            for w in W
        ]

    def written(self, dW, rng):
        if not self.write:
            return dW
        return dW * (1 + np.float32(self.write) * rng.standard_normal(dW.shape, dtype=np.float32))


def cosine(a, b) -> float:
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def accuracy(net, x, y, noise=Noise(), rng=None, batch=1000) -> float:
    hits = 0
    for i in range(0, len(x), batch):
        W = noise.readout(net.W, rng)
        hits += int((forward(W, net.b, x[i : i + batch]).logits.argmax(1) == y[i : i + batch]).sum())
    return hits / len(x)


@dataclass
class Result:
    net: Substrate
    losses: list[float]


def train(rule, sizes, x, y, *, lr, epochs, batch=128, momentum=0.9, noise=Noise(), seed=0) -> Result:
    """Train one network.

    Separate random streams keep the initial weights and batch order the same
    for every rule and noise level at a given seed.
    """
    init_rng, rule_rng, order_rng, noise_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    net = Substrate.mlp(sizes, init_rng)
    rule.bind(sizes, rule_rng)
    vW = [np.zeros_like(w) for w in net.W]
    vb = [np.zeros_like(c) for c in net.b]
    losses = []
    for _ in range(epochs):
        order = order_rng.permutation(len(x))
        for i in range(0, len(x) - batch + 1, batch):
            idx = order[i : i + batch]
            W = noise.readout(net.W, noise_rng)
            trace = forward(W, net.b, x[idx])
            loss, err = softmax_error(trace.logits, y[idx])
            losses.append(loss)
            for k, (gW, gb) in enumerate(grads_from_deltas(trace, rule.deltas(W, trace, err))):
                vW[k] = momentum * vW[k] + gW
                vb[k] = momentum * vb[k] + gb
                net.W[k] -= lr * noise.written(vW[k], noise_rng)
                net.b[k] -= lr * vb[k]
            if not np.isfinite(loss):
                return Result(net, losses)
    return Result(net, losses)
