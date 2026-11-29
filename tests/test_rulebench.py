import numpy as np
import pytest

from rulebench import RULES, Noise, Rule, Substrate, accuracy, cosine, forward, grads_from_deltas, register, softmax_error, train

SIZES = (8, 16, 12, 3)


def blobs(n=600, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.random.default_rng(99).standard_normal((3, 8)) * 2
    y = rng.integers(0, 3, n)
    return (centers[y] + rng.standard_normal((n, 8))).astype(np.float32), y


def setup(rule_name):
    net = Substrate.mlp(SIZES, np.random.default_rng(1))
    rule = RULES[rule_name]()
    rule.bind(SIZES, np.random.default_rng(2))
    x, y = blobs(32)
    trace = forward(net.W, net.b, x)
    _, err = softmax_error(trace.logits, y)
    return net, x, y, trace, err, rule.deltas(net.W, trace, err)


def test_backprop_matches_finite_differences():
    net, x, y, trace, _, deltas = setup("backprop")
    grads = grads_from_deltas(trace, deltas)
    W = [w.astype(np.float64) for w in net.W]
    b = [c.astype(np.float64) for c in net.b]
    loss = lambda: softmax_error(forward(W, b, x.astype(np.float64)).logits, y)[0]
    eps = 1e-5
    for layer in range(3):
        for params, grad in ((W[layer], grads[layer][0]), (b[layer], grads[layer][1])):
            for flat in range(0, params.size, max(1, params.size // 10)):
                i = np.unravel_index(flat, params.shape)
                params[i] += eps
                up = loss()
                params[i] -= 2 * eps
                down = loss()
                params[i] += eps
                assert grad[i] == pytest.approx((up - down) / (2 * eps), abs=1e-5)


@pytest.mark.parametrize("name", ["backprop", "fa", "dfa"])
def test_delta_shapes_and_exact_output_layer(name):
    _, _, _, _, err, deltas = setup(name)
    assert [d.shape for d in deltas] == [(32, 16), (32, 12), (32, 3)]
    assert deltas[-1] is err


def test_fa_with_transposed_weights_is_backprop():
    net, _, _, trace, err, want = setup("backprop")
    rule = RULES["fa"]()
    rule.B = [w.T for w in net.W[1:]]
    for a, b in zip(rule.deltas(net.W, trace, err), want):
        assert np.allclose(a, b)


@pytest.mark.parametrize("name", ["fa", "dfa"])
def test_feedback_rules_ignore_forward_weights(name):
    net, _, _, trace, err, want = setup(name)
    rule = RULES[name]()
    rule.bind(SIZES, np.random.default_rng(2))
    for a, b in zip(rule.deltas([w * 0 for w in net.W], trace, err), want):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("name", ["backprop", "fa", "dfa"])
def test_rules_learn(name):
    x, y = blobs()
    xt, yt = blobs(seed=1)
    r = train(RULES[name](), SIZES, x, y, lr=0.05, epochs=15, batch=32)
    assert accuracy(r.net, xt, yt) > 0.9
    assert np.mean(r.losses[-10:]) < 0.5 * np.mean(r.losses[:10])


def test_hidden_layers_matter_for_the_update():
    """Guards against a rule that silently trains only the output layer."""
    x, y = blobs()
    for name in ("backprop", "fa", "dfa"):
        start = Substrate.mlp(SIZES, np.random.default_rng(np.random.SeedSequence(0).spawn(4)[0]))
        end = train(RULES[name](), SIZES, x, y, lr=0.05, epochs=1).net
        assert all(not np.allclose(a, b) for a, b in zip(start.W, end.W)), name


class Probe(Rule):
    """Records the inputs it sees and never changes the hidden layers."""

    def __init__(self):
        self.seen = []

    def deltas(self, W, trace, err):
        self.seen.append(trace.inputs[0].copy())
        return [np.zeros_like(s) for s in trace.slopes] + [err]


def test_every_noise_level_sees_the_same_batches():
    x, y = blobs()
    runs = []
    for noise in (Noise(), Noise(0.1, 0.0), Noise(0.1, 0.3)):
        p = Probe()
        train(p, SIZES, x, y, lr=0.01, epochs=2, noise=noise, seed=5)
        runs.append(np.concatenate(p.seen))
    assert np.array_equal(runs[0], runs[1]) and np.array_equal(runs[0], runs[2])


def test_reproducible_and_seed_dependent():
    x, y = blobs()
    go = lambda s: train(RULES["dfa"](), SIZES, x, y, lr=0.05, epochs=2, noise=Noise(0.1, 0.1), seed=s).losses
    assert go(0) == go(0)
    assert go(0) != go(1)


def test_read_noise_scale_and_no_side_effects():
    rng = np.random.default_rng(0)
    W = [rng.standard_normal((200, 200)).astype(np.float32) * 3]
    before = W[0].copy()
    read = Noise(read=0.1).readout(W, rng)[0]
    assert np.array_equal(W[0], before)
    assert (read - before).std() == pytest.approx(0.1 * np.sqrt((before**2).mean()), rel=0.05)


def test_write_noise_scale():
    out = Noise(write=0.3).written(np.ones((300, 300), np.float32), np.random.default_rng(0))
    assert out.mean() == pytest.approx(1, abs=0.01)
    assert out.std() == pytest.approx(0.3, rel=0.05)


def test_divergence_stops_instead_of_crashing():
    x, y = blobs()
    with np.errstate(all="ignore"):
        r = train(RULES["backprop"](), SIZES, x, y, lr=1e39, epochs=3, batch=32)
    assert not np.isfinite(r.losses[-1]) and len(r.losses) < 3 * (600 // 32)


def test_register_rejects_duplicates():
    with pytest.raises(ValueError):
        register("backprop")(Rule)


def test_cosine():
    a = np.array([1.0, 0.0])
    assert cosine(a, a) == pytest.approx(1)
    assert cosine(a, np.array([0.0, 2.0])) == pytest.approx(0)


def test_read_noise_reaches_the_forward_pass():
    x, y = blobs()
    clean, noisy = (train(Probe(), SIZES, x, y, lr=0.01, epochs=1, noise=n).losses[0] for n in (Noise(), Noise(read=0.5)))
    assert clean != noisy


def test_write_noise_reaches_the_weights():
    x, y = blobs()
    clean, noisy = (train(Probe(), SIZES, x, y, lr=0.01, epochs=1, noise=n).net.W[-1] for n in (Noise(), Noise(write=0.5)))
    assert not np.allclose(clean, noisy)


def test_read_noise_reaches_evaluation():
    x, y = blobs()
    net = train(RULES["backprop"](), SIZES, x, y, lr=0.05, epochs=10, batch=32).net
    assert accuracy(net, x, y, Noise(read=5.0), np.random.default_rng(0)) < accuracy(net, x, y) - 0.1
