"""Deterministic, procedural training and validation. Test generator lives in digit_cases.py."""

import numpy as np

OPS = ("add", "sub", "copy", "reverse", "sort")
SYMBOLS = "+-CRS"
VOCAB = list("0123456789" + SYMBOLS + "=") + ["<eos>", "<pad>", "<unk>"]
EOS, PAD = 16, 17
WIDTH = np.array([5, 4, 8, 8, 8])


def canonical(ids):
    a, b = np.divmod(np.asarray(ids, dtype=np.int64), 10000)
    return np.minimum(a, b) * 10000 + np.maximum(a, b)


def bucket(ids):
    x = canonical(ids).astype(np.uint64)
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    return (x ^ (x >> 16)) % 100


def digits(n, w):
    return n[:, None] // (10 ** np.arange(w - 1, -1, -1)) % 10


def structured(rng, n):
    # Equal chance of a two-symbol alphabet or monotone inputs.
    d = rng.integers(10, size=(n, 8))
    d.sort(axis=1)
    d[::2] = d[::2, ::-1]
    m = n // 2
    ab = rng.integers(10, size=(m, 2))
    d[:m] = np.take_along_axis(ab, rng.integers(2, size=(m, 8)), axis=1)
    return d @ (10 ** np.arange(7, -1, -1))


def sample(rng, n, dev=False, hard=False):
    chunks = []
    while n:
        size = n * 25 if dev else n * 2
        x = structured(rng, size) if hard else rng.integers(10**8, size=size)
        h = bucket(x)
        accepted = x[((h >= 90) & (h < 95)) if dev else (h < 90)][:n]
        chunks.append(accepted)
        n -= len(accepted)
    return np.concatenate(chunks)


def batch(rng, n, dev=False):
    if dev:
        ids = np.r_[np.tile(sample(rng, n, True), 5), sample(rng, n, True, True)]
        ops = np.repeat([0, 1, 2, 3, 4, 4], n)
    else:
        h = n // 8
        ids = np.r_[sample(rng, n - h), sample(rng, h, hard=True)]
        ops = rng.integers(5, size=n)
        ops[-h:] = 4
    d = digits(ids, 8)
    a, b = np.divmod(ids, 10000)
    y = np.full((len(ids), 9), -100, dtype=np.int64)
    y[:, :8] = d
    for i, z in enumerate([a + b, (a - b) % 10000]):
        mask = ops == i
        y[mask, : WIDTH[i]] = digits(z[mask], WIDTH[i])
        y[mask, WIDTH[i] :] = -100
    y[ops == 3, :8] = d[ops == 3, ::-1]
    y[ops == 4, :8] = np.sort(d[ops == 4], axis=1)
    y[np.arange(len(ids)), WIDTH[ops]] = EOS
    x = np.column_stack(
        (ops + 10, d, np.full(len(ids), 15), np.where(y[:, :8] < 0, PAD, y[:, :8]))
    )
    return x, y
