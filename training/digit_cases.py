"""Generate evaluations without training targets. Greedy scoring requires the end marker."""

from itertools import combinations, combinations_with_replacement, product

import numpy as np
from data import EOS, OPS, bucket, canonical, digits


def preview():
    rng = np.random.default_rng(1208)
    draw = rng.integers(0, 10**8, size=327680)
    old = rng.choice(np.unique(draw[bucket(draw) >= 95][:8192]), 4096, replace=False)
    a = np.arange(1, 10000, dtype=np.int64)
    a = a[a % 10 != 0]
    carry, borrow = a * 10000 + (10000 - a), 10000 * ((a // 1000) * 1000) + a
    carry, borrow = (v[bucket(v) >= 95] for v in (carry, borrow))
    pool = {
        int("".join(row))
        for ab in combinations("0123456789", 2)
        for row in product(ab, repeat=8)
    }
    for row in combinations_with_replacement("0123456789", 8):
        pool.update((int("".join(row)), int("".join(row[::-1]))))
    rem = np.setdiff1d(sorted(pool), np.r_[old, carry, borrow])
    hard = rem[bucket(rem) >= 95]
    assert list(map(len, (old, carry, borrow, hard))) == [4096, 504, 436, 3065]
    return old, carry, borrow, hard


def suite(confirm=False):
    old, carry, borrow, hard = preview()
    used = set(canonical(np.r_[old, carry, borrow, hard]).tolist())

    def fresh(seed, n):
        rng = np.random.default_rng(seed)
        result = []
        while len(result) < n:
            x = rng.integers(10**8, size=200000)
            x = x[bucket(x) >= 95]
            for value, k in zip(x, canonical(x)):
                if int(k) not in used:
                    used.add(int(k))
                    result.append(int(value))
                    if len(result) == n:
                        break
        return np.array(result)

    new = fresh(46903, 8192)
    # Draw the same distribution more efficiently by selecting an alphabet first.
    rng = np.random.default_rng(46904)
    alphabet = np.array(list(combinations(range(10), 3)))
    stress = []
    while len(stress) < 4096:
        ab = alphabet[rng.integers(len(alphabet), size=50000)]
        d = np.take_along_axis(ab, rng.integers(3, size=(len(ab), 8)), axis=1)
        delta = np.diff(d, axis=1)
        good = (np.diff(np.sort(d, axis=1), axis=1) != 0).sum(1) == 2
        x = d[good & (delta.min(1) < 0) & (delta.max(1) > 0)] @ (
            10 ** np.arange(7, -1, -1)
        )
        x = x[bucket(x) >= 95]
        for value, k in zip(x, canonical(x)):
            if int(k) not in used:
                used.add(int(k))
                stress.append(int(value))
                if len(stress) == 4096:
                    break
    rows = [
        (prefix + "_" + op, idx, arr)
        for prefix, arr in (("preview", old), ("fresh", new))
        for idx, op in enumerate(OPS)
    ]
    rows += [
        ("carry", 0, carry),
        ("borrow", 1, borrow),
        ("preview_stress", 4, hard),
        ("fresh_stress", 4, np.asarray(stress)),
    ]
    if confirm:
        held = fresh(74183, 8192)
        rows.extend(("confirm_" + op, idx, held) for idx, op in enumerate(OPS))
        rng = np.random.default_rng(74184)
        for op in range(2):
            selected = []
            while len(selected) < 2048:
                a = rng.integers(10000, size=100000)
                base = 10 ** rng.integers(2, 5, size=len(a))
                edge = (rng.integers(10000, size=len(a)) // base) * base
                edge = (edge + rng.integers(-3, 4, size=len(a))) % 10000
                val = a * 10000 + (edge - a) % 10000 if op == 0 else edge * 10000 + a
                val = val[bucket(val) >= 95]
                for num, k in zip(val, canonical(val)):
                    if int(k) not in used:
                        used.add(int(k))
                        selected.append(int(num))
                        if len(selected) == 2048:
                            break
            rows.append(("boundary_" + OPS[op], op, np.array(selected)))
    ids = np.concatenate([r[2] for r in rows])
    ops = np.concatenate([np.full(len(a), i) for _, i, a in rows])
    prompts = np.column_stack([ops + 10, digits(ids, 8), np.full(len(ids), 15)])
    gold = np.full((len(ids), 9), -1, dtype=np.int16)
    for i, (v, op) in enumerate(zip(ids, ops)):
        a, b = divmod(int(v), 10000)
        s = f"{v:08d}"
        answer = [
            f"{a + b:05d}",
            f"{(a - b) % 10000:04d}",
            s,
            s[::-1],
            "".join(sorted(s)),
        ][op]
        gold[i, : len(answer)] = list(map(int, answer))
        gold[i, len(answer)] = EOS
    assert (bucket(ids) >= 95).all()
    return {name: len(a) for name, _, a in rows}, prompts, gold
