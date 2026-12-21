"""Standalone CPU generator prototypes for HilbertDelta evolution, V=64, T=64.

Run directly for DEV diagnostics. No dependency on a particular v3 checkout.
generate() returns arrays for one-step teacher-forced training and evaluation.
For paired tasks request an even batch and keep adjacent rows together.
"""

from __future__ import annotations

import hashlib

import numpy as np

E, V, OPEN, CLOSE, Q, PAD, EXEC, SEQ, MEM = 42, 50, 34, 38, 59, 60, 61, 62, 63
SLICES = {"scope": (V, V + 8), "path": (V, V + 8), "regime": (32, 34)}


def _scope(rng, deep):
    # Four bindings, then 2..5 nested scopes. Rebind two random names per scope.
    names = rng.permutation(8)[:4].tolist()
    state = dict(zip(names, rng.permutation(8)[:4].tolist()))
    row = [EXEC, Q]
    for e, v in state.items():
        row.extend([E + e, V + v])
    depth = 5 if deep else int(rng.integers(2, 5))
    stack = []
    for _ in range(depth):
        stack.append(state.copy())
        row.append(OPEN)
        for e in rng.permutation(names)[:2].tolist():
            state[e] = (state[e] + int(rng.integers(1, 8))) % 8
            row.extend([E + e, V + state[e]])
        row.extend(rng.integers(32, size=int(rng.integers(3))).tolist())
    for _ in range(int(rng.integers(depth))):
        row.append(CLOSE)
        state = stack.pop()
    outer = stack[-1]
    name = int(rng.choice([e for e in names if state[e] != outer[e]]))
    tail = rng.integers(32, size=int(rng.integers(1, 8))).tolist() + [Q, E + name]
    # One-symbol intervention, same length, queried answer necessarily changes.
    variants = [row + [PAD] + tail + [V + state[name]], row + [CLOSE] + tail + [V + outer[name]]]
    return variants, [next(row[i + 1] for i in reversed(range(len(row))) if row[i] == E + name)] * 2


def _path(rng, split, deep):
    # Two distinct shuffled graphs with identical token counts. Swap destinations
    # of one edge on the path and one elsewhere. Split on canonical edge tables.
    length = 5 if deep else int(rng.integers(2, 4))
    start = int(rng.integers(8))

    def follow(graph):
        x = start
        path = []
        for _ in range(length):
            path.append(x)
            x = graph[x]
        return path, x

    def allowed(graph):
        bucket = hashlib.sha256(bytes(graph)).digest()[0] % 10
        return ("train" if bucket < 6 else "dev" if bucket < 8 else "test") == split

    for _ in range(5000):
        graph = rng.permutation(8).tolist()
        route, end = follow(graph)
        if not allowed(graph):
            continue
        alt = graph.copy()
        a = int(rng.choice(route))
        b = int(rng.choice(sorted(set(range(8)) - set(route))))
        alt[a], alt[b] = alt[b], alt[a]
        _, changed = follow(alt)
        if changed != end and allowed(alt):
            break
    else:
        raise RuntimeError("Unable to sample a disjoint graph pair")
    order = rng.permutation(8)
    noise = rng.integers(32, size=int(rng.integers(0, 12))).tolist()

    def encode(g, y):
        row = [MEM, Q]
        for x in order:
            row.extend([E + int(x), V + g[x]])
        return row + noise + [Q, E + start, length, V + y]

    return [encode(graph, end), encode(alt, changed)], [V + graph[start], V + alt[start]]


def _regime(rng, split, deep):
    # A two-state Markov chain. The training signal at intermediate steps
    # is the next noisy observation. Only the single final answer is scored.
    hazard, error = {"train": (0.05, 0.15), "dev": (0.07, 0.18), "test": (0.04, 0.20)}[split]
    if deep:
        hazard, error = {"train": (0.025, 0.25), "dev": (0.02, 0.30), "test": (0.03, 0.28)}[split]
    latent = int(rng.integers(2))
    obs = []
    prob = 0.5
    for _ in range(int(rng.integers(28, 60))):
        latent ^= int(rng.random() < hazard)
        x = latent ^ int(rng.random() < error)
        obs.append(x)
        prior = hazard + (1 - 2 * hazard) * prob
        like = 1 - error if x else error
        prob = prior * like / (prior * like + (1 - prior) * (1 - like))
    return [SEQ, Q] + obs + [Q, 32 + latent], 32 + obs[-1], float(prob)


def generate(name, rng, n, split="train", *, deep=False):
    """Emit n rows, one scored position each. All inputs in 0..63.

    deep=True is an extrapolation diagnostic. RNG streams must be disjoint
    across splits. Only tokens go into the model. The remainder is metadata.
    """
    if name not in SLICES or split not in ("train", "dev", "test") or n < 1:
        raise ValueError((name, split, n))
    paired = name != "regime"
    if paired and n % 2:
        raise ValueError("Paired tasks require even n")
    tokens = np.zeros((n, 64), dtype=np.int64)
    mask = np.zeros_like(tokens, dtype=bool)
    shortcut = np.empty(n, dtype=np.int64)
    oracle = np.full(n, 0.5)
    for i in range(0, n, 2 if paired else 1):
        if name == "regime":
            row, pred, oracle[i] = _regime(rng, split, deep)
            variants, preds = [row], [pred]
        elif name == "scope":
            variants, preds = _scope(rng, deep)
        else:
            variants, preds = _path(rng, split, deep)
        if paired and rng.random() < 0.5:
            variants.reverse()
            preds.reverse()
        filler = rng.integers(32, size=64 - len(variants[0]))
        for j, (row, pred) in enumerate(zip(variants, preds)):
            tokens[i + j, : len(row)] = row
            mask[i + j, len(row) - 1] = True
            shortcut[i + j] = pred
            # Ordinary data padding. Avoid training on a deterministic constant tail.
            tokens[i + j, len(row) :] = filler
    item = {
        "tokens": tokens,
        "mask": mask,
        "valid_slice": SLICES[name],
        "paired": paired,
        "shortcut_name": {
            "scope": "last_assignment",
            "path": "one_hop",
            "regime": "last_observation",
        }[name],
        "shortcut_acc": float((tokens[mask] == shortcut).mean()),
    }
    if name == "regime":
        item["oracle_p1"] = oracle
    return item


def _decode(name, row):
    if name == "path":
        g = dict(zip(row[2:18:2] - E, row[3:18:2] - V))
        v = row[-3] - E
        for _ in range(row[-2]):
            v = g[v]
        return V + v
    stack = [{}]
    for i in range(2, len(row) - 3):
        t = row[i]
        if t == OPEN:
            stack.append({})
        elif t == CLOSE:
            stack.pop()
        elif E <= t < E + 8:
            stack[-1][t] = row[i + 1]
    return next(s[row[-2]] for s in reversed(stack) if row[-2] in s)


def check_splits():
    for i, name in enumerate(SLICES):
        for deep in (True, False):
            train = set()
            for s, split in enumerate(("train", "dev")):
                batch = generate(
                    name, np.random.default_rng(2027 + i + 100 * s), 1024, split, deep=deep
                )
                assert batch["tokens"].shape == (1024, 64)
                for x, m in zip(batch["tokens"], batch["mask"]):
                    if batch["paired"]:
                        assert _decode(name, x[: m.argmax() + 1]) == x[m][0]
                    if name == "path":
                        edges = tuple(sorted(zip(x[2:18:2], x[3:18:2])))
                        if split == "train":
                            train.add(edges)
                        else:
                            assert edges not in train
    print("12288 additional train/dev rows OK")


def check():
    check_splits()
    for name, (lo, hi) in SLICES.items():
        for deep in (False, True):
            item = generate(name, np.random.default_rng(20261218), 512, "dev", deep=deep)
            x, m = item["tokens"], item["mask"]
            assert x.shape == (512, 64) and x.min() >= 0 and x.max() < 64 and (m.sum(1) == 1).all()
            y = x[m]
            assert ((lo <= y) & (y < hi)).all()
            if item["paired"]:
                assert (y[::2] != y[1::2]).all()
                for i, row in enumerate(x):
                    prefix = row[: m[i].argmax() + 1]
                    assert _decode(name, prefix) == y[i]
                    if i % 2 == 1:
                        diff = (prefix[:-1] != x[i - 1, : len(prefix) - 1]).sum()
                        assert diff == (1 if name == "scope" else 2)
                reference = "interpreter=100%"
            else:
                p = item["oracle_p1"]
                assert ((0 < p) & (p < 1)).all()
                reference = f"known-law filter={np.mean((p > 0.5) == (y == 33)):.1%}"
            print(
                name,
                "stress" if deep else "standard",
                item["shortcut_name"],
                f"{item['shortcut_acc']:.1%}",
                reference,
            )


if __name__ == "__main__":
    check()
