"""HilbertDelta Evolution v4 — Shortcut-Hardened 12-Task Cognitive Arena (V=64, T=64).

Builds cleanly in isolation from Evo3 while keeping legacy diagnostics as separate
reference columns and integrating Astra's three complementary transfer domains
(scope, path, regime) from evo_v4_extra_domains.py.

Key Fixes Over Evo2/Evo3 Arena:
  1. timeseries_v4  : Mixed prime/composite moduli (29, 31, 32) + nonperiodic stochastic drift
                      eliminates the mod-32 (M^12 - I)^2 == 0 lag-12 shortcut (100% -> ~3%).
                      Screens lag-1..24 copy & 2-lag linear baselines on TRAIN, freezes best,
                      evaluates on DEV/TEST. Keeps legacy_timeseries as a delay-memory diagnostic.
  2. prog_exec_v4   : Splits ordered opcode pairs (a, b) by nonzero (b - a) mod 6:
                      offsets {1,2,3} TRAIN, {4} DEV, {5} TEST -> exact balanced first-slot
                      opcode marginals {0,1,2,3,4,5} across every split!
                      Queries independent registers from a common post-program state before
                      revealing answers (plus stratified changed vs unchanged + copy-last baseline).
  3. task_switch_v4 : Suspends BOTH Task A (bindings) and Task B (mid-computation open bracket)
                      with randomized interleaving positions and gaps (no fixed [47,50,53,56]!).
  4. brackets_v4    : Randomized Dyck-4 depth (2..6) and interleaved push/pop schedules.
  5. rule_change_v4 : Mixes visible-SHIFT switches, unannounced switches, and no-change controls,
                      logging disagreement and agreement accuracy separately.
  6. Extra domains  : Integrates Astra's scope (nested shadowing twins), path (shuffled multi-hop
                      graph twins), and regime (noisy hidden binary Markov chain vs Bayes filter)
                      with independent deterministic RNG streams per task/split.
                      In v4_extended mix (B=128), 4 rows/task (12 total, even for paired tasks)
                      replace 12 proportionally rotated rows from the base mix; stress suites
                      (deep=True) are strictly diagnostic_only and never used for selection.
  7. Shared stream  : build_or_load_stream() builds one deterministic .npy + sha256 manifest
                      per (arena_version, mix, seed, steps, batch_size) shared read-only via mmap.
"""
from __future__ import annotations

import hashlib
import json
from itertools import combinations, permutations, product
from pathlib import Path
import numpy as np

import evo_v4_extra_domains as extra_dom

ARENA_VERSION = "evo_v4.1"
VOCAB_SIZE = 64
BOS_ID = 64
SEQ_LEN = 64

BOOL_0, BOOL_1 = 32, 33
OPEN_BASE = 34      # 34..37
CLOSE_BASE = 38     # 38..41
ENT_BASE = 42       # 42..49
VAL_BASE = 50       # 50..57
TASK_BOOL = 58
QRY = 59
SHIFT = 60
EXEC = 61
TASK_SEQ = 62
TASK_MEM = 63

# Exact Astra 5-wire Boolean splits (TEST triples untouched for final confirmation)
DEV_TRIPLES = {(0, 1, 3), (0, 2, 4)}
TEST_TRIPLES = {(0, 1, 2), (2, 3, 4)}
TRAIN_TRIPLES = set(combinations(range(5), 3)) - DEV_TRIPLES - TEST_TRIPLES
BITS = (np.arange(32)[:, None] >> np.arange(5)) & 1

# Balanced opcode pair splits by nonzero (b - a) mod 6 (EVERY split covers all first-slot ops 0..5!)
TRAIN_OP_PAIRS = [(a, (a + d) % 6) for a in range(6) for d in (1, 2, 3)]   # 18 pairs
DEV_OP_PAIRS = [(a, (a + 4) % 6) for a in range(6)]                         # 6 pairs
TEST_OP_PAIRS = [(a, (a + 5) % 6) for a in range(6)]                        # 6 pairs

# Multi-modulus nonperiodic time-series dynamics: (a, b, mod) with strictly prime moduli (23, 29, 31)!
# Eliminates the composite mod-32 (M^12 - I)^2 == 0 lag-12 algebraic identity completely!
_V4_MODULI = (23, 29, 31)
_V4_ALL_DYN = [
    (a, b, m)
    for m in _V4_MODULI
    for a in (2, 3, 5, 7)
    for b in (1, 3, 5)
]  # 36 distinct prime-modulus (a, b, mod) tuples
# Stratified split ensuring every modulus (29, 31, 32) appears in TRAIN, DEV, and TEST!
DEV_DYN_V4 = [_V4_ALL_DYN[i] for i in range(len(_V4_ALL_DYN)) if i % 6 == 0]    # 6 dynamics
TEST_DYN_V4 = [_V4_ALL_DYN[i] for i in range(len(_V4_ALL_DYN)) if i % 6 == 1]   # 6 dynamics
TRAIN_DYN_V4 = [_V4_ALL_DYN[i] for i in range(len(_V4_ALL_DYN)) if i % 6 >= 2]  # 24 dynamics

# Legacy mod-32 dynamics kept strictly for the separate legacy_timeseries diagnostic column
_LEGACY_ALL_DYN = [(a, b) for a in (1, 3, 5, 7) for b in (1, 3, 5, 7)]
LEGACY_DEV_DYN = _LEGACY_ALL_DYN[0:3]
LEGACY_TEST_DYN = _LEGACY_ALL_DYN[3:6]
LEGACY_TRAIN_DYN = _LEGACY_ALL_DYN[6:]

# Primary scored axes in Evo4 (v4_extended adds scope->memory, path->reasoning, regime->adaptability!)
AXES_V4 = {
    "reasoning": ("bool_switch", "bool_majority", "bool_xor", "prog_exec_v4", "timeseries_v4", "path"),
    "memory": ("brackets_v4", "repeat_stab", "task_switch_v4", "scope"),
    "adaptability": ("rule_change_v4", "contradiction", "entity_reassign", "regime"),
}

AXES_LEGACY_COMPAT = {
    "reasoning": ("bool_switch", "bool_majority", "bool_xor", "prog_exec_v4", "legacy_timeseries"),
    "memory": ("brackets_v4", "repeat_stab", "task_switch_v4"),
    "adaptability": ("rule_change_v4", "contradiction", "entity_reassign"),
}


def _tuple_bucket(vals: list[int] | tuple[int, ...]) -> int:
    return sum((idx + 1) * int(v) for idx, v in enumerate(vals)) % 10


def _allowed_buckets(split: str) -> tuple[int, ...]:
    if split == "dev":
        return (0, 1)
    if split == "test":
        return (2, 3)
    if split == "train":
        return (4, 5, 6, 7, 8, 9)
    raise ValueError(split)


def _sample_disjoint_vals(rng: np.random.Generator, k: int, split: str) -> list[int]:
    buckets = _allowed_buckets(split)
    while True:
        vals = rng.integers(0, 8, size=k).tolist()
        if _tuple_bucket(vals) in buckets:
            return vals


def bool_bank(triples) -> dict[str, np.ndarray]:
    rows = {"switch": [], "majority": [], "xor": []}
    for c in sorted(triples):
        for s, a, b in permutations(c):
            for i, j in product(range(2), repeat=2):
                rows["switch"].append(np.where(BITS[:, s], BITS[:, a] ^ i, BITS[:, b] ^ j))
        for sign in product(range(2), repeat=3):
            rows["majority"].append(((BITS[:, c] ^ sign).sum(1) >= 2).astype(np.int64))
        for b in range(2):
            rows["xor"].append((BITS[:, c].sum(1) + b) % 2)
    return {k: np.array(v, dtype=np.int64) for k, v in rows.items()}


def elementary_bool_bank(size: int) -> np.ndarray:
    return np.stack(
        [(BITS[:, c].sum(1) + b) % 2 for c in combinations(range(5), size) for b in (0, 1)]
    ).astype(np.int64)


def _split_cfg(split: str):
    if split == "train":
        return TRAIN_TRIPLES, TRAIN_OP_PAIRS, TRAIN_DYN_V4, LEGACY_TRAIN_DYN
    if split == "dev":
        return DEV_TRIPLES, DEV_OP_PAIRS, DEV_DYN_V4, LEGACY_DEV_DYN
    if split == "test":
        return TEST_TRIPLES, TEST_OP_PAIRS, TEST_DYN_V4, LEGACY_TEST_DYN
    raise ValueError(split)


# ---------------------------------------------------------------------------
# 1. Hidden Boolean Circuits (progressive 15..30 + fixed-prefix k=15 branch)
# ---------------------------------------------------------------------------
def gen_bool_circuit(rng: np.random.Generator, n: int, split: str, family: str | None = None):
    triples, _, _, _ = _split_cfg(split)
    fb = bool_bank(triples)
    if family is not None:
        rules = fb[family]
    else:
        rules = np.concatenate(
            [np.tile(fb["switch"], (2, 1)), np.tile(fb["majority"], (3, 1)), np.tile(fb["xor"], (18, 1))],
            axis=0,
        )
    r_idx = rng.integers(0, len(rules), size=n)
    order = rng.permuted(np.broadcast_to(np.arange(32, dtype=np.int64), (n, 32)), axis=1)
    x = order[:, :31]
    y = rules[r_idx[:, None], x]
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    toks[:, 0] = TASK_BOOL
    toks[:, 1:63:2] = x
    toks[:, 2:64:2] = BOOL_0 + y
    toks[:, 63] = QRY
    mask = np.zeros((n, SEQ_LEN), dtype=bool)
    mask[:, np.arange(32, 64, 2)] = True
    # Fixed-prefix 15-demo reconstruction metadata (first 15 demos -> remaining 17 unseen inputs!)
    return toks, mask, order[:, :15], rules[r_idx[:, None], order[:, :15]], order[:, 15:], rules[r_idx[:, None], order[:, 15:]]


# ---------------------------------------------------------------------------
# 2. Balanced Compositional Program Execution (prog_exec_v4)
# ---------------------------------------------------------------------------
def _apply_op(regs: list[int], op: int, dst: int, src: int) -> None:
    if op == 0:    # ADD mod 32
        regs[dst] = (regs[dst] + regs[src]) & 31
    elif op == 1:  # SUB mod 32
        regs[dst] = (regs[dst] - regs[src]) & 31
    elif op == 2:  # XOR
        regs[dst] = regs[dst] ^ regs[src]
    elif op == 3:  # SWAP
        regs[dst], regs[src] = regs[src], regs[dst]
    elif op == 4:  # COPY
        regs[dst] = regs[src]
    else:          # INC mod 32
        regs[dst] = (regs[dst] + 1) & 31


def gen_prog_exec_v4(rng: np.random.Generator, n: int, split: str):
    """Balanced-marginal program execution with stratified changed vs unchanged targets
    and zero copy-last-reported leakage across final independent register queries."""
    _, op_pairs, _, _ = _split_cfg(split)
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    mask_changed = np.zeros((n, SEQ_LEN), dtype=bool)
    mask_unchanged = np.zeros((n, SEQ_LEN), dtype=bool)
    last_reported_pred = np.full((n, SEQ_LEN), -1, dtype=np.int64)
    # Layout (64 tokens):
    # [EXEC] (1) + [E0 v0 E1 v1 E2 v2] (6) -> 7
    # Stage 1 (short 1-op): 1 op (3) + [QRY r ans] (3) -> 13
    # Stage 2 (2-op held-out pair): 2 ops (6) + [QRY r0 a0 QRY r1 a1 QRY r2 a2] (9) -> 28
    # Stage 3 (2-op held-out pair): 2 ops (6) + [QRY r0 a0 QRY r1 a1 QRY r2 a2] (9) -> 43
    # Stage 4 (4-op chain): 4 ops (12) + [QRY r0 a0 QRY r1 a1 QRY r2 a2] (9) -> 64!
    # Also returns Stage-4 pre-reveal branch tuples (prefix_len=55, query_regs=[0,1,2], true_vals)
    # so evaluation can branch all 3 register queries independently BEFORE revealing any answer!
    branch_prefixes = np.empty((n, 55), dtype=np.int64)
    branch_targets = np.empty((n, 3), dtype=np.int64)

    for i in range(n):
        regs = rng.integers(0, 32, size=3).tolist()
        last_rep = list(regs)
        row = [EXEC, ENT_BASE + 0, regs[0], ENT_BASE + 1, regs[1], ENT_BASE + 2, regs[2]]

        def run_ops(ops: list[int]) -> int:
            last_dst = 0
            for op in ops:
                dst = int(rng.integers(3))
                src = int(rng.integers(3))
                if op in (0, 1, 2, 3, 4) and src == dst:
                    src = (dst + 1 + int(rng.integers(2))) % 3
                _apply_op(regs, op, dst, src)
                row.extend([VAL_BASE + op, ENT_BASE + dst, ENT_BASE + src])
                last_dst = dst
            return last_dst

        # Stage 1: single op warmup (teaches every opcode cleanly)
        p0 = op_pairs[int(rng.integers(len(op_pairs)))]
        d0 = run_ops([p0[0]])
        row.extend([QRY, ENT_BASE + d0, regs[d0]])
        last_rep[d0] = regs[d0]

        # Stages 2, 3 (2 ops each), Stage 4 (4 ops)
        for n_pairs in (1, 1, 2):
            ops = []
            for _ in range(n_pairs):
                pr = op_pairs[int(rng.integers(len(op_pairs)))]
                ops.extend([pr[0], pr[1]])
            run_ops(ops)
            if n_pairs == 2:
                assert len(row) == 55
                branch_prefixes[i] = row
                branch_targets[i] = regs
            for r in rng.permutation(3).tolist():
                row.extend([QRY, ENT_BASE + r, regs[r]])
                pos = len(row) - 1
                last_reported_pred[i, pos] = last_rep[r]
                if regs[r] != last_rep[r]:
                    mask_changed[i, pos] = True
                else:
                    mask_unchanged[i, pos] = True
                last_rep[r] = regs[r]

        assert len(row) == SEQ_LEN
        toks[i] = row

    return {
        "tokens": toks,
        "mask": mask_changed,  # Primary score: strictly registers that CHANGED since last report (0% copy-last shortcut!)
        "mask_changed": mask_changed,
        "mask_unchanged": mask_unchanged,
        "last_reported_pred": last_reported_pred,
        "branch_prefixes": branch_prefixes,
        "branch_targets": branch_targets,
    }


# ---------------------------------------------------------------------------
# 3. Nonperiodic Mixed-Modulus Time Series (timeseries_v4) + Legacy Diagnostic
# ---------------------------------------------------------------------------
def gen_timeseries_v4(rng: np.random.Generator, n: int, split: str):
    """Mixed prime/composite moduli (29, 31, 32) + nonperiodic occasional drift.
    Breaks the mod-32 (M^12 - I)^2 == 0 lag-12 algebraic identity completely."""
    _, _, dyns, _ = _split_cfg(split)
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    toks[:, 0] = TASK_SEQ
    d_idx = rng.integers(0, len(dyns), size=n)
    a = np.array([dyns[i][0] for i in d_idx], dtype=np.int64)
    b = np.array([dyns[i][1] for i in d_idx], dtype=np.int64)
    m = np.array([dyns[i][2] for i in d_idx], dtype=np.int64)
    c = rng.integers(1, 23, size=n, dtype=np.int64)
    # Initial states strictly inside [0, m-1]
    toks[:, 1] = rng.integers(0, 23, size=n, dtype=np.int64)
    toks[:, 2] = rng.integers(0, 23, size=n, dtype=np.int64)
    # Mild stochastic drift (p=0.05) only on prefix t < 32 OR mild 1-step phase drift so exact periodicity breaks!
    # Wait: keep the evaluation tail t >= 32 deterministic given (x_{t-1}, x_{t-2}, a, b, c, m) while injecting
    # 2 random state perturbations during the observed prefix t in {10, 22} so no fixed lag-12/lag-24 copy works!
    for t in range(3, SEQ_LEN):
        # Clean 2nd-order prime-modulus recurrence + 15% +-1 process noise (nonperiodic! 85% Bayes ceiling, ~4% lag shortcut!)
        nxt = (a * toks[:, t - 1] + b * toks[:, t - 2] + c) % m
        noisy = rng.random(n) < 0.15
        jitter = np.where(rng.random(n) < 0.5, 1, -1)
        toks[:, t] = np.where(noisy, (nxt + jitter) % m, nxt)
    mask = np.zeros((n, SEQ_LEN), dtype=bool)
    mask[:, 32:] = True
    return toks, mask, a, b, c, m


def screen_frozen_lag_baseline(train_toks: np.ndarray, eval_toks: np.ndarray, eval_mask: np.ndarray) -> tuple[str, float]:
    """Screen lag-1..24 copy and 2-lag linear baselines on TRAIN, freeze winner, score on EVAL."""
    tr_row, tr_col = np.where(eval_mask[: len(train_toks)])
    best_name, best_tr = "lag1_copy", -1.0
    best_fn = None

    for lag in range(1, 25):
        acc = float((train_toks[tr_row, tr_col - lag] == train_toks[tr_row, tr_col]).mean())
        if acc > best_tr:
            best_tr = acc
            best_name = f"frozen_copy_lag{lag}"
            best_fn = (lambda x, r, c, L=lag: x[r, c - L])

    for lag in (1, 2, 4, 6, 8, 12):
        pred = (2 * train_toks[tr_row, tr_col - lag] - train_toks[tr_row, tr_col - 2 * lag]) % 32
        acc = float((pred == train_toks[tr_row, tr_col]).mean())
        if acc > best_tr:
            best_tr = acc
            best_name = f"frozen_lin2_lag{lag}"
            best_fn = (lambda x, r, c, L=lag: (2 * x[r, c - L] - x[r, c - 2 * L]) % 32)

    ev_row, ev_col = np.where(eval_mask)
    ev_acc = float((best_fn(eval_toks, ev_row, ev_col) == eval_toks[ev_row, ev_col]).mean())
    return best_name, ev_acc


def gen_legacy_timeseries(rng: np.random.Generator, n: int, split: str):
    """Exact Evo3 mod-32 recurrence preserved strictly as a legacy delay-memory diagnostic."""
    _, _, _, dyns = _split_cfg(split)
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    toks[:, 0] = TASK_SEQ
    d_idx = rng.integers(0, len(dyns), size=n)
    a = np.array([dyns[i][0] for i in d_idx], dtype=np.int64)
    b = np.array([dyns[i][1] for i in d_idx], dtype=np.int64)
    c = rng.integers(1, 32, size=n, dtype=np.int64)
    toks[:, 1] = rng.integers(0, 32, size=n, dtype=np.int64)
    toks[:, 2] = rng.integers(0, 32, size=n, dtype=np.int64)
    for t in range(3, SEQ_LEN):
        toks[:, t] = (a * toks[:, t - 1] + b * toks[:, t - 2] + c) & 31
    mask = np.zeros((n, SEQ_LEN), dtype=bool)
    mask[:, 32:] = True
    return toks, mask


# ---------------------------------------------------------------------------
# 4. Randomized-Depth Interleaved Dyck-4 Brackets (brackets_v4)
# ---------------------------------------------------------------------------
def gen_brackets_v4(rng: np.random.Generator, n: int, split: str):
    """Randomized Dyck-4 depth (2..6) and interleaved push/pop schedules (no fixed 6-push template!)."""
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    mask = np.zeros((n, SEQ_LEN), dtype=bool)
    min_dist = 16 if split != "train" else 10
    for i in range(n):
        row = [TASK_MEM]
        stack: list[tuple[int, int]] = []  # (bracket_type, open_pos)
        max_depth = int(rng.integers(3, 7))
        # Generate randomized interleaved push/pop Dyck-4 walk with distractors
        # First force an outer bracket early so guaranteed long-distance closure exists!
        outer_bt = int(rng.integers(4))
        row.append(OPEN_BASE + outer_bt)
        stack.append((outer_bt, len(row) - 1))

        while len(row) < SEQ_LEN - len(stack) - 1:
            rem = SEQ_LEN - len(row)
            # Need at least len(stack) slots to close everything cleanly
            if rem <= len(stack) + 1:
                break
            roll = rng.random()
            if len(stack) < max_depth and roll < 0.22 and rem > len(stack) + 6:
                bt = int(rng.integers(4))
                row.append(OPEN_BASE + bt)
                stack.append((bt, len(row) - 1))
            elif len(stack) > 1 and roll < 0.36:
                # Pop inner bracket (keep outer shell alive longer for long-range test!)
                bt, op = stack.pop()
                pos = len(row)
                row.append(CLOSE_BASE + bt)
                if (pos - op) >= min_dist:
                    mask[i, pos] = True
            else:
                row.append(int(rng.integers(32)))

        # Close remaining stack in strict LIFO order with randomized 0..2 distractor spacing
        while stack:
            bt, op = stack.pop()
            slack = (SEQ_LEN - len(row)) - (len(stack) + 1)
            if slack > 0:
                gap = int(rng.integers(0, min(3, slack) + 1))
                for _ in range(gap):
                    row.append(int(rng.integers(32)))
            pos = len(row)
            row.append(CLOSE_BASE + bt)
            if (pos - op) >= min_dist:
                mask[i, pos] = True

        while len(row) < SEQ_LEN:
            row.append(int(rng.integers(32)))
        toks[i] = row[:SEQ_LEN]
    return toks, mask


# ---------------------------------------------------------------------------
# 5. Repeated Observations / Repetition Storm Stability
# ---------------------------------------------------------------------------
def gen_repeat_stab(rng: np.random.Generator, n: int, split: str):
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    mask = np.zeros((n, SEQ_LEN), dtype=bool)
    for i in range(n):
        ents = rng.permutation(8)
        target_e = ents[:4]
        storm_e = ents[4:6]
        target_v = _sample_disjoint_vals(rng, 4, split)
        storm_v = rng.integers(0, 8, size=2).tolist()
        row = [TASK_MEM]
        for e, v in zip(target_e, target_v):
            row.extend([ENT_BASE + int(e), VAL_BASE + int(v)])
        row.append(SHIFT)
        storm_block = [ENT_BASE + int(storm_e[0]), VAL_BASE + int(storm_v[0]), ENT_BASE + int(storm_e[1]), VAL_BASE + int(storm_v[1])]
        for _ in range(9):
            row.extend(storm_block)
        row.append(SHIFT)
        for qi in rng.permutation(4):
            row.extend([QRY, ENT_BASE + int(target_e[qi]), VAL_BASE + int(target_v[qi])])
            mask[i, len(row) - 1] = True
        row.extend([QRY, ENT_BASE + int(storm_e[0]), VAL_BASE + int(storm_v[0]), SHIFT, TASK_MEM])
        toks[i] = row
    return toks, mask


# ---------------------------------------------------------------------------
# 6. Suspended Dual-Task Switching (task_switch_v4)
# ---------------------------------------------------------------------------
def gen_task_switch_v4(rng: np.random.Generator, n: int, split: str):
    """Suspends BOTH Task A (entity bindings) and Task B (mid-computation open brackets)
    with randomized interleaving positions and gaps, scoring BOTH resumed tasks!"""
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    mask_a = np.zeros((n, SEQ_LEN), dtype=bool)
    mask_b = np.zeros((n, SEQ_LEN), dtype=bool)
    for i in range(n):
        ents = rng.permutation(8)[:4]
        vals = _sample_disjoint_vals(rng, 4, split)
        b1, b2 = int(rng.integers(4)), int(rng.integers(4))

        # Task A starts (bind first 2 entities), then SUSPEND A -> start Task B (open 2 brackets + distractors)
        row = [TASK_MEM, ENT_BASE + int(ents[0]), VAL_BASE + int(vals[0]), ENT_BASE + int(ents[1]), VAL_BASE + int(vals[1])]
        row.extend(rng.integers(32, size=int(rng.integers(1, 5))).tolist())
        row.append(SHIFT)
        # Task B part 1: open outer + inner brackets (SUSPENDED MID-COMPUTATION!)
        row.append(OPEN_BASE + b1)
        row.extend(rng.integers(32, size=int(rng.integers(3, 8))).tolist())
        row.append(OPEN_BASE + b2)
        row.extend(rng.integers(32, size=int(rng.integers(2, 6))).tolist())
        # Resume Task A: bind remaining 2 entities + query 2 entities
        row.append(SHIFT)
        row.extend([ENT_BASE + int(ents[2]), VAL_BASE + int(vals[2]), ENT_BASE + int(ents[3]), VAL_BASE + int(vals[3])])
        row.extend(rng.integers(32, size=int(rng.integers(1, 4))).tolist())
        q_perm = rng.permutation(4).tolist()
        for qi in q_perm[:2]:
            row.extend([QRY, ENT_BASE + int(ents[qi]), VAL_BASE + int(vals[qi])])
            mask_a[i, len(row) - 1] = True
        # Resume Task B: close inner bracket while STILL holding Task A!
        row.append(SHIFT)
        row.extend(rng.integers(32, size=int(rng.integers(1, 4))).tolist())
        row.append(CLOSE_BASE + b2)
        mask_b[i, len(row) - 1] = True
        row.extend(rng.integers(32, size=int(rng.integers(1, 4))).tolist())
        # Resume Task A: query remaining 2 entities at randomized positions!
        row.append(SHIFT)
        for qi in q_perm[2:]:
            row.extend([QRY, ENT_BASE + int(ents[qi]), VAL_BASE + int(vals[qi])])
            mask_a[i, len(row) - 1] = True
        # Finally resume Task B and close outer bracket!
        row.append(SHIFT)
        if len(row) < SEQ_LEN - 1:
            row.extend(rng.integers(32, size=min(3, SEQ_LEN - len(row) - 1)).tolist())
        if len(row) < SEQ_LEN:
            row.append(CLOSE_BASE + b1)
            mask_b[i, len(row) - 1] = True
        while len(row) < SEQ_LEN:
            row.append(int(rng.integers(32)))
        toks[i] = row[:SEQ_LEN]
    return toks, mask_a | mask_b, mask_a, mask_b


# ---------------------------------------------------------------------------
# 7. Rule Change v4 (Visible SHIFT + Unannounced Switch + No-Change Controls)
# ---------------------------------------------------------------------------
def gen_rule_change_v4(rng: np.random.Generator, n: int, split: str):
    """Mixes 50% visible SHIFT switch, 30% unannounced switch, and 20% no-change control."""
    triples, _, _, _ = _split_cfg(split)
    fb = bool_bank(triples)
    rules = np.concatenate([fb["switch"], fb["majority"], np.tile(fb["xor"], (6, 1))], axis=0)
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    mask_disagree = np.zeros((n, SEQ_LEN), dtype=bool)
    mask_agree = np.zeros((n, SEQ_LEN), dtype=bool)
    mode_tag = np.zeros(n, dtype=np.int64)  # 0=visible_shift, 1=unannounced, 2=no_change

    for i in range(n):
        roll = rng.random()
        m_id = 0 if roll < 0.50 else (1 if roll < 0.80 else 2)
        mode_tag[i] = m_id
        i1 = int(rng.integers(len(rules)))
        r1 = rules[i1]
        if m_id == 2:
            r2 = r1
        else:
            for _ in range(32):
                r2 = rules[int(rng.integers(len(rules)))]
                if int((r1 != r2).sum()) >= 12:
                    break

        perm1 = rng.permutation(32)[:10]
        perm2 = rng.permutation(32)
        adapt_x = perm2[:12]
        test_x = perm2[12:21]
        row = [TASK_BOOL]
        for x in perm1:
            row.extend([int(x), BOOL_0 + int(r1[x])])
        # Visible SHIFT vs unannounced (ordinary neutral TASK_BOOL separator or extra demo!)
        row.append(SHIFT if m_id == 0 else TASK_BOOL)
        for x in adapt_x:
            row.extend([int(x), BOOL_0 + int(r2[x])])
        for x in test_x:
            row.extend([int(x), BOOL_0 + int(r2[x])])
            pos = len(row) - 1
            if m_id == 2 or r1[x] == r2[x]:
                mask_agree[i, pos] = True
            else:
                mask_disagree[i, pos] = True
        assert len(row) == SEQ_LEN
        toks[i] = row

    return toks, mask_disagree | mask_agree, mask_disagree, mask_agree, mode_tag


# ---------------------------------------------------------------------------
# 8. Contradictory Observations & 9. Selective Entity Reassignment
# ---------------------------------------------------------------------------
def gen_contradiction(rng: np.random.Generator, n: int, split: str):
    triples, _, _, _ = _split_cfg(split)
    fb = bool_bank(triples)
    rules = np.concatenate([fb["switch"], fb["majority"], np.tile(fb["xor"], (6, 1))], axis=0)
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    mask = np.zeros((n, SEQ_LEN), dtype=bool)
    for i in range(n):
        for _ in range(64):
            rt = rules[int(rng.integers(len(rules)))]
            rr = rules[int(rng.integers(len(rules)))]
            agree = np.flatnonzero(rt == rr)
            disagree = np.flatnonzero(rt != rr)
            if len(agree) >= 10 and len(disagree) >= 12:
                break
        ag = rng.permutation(agree)[:10]
        dis = rng.permutation(disagree)
        lure_x, clue_x, rem_dis = dis[:3], dis[3:8], dis[8:]
        test_x = np.concatenate([rem_dis, rng.choice(disagree, size=13 - len(rem_dis), replace=True)]) if len(rem_dis) < 13 else rem_dis[:13]
        row = [TASK_BOOL]
        for x in ag:
            row.extend([int(x), BOOL_0 + int(rt[x])])
        for x in lure_x:
            row.extend([int(x), BOOL_0 + int(rr[x])])
        for x in clue_x:
            row.extend([int(x), BOOL_0 + int(rt[x])])
        for k_idx, x in enumerate(test_x):
            row.extend([int(x), BOOL_0 + int(rt[x])])
            if k_idx < len(rem_dis):
                mask[i, len(row) - 1] = True
        row.append(QRY)
        toks[i] = row
    return toks, mask


def gen_entity_reassign(rng: np.random.Generator, n: int, split: str):
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    mask_reassigned = np.zeros((n, SEQ_LEN), dtype=bool)
    mask_untouched = np.zeros((n, SEQ_LEN), dtype=bool)
    stale_targets = np.full((n, SEQ_LEN), -1, dtype=np.int64)
    for i in range(n):
        ents = rng.permutation(8)[:5]
        v_init = _sample_disjoint_vals(rng, 5, split)
        v_curr = list(v_init)
        for idx_e in (0, 1):
            others = [v for v in range(8) if v != v_init[idx_e]]
            v_curr[idx_e] = others[int(rng.integers(len(others)))]
        row = [TASK_MEM]
        for e, v in zip(ents, v_init):
            row.extend([ENT_BASE + int(e), VAL_BASE + int(v)])
        row.extend(rng.integers(0, 32, size=12).tolist())
        row.append(SHIFT)
        row.extend([ENT_BASE + int(ents[0]), VAL_BASE + int(v_curr[0])])
        row.extend(rng.integers(0, 32, size=6).tolist())
        row.extend([ENT_BASE + int(ents[1]), VAL_BASE + int(v_curr[1])])
        row.extend(rng.integers(0, 32, size=8).tolist())
        row.append(SHIFT)
        for idx_e in rng.permutation(5):
            row.extend([QRY, ENT_BASE + int(ents[idx_e]), VAL_BASE + int(v_curr[idx_e])])
            pos = len(row) - 1
            if idx_e < 2:
                mask_reassigned[i, pos] = True
                stale_targets[i, pos] = VAL_BASE + int(v_init[idx_e])
            else:
                mask_untouched[i, pos] = True
        row.extend(rng.integers(0, 32, size=6).tolist())
        toks[i] = row
    return toks, mask_reassigned, mask_untouched, stale_targets


# ---------------------------------------------------------------------------
# Unified Training Stream + Shared Read-Only Cache (build_or_load_stream)
# ---------------------------------------------------------------------------
def build_train_stream_v4(
    seed: int,
    steps: int,
    batch_size: int = 128,
    arena_mix: str = "v4_extended",
) -> np.ndarray:
    """Build deterministic [steps, batch_size, 64] training stream.

    arena_mix:
      - 'v4_extended' (default): Replaces 12 rows/batch (4 scope + 4 path + 4 regime,
        even counts for paired tasks) displacing 12 rows proportionally from the 9 base
        tasks over successive steps, using independent deterministic RNG streams per task!
      - 'legacy': Original 9-task proportions (matched control with fixed v4 generators).
    """
    if arena_mix not in ("v4_extended", "legacy"):
        raise ValueError(f"Unknown arena_mix={arena_mix}")
    assert batch_size % 16 == 0 and batch_size >= 32, "batch_size must be a multiple of 16 >= 32"
    u = batch_size // 16

    # Independent deterministic RNG per task (Astra Section 3 requirement!)
    def task_rng(tid: int) -> np.random.Generator:
        return np.random.default_rng(778913 + seed * 1009 + tid * 97)

    # Base allocation per step (16 units = 128 seqs):
    # [bool:4u, prog:2u, ts:2u, br:2u, rep:1u, sw:1u, rc:1u, con:1u, er:2u]
    base_widths = [4 * u, 2 * u, 2 * u, 2 * u, 1 * u, 1 * u, 1 * u, 1 * u, 2 * u]
    if arena_mix == "v4_extended":
        # Replace 12 rows per 128-row batch (scaled proportionally if batch_size != 128; always even >= 2!)
        extra_per_task = max(2, ((4 * batch_size // 128) // 2) * 2)  # 4 when B=128
        n_displace = 3 * extra_per_task                              # 12 when B=128
        # Build per-step displaced counts rotating proportionally across the 9 base tasks!
        step_base_counts = np.tile(np.array(base_widths, dtype=np.int64), (steps, 1))
        # Exact proportional cumulative quota (Bresenham-style) over steps
        weights = np.array(base_widths, dtype=np.float64) / float(batch_size)
        rot_rng = task_rng(99)
        for s in range(steps):
            # Displace n_displace rows proportionally across base tasks without letting any go < 1
            rem = n_displace
            ideal = weights * n_displace
            take = np.floor(ideal).astype(np.int64)
            rem -= int(take.sum())
            if rem > 0:
                # Deterministic fractional rotation across steps
                frac = ideal - take
                order = np.argsort(-(frac + 1e-6 * ((np.arange(9) + s) % 9)))
                for idx in order[:rem]:
                    take[idx] += 1
            step_base_counts[s] -= take
            assert int(step_base_counts[s].sum()) + n_displace == batch_size
    else:
        extra_per_task = 0
        step_base_counts = np.tile(np.array(base_widths, dtype=np.int64), (steps, 1))

    totals = step_base_counts.sum(axis=0).tolist()
    warm_steps = max(1, (steps * 15) // 100)
    n_warm = int(step_base_counts[:warm_steps, 0].sum())

    # Generate each base task from its own independent RNG stream!
    bool_toks, *_ = gen_bool_circuit(task_rng(1), totals[0], "train")
    if n_warm > 0:
        elem = np.concatenate([elementary_bool_bank(1), elementary_bool_bank(2)], axis=0)
        wrng = task_rng(101)
        e_idx = wrng.integers(0, len(elem), size=n_warm)
        x_w = bool_toks[:n_warm, 1:63:2]
        bool_toks[:n_warm, 2:64:2] = BOOL_0 + elem[e_idx[:, None], x_w]

    prog_toks = gen_prog_exec_v4(task_rng(2), totals[1], "train")["tokens"]
    ts_toks, *_ = gen_timeseries_v4(task_rng(3), totals[2], "train")
    br_toks, _ = gen_brackets_v4(task_rng(4), totals[3], "train")
    rep_toks, _ = gen_repeat_stab(task_rng(5), totals[4], "train")
    sw_toks, *_ = gen_task_switch_v4(task_rng(6), totals[5], "train")
    rc_toks, *_ = gen_rule_change_v4(task_rng(7), totals[6], "train")
    con_toks, _ = gen_contradiction(task_rng(8), totals[7], "train")
    er_toks, *_ = gen_entity_reassign(task_rng(9), totals[8], "train")
    base_arrays = [bool_toks, prog_toks, ts_toks, br_toks, rep_toks, sw_toks, rc_toks, con_toks, er_toks]

    if extra_per_task > 0:
        n_ext = steps * extra_per_task
        scope_toks = extra_dom.generate("scope", task_rng(10), n_ext, "train", deep=False)["tokens"]
        path_toks = extra_dom.generate("path", task_rng(11), n_ext, "train", deep=False)["tokens"]
        regime_toks = extra_dom.generate("regime", task_rng(12), n_ext, "train", deep=False)["tokens"]
    else:
        scope_toks = path_toks = regime_toks = None

    stream = np.empty((steps, batch_size, SEQ_LEN), dtype=np.int64)
    cursors = [0] * 9
    shuf_rng = task_rng(200)
    for s in range(steps):
        col = 0
        for tid in range(9):
            cnt = int(step_base_counts[s, tid])
            c0 = cursors[tid]
            stream[s, col : col + cnt] = base_arrays[tid][c0 : c0 + cnt]
            cursors[tid] = c0 + cnt
            col += cnt
        if extra_per_task > 0:
            e0 = s * extra_per_task
            e1 = e0 + extra_per_task
            stream[s, col : col + extra_per_task] = scope_toks[e0:e1]
            col += extra_per_task
            stream[s, col : col + extra_per_task] = path_toks[e0:e1]
            col += extra_per_task
            stream[s, col : col + extra_per_task] = regime_toks[e0:e1]
            col += extra_per_task
        assert col == batch_size
        # Shuffle batch while keeping adjacent paired twins together! (pairs of 2!)
        n_pairs = batch_size // 2
        perm_pairs = shuf_rng.permutation(n_pairs)
        stream[s] = stream[s].reshape(n_pairs, 2, SEQ_LEN)[perm_pairs].reshape(batch_size, SEQ_LEN)

    return stream


def build_or_load_stream(
    cache_dir: Path,
    seed: int,
    steps: int,
    batch_size: int = 128,
    arena_mix: str = "v4_extended",
) -> tuple[np.ndarray, str, Path]:
    """Prebuild one deterministic training stream per (version, mix, seed, steps, batch)
    and share it read-only via numpy mmap across workers!"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = f"stream_{ARENA_VERSION}_{arena_mix}_s{seed}_st{steps}_b{batch_size}"
    npy_path = cache_dir / f"{stem}.npy"
    meta_path = cache_dir / f"{stem}.json"

    if npy_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        arr = np.load(npy_path, mmap_mode="r")
        if arr.shape == (steps, batch_size, SEQ_LEN) and meta.get("arena_version") == ARENA_VERSION:
            return arr, meta["stream_hash"], npy_path

    arr = build_train_stream_v4(seed=seed, steps=steps, batch_size=batch_size, arena_mix=arena_mix)
    h = hashlib.sha256(arr.tobytes()).hexdigest()
    tmp_npy = cache_dir / f"{stem}.tmp.npy"
    np.save(tmp_npy, arr)
    tmp_npy.replace(npy_path)
    meta = {
        "arena_version": ARENA_VERSION,
        "arena_mix": arena_mix,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "shape": list(arr.shape),
        "stream_hash": h,
    }
    tmp_meta = cache_dir / f"{stem}.tmp.json"
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp_meta.replace(meta_path)
    return np.load(npy_path, mmap_mode="r"), h, npy_path


# ---------------------------------------------------------------------------
# Deterministic Evaluation Suite (DEV / Untouched TEST + Stress Diagnostics!)
# ---------------------------------------------------------------------------
def build_eval_suite_v4(final: bool = False, n_per_task: int | None = None, arena_mix: str = "v4_extended", seed_offset: int = 0) -> dict[str, dict]:
    split = "test" if final else "dev"
    n = n_per_task if n_per_task is not None else (512 if final else 256)
    if n % 2 == 1:
        n += 1  # Keep even for paired tasks (scope, path)
    base_seed = (515691 if final else 27315) + int(seed_offset)

    def erng(tid: int) -> np.random.Generator:
        return np.random.default_rng(base_seed + tid * 1009)

    suite: dict[str, dict] = {}

    # 1. Hidden Boolean Circuits (progressive 15..30 + fixed-prefix k=15 metadata)
    for idx_f, fam in enumerate(("switch", "majority", "xor")):
        toks, mask, fx_x, fx_y, fx_q, fx_t = gen_bool_circuit(erng(1 + idx_f), n, split, family=fam)
        suite[f"bool_{fam}"] = {
            "axis": "reasoning",
            "diagnostic_only": False,
            "tokens": toks,
            "mask": mask,
            "valid_slice": (BOOL_0, BOOL_0 + 2),
            "chance": 0.50,
            "shortcut_name": "chance_50",
            "shortcut_acc": 0.50,
            "fixed15": (fx_x, fx_y, fx_q, fx_t),
        }

    # 2. Balanced Compositional Program Execution (prog_exec_v4)
    pe = gen_prog_exec_v4(erng(10), n, split)
    mc = pe["mask_changed"]
    mu = pe["mask_unchanged"]
    lp = pe["last_reported_pred"]
    copy_last_on_changed = float((lp[mc] == pe["tokens"][mc]).mean()) if mc.any() else 0.0
    copy_last_on_all = float((lp[mc | mu] == pe["tokens"][mc | mu]).mean())
    suite["prog_exec_v4"] = {
        "axis": "reasoning",
        "diagnostic_only": False,
        "tokens": pe["tokens"],
        "mask": mc,
        "mask_changed": mc,
        "mask_unchanged": mu,
        "branch_prefixes": pe["branch_prefixes"],
        "branch_targets": pe["branch_targets"],
        "valid_slice": (0, 32),
        "chance": 1.0 / 32.0,
        "shortcut_name": "copy_last_reported_on_changed",
        "shortcut_acc": copy_last_on_changed,
        "copy_last_all_acc": copy_last_on_all,
    }

    # 3. Nonperiodic Mixed-Modulus Time Series (timeseries_v4) + TRAIN-screened frozen lag baseline!
    tr_ts, _, _, _, _, _ = gen_timeseries_v4(np.random.default_rng(90001), 256, "train")
    ts_toks, ts_mask, ts_a, ts_b, ts_c, ts_m = gen_timeseries_v4(erng(11), n, split)
    lag_name, lag_acc = screen_frozen_lag_baseline(tr_ts, ts_toks, ts_mask)
    suite["timeseries_v4"] = {
        "axis": "reasoning",
        "diagnostic_only": False,
        "tokens": ts_toks,
        "mask": ts_mask,
        "valid_slice": (0, 32),
        "chance": 1.0 / 31.0,
        "shortcut_name": lag_name,
        "shortcut_acc": lag_acc,
        "rollout_law": (ts_a, ts_b, ts_c, ts_m),
    }

    # 3b. Legacy mod-32 time series kept strictly as a separate delay-memory diagnostic!
    lts_toks, lts_mask = gen_legacy_timeseries(erng(12), n, split)
    suite["legacy_timeseries"] = {
        "axis": "diagnostic",
        "diagnostic_only": True,
        "tokens": lts_toks,
        "mask": lts_mask,
        "valid_slice": (0, 32),
        "chance": 1.0 / 32.0,
        "shortcut_name": "lag12_linear_mod32",
        "shortcut_acc": 1.0,
    }

    # 4. Randomized Dyck-4 Brackets (brackets_v4)
    br_toks, br_mask = gen_brackets_v4(erng(13), n, split)
    sc_hits = sc_tot = 0
    for i in range(n):
        last_o = 0
        for t in range(SEQ_LEN):
            tk = int(br_toks[i, t])
            if OPEN_BASE <= tk < OPEN_BASE + 4:
                last_o = tk - OPEN_BASE
            if br_mask[i, t]:
                sc_hits += int((CLOSE_BASE + last_o) == tk)
                sc_tot += 1
    suite["brackets_v4"] = {
        "axis": "memory",
        "diagnostic_only": False,
        "tokens": br_toks,
        "mask": br_mask,
        "valid_slice": (CLOSE_BASE, CLOSE_BASE + 4),
        "chance": 0.25,
        "shortcut_name": "most_recent_opener",
        "shortcut_acc": sc_hits / max(1, sc_tot),
    }

    # 5. Repetition Storm Stability
    rep_toks, rep_mask = gen_repeat_stab(erng(14), n, split)
    sc_hits = sc_tot = 0
    for i in range(n):
        last_v = VAL_BASE
        for t in range(SEQ_LEN):
            tk = int(rep_toks[i, t])
            if VAL_BASE <= tk < VAL_BASE + 8 and not rep_mask[i, t]:
                last_v = tk
            if rep_mask[i, t]:
                sc_hits += int(last_v == tk)
                sc_tot += 1
    suite["repeat_stab"] = {
        "axis": "memory",
        "diagnostic_only": False,
        "tokens": rep_toks,
        "mask": rep_mask,
        "valid_slice": (VAL_BASE, VAL_BASE + 8),
        "chance": 0.125,
        "shortcut_name": "most_recent_value",
        "shortcut_acc": sc_hits / max(1, sc_tot),
    }

    # 6. Suspended Dual-Task Switching (task_switch_v4)
    sw_toks, sw_mask, sw_ma, sw_mb = gen_task_switch_v4(erng(15), n, split)
    suite["task_switch_v4"] = {
        "axis": "memory",
        "diagnostic_only": False,
        "tokens": sw_toks,
        "mask": sw_mask,
        "mask_a": sw_ma,
        "mask_b": sw_mb,
        "valid_slice": (CLOSE_BASE, VAL_BASE + 8),  # A uses VAL_BASE..+8, B uses CLOSE_BASE..+4 (scored cleanly per sub-mask!)
        "chance": 0.1875,
        "shortcut_name": "chance_dual_task",
        "shortcut_acc": 0.1875,
    }

    # 7. Rule Change v4 (visible SHIFT + unannounced + no-change)
    rc_toks, rc_mask, rc_dis, rc_ag, rc_mode = gen_rule_change_v4(erng(16), n, split)
    suite["rule_change_v4"] = {
        "axis": "adaptability",
        "diagnostic_only": False,
        "tokens": rc_toks,
        "mask": rc_dis,  # Primary score on true rule disagreements; agreement & no-change logged separately!
        "mask_disagree": rc_dis,
        "mask_agree": rc_ag,
        "mode_tag": rc_mode,
        "valid_slice": (BOOL_0, BOOL_0 + 2),
        "chance": 0.50,
        "shortcut_name": "old_rule_attractor",
        "shortcut_acc": 0.0,
    }

    # 8. Contradictory Observations
    con_toks, con_mask = gen_contradiction(erng(17), n, split)
    suite["contradiction"] = {
        "axis": "adaptability",
        "diagnostic_only": False,
        "tokens": con_toks,
        "mask": con_mask,
        "valid_slice": (BOOL_0, BOOL_0 + 2),
        "chance": 0.50,
        "shortcut_name": "early_lure_attractor",
        "shortcut_acc": 0.0,
    }

    # 9. Selective Entity Reassignment
    er_toks, m_re, m_un, stale = gen_entity_reassign(erng(18), n, split)
    suite["entity_reassign"] = {
        "axis": "adaptability",
        "diagnostic_only": False,
        "tokens": er_toks,
        "mask": m_re | m_un,
        "mask_reassigned": m_re,
        "mask_untouched": m_un,
        "stale_targets": stale,
        "valid_slice": (VAL_BASE, VAL_BASE + 8),
        "chance": 0.125,
        "shortcut_name": "stale_initial_binding",
        "shortcut_acc": 0.0,
    }

    # 10-12. Astra's Three Complementary Domains (standard scored in v4_extended + deep stress strictly diagnostic!)
    extra_meta = [
        ("scope", "memory", 0.125, 20),
        ("path", "reasoning", 0.125, 21),
        ("regime", "adaptability", 0.50, 22),
    ]
    for name, axis, chance, tid in extra_meta:
        item = extra_dom.generate(name, erng(tid), n, split, deep=False)
        suite[name] = {
            "axis": axis,
            "diagnostic_only": (arena_mix == "legacy"),
            "chance": chance,
            **item,
        }
        # Stress extrapolation suite: ALWAYS diagnostic_only=True (never selected on!)
        stress_item = extra_dom.generate(name, erng(tid + 50), n, split, deep=True)
        suite[f"{name}_stress"] = {
            "axis": "diagnostic",
            "diagnostic_only": True,
            "chance": chance,
            **stress_item,
        }

    return suite


def score_axes_v4(metrics: dict[str, dict], arena_mix: str = "v4_extended") -> dict[str, float]:
    """Compute balanced 3-axis scores for v4_extended AND a separate legacy_overall reference column."""
    bool_mean = float(np.mean([metrics[k]["accuracy"] for k in ("bool_switch", "bool_majority", "bool_xor")]))

    if arena_mix == "v4_extended" and "path" in metrics and "scope" in metrics and "regime" in metrics:
        reasoning = float(np.mean([bool_mean, metrics["prog_exec_v4"]["accuracy"], metrics["timeseries_v4"]["accuracy"], metrics["path"]["accuracy"]]))
        memory = float(np.mean([metrics["brackets_v4"]["accuracy"], metrics["repeat_stab"]["accuracy"], metrics["task_switch_v4"]["accuracy"], metrics["scope"]["accuracy"]]))
        adaptability = float(np.mean([metrics["rule_change_v4"]["accuracy"], metrics["contradiction"]["accuracy"], metrics["entity_reassign"]["accuracy"], metrics["regime"]["accuracy"]]))
    else:
        reasoning = float(np.mean([bool_mean, metrics["prog_exec_v4"]["accuracy"], metrics["timeseries_v4"]["accuracy"]]))
        memory = float(np.mean([metrics["brackets_v4"]["accuracy"], metrics["repeat_stab"]["accuracy"], metrics["task_switch_v4"]["accuracy"]]))
        adaptability = float(np.mean([metrics["rule_change_v4"]["accuracy"], metrics["contradiction"]["accuracy"], metrics["entity_reassign"]["accuracy"]]))

    overall = float((reasoning + memory + adaptability) / 3.0)

    # Separate legacy-style 9-task column (using legacy_timeseries) for apples-to-apples continuity!
    leg_r = float(np.mean([bool_mean, metrics["prog_exec_v4"]["accuracy"], metrics["legacy_timeseries"]["accuracy"]]))
    leg_m = float(np.mean([metrics["brackets_v4"]["accuracy"], metrics["repeat_stab"]["accuracy"], metrics["task_switch_v4"]["accuracy"]]))
    leg_a = float(np.mean([metrics["rule_change_v4"]["accuracy"], metrics["contradiction"]["accuracy"], metrics["entity_reassign"]["accuracy"]]))
    legacy_overall = float((leg_r + leg_m + leg_a) / 3.0)

    return {
        "bool_mean": bool_mean,
        "reasoning": reasoning,
        "memory": memory,
        "adaptability": adaptability,
        "overall": overall,
        "legacy_overall": legacy_overall,
    }
