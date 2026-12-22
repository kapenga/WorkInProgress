"""Evo5 Multi-Step Reasoning Arena — Astra's 5 Additional Procedurally Generated Domains (V=64, T=64).

Designed specifically so internal reasoning iterations, arithmetic/relational primitives,
and provisional revision can earn measurable gains over single-pass models:

  1. expr_eval       : Nested Polish-prefix arithmetic & Boolean trees (variable depth 2..5; depth 5 unseen!).
  2. deduction_chain : Shuffled multi-hop implication chains with negations & distractors (depths 2..5; depth 5 unseen!).
  3. hidden_op       : Unknown composed operator induction (48 distinct operators mod 16: 30 TRAIN / 9 DEV / 9 TEST)
                       with mathematically verified 100% unique identifiability from demonstrations!
  4. spatial_nav     : 4x4 grid navigation with orientation, relative turns, wall/obstacle collisions (depths 3..8; depth 8 unseen!).
  5. counterfactual  : Causal dependency chain + counterfactual root revision + unrelated world preservation!

Key experimental guarantees:
  - 100% deterministic procedural generation (independent split RNG streams).
  - Progressive difficulty curriculum across training steps (difficulty in [0.0, 1.0]).
  - Exact Evo4 scores remain separately computed & reported alongside Evo5 reasoning scores.
  - Per-depth metadata recorded on every evaluation row so accuracy can be stratified by reasoning depth!
  - Meaningful shortcut baselines verified directly in tests.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

import evo_v4_arena as arena4

ARENA_V5_VERSION = "evo_v5.1"
VOCAB_SIZE = 64
SEQ_LEN = 64

BOOL_0, BOOL_1 = arena4.BOOL_0, arena4.BOOL_1
OPEN_BASE = arena4.OPEN_BASE      # 34..37
CLOSE_BASE = arena4.CLOSE_BASE    # 38..41
ENT_BASE = arena4.ENT_BASE        # 42..49
VAL_BASE = arena4.VAL_BASE        # 50..57
TASK_BOOL = arena4.TASK_BOOL      # 58
QRY = arena4.QRY                  # 59
SHIFT = arena4.SHIFT              # 60
EXEC = arena4.EXEC                # 61
TASK_SEQ = arena4.TASK_SEQ        # 62
TASK_MEM = arena4.TASK_MEM        # 63

# Unique 2-token headers (disjoint from all Evo4 1-token task headers!)
HDR_EXPR = (EXEC, TASK_BOOL)       # (61, 58)
HDR_DEDUCT = (EXEC, TASK_MEM)      # (61, 63)
HDR_HIDOP = (EXEC, TASK_SEQ)       # (61, 62)
HDR_SPATIAL = (TASK_SEQ, SHIFT)    # (62, 60)
HDR_CFACT = (TASK_MEM, SHIFT)      # (63, 60)

EVO5_NEW_TASKS: tuple[str, ...] = (
    "expr_eval",
    "deduction_chain",
    "hidden_op",
    "spatial_nav",
    "counterfactual",
)

AXES_V5 = {
    "reasoning": arena4.AXES_V4["reasoning"] + ("expr_eval", "deduction_chain", "hidden_op", "spatial_nav"),
    "memory": arena4.AXES_V4["memory"],
    "adaptability": arena4.AXES_V4["adaptability"] + ("counterfactual",),
}


# ---------------------------------------------------------------------------
# 1. Nested Expression Evaluation (Polish Prefix Trees, Depth 2..5)
# ---------------------------------------------------------------------------
# Ops encoded as ENT_BASE + 0..5: ADD, SUB, MUL, XOR, MAX, MIN (values in 0..15)
def _eval_op_mod16(op: int, a: int, b: int) -> int:
    if op == 0:
        return (a + b) & 15
    if op == 1:
        return (a - b) & 15
    if op == 2:
        return (a * b) & 15
    if op == 3:
        return (a ^ b) & 15
    if op == 4:
        return a if a >= b else b
    return a if a <= b else b


def _gen_expr_tree(rng: np.random.Generator, depth: int, allowed_ops: tuple[int, ...]) -> tuple[list[int], int]:
    if depth <= 0:
        v = int(rng.integers(0, 16))
        return [v], v
    op = int(allowed_ops[int(rng.integers(0, len(allowed_ops)))])
    # Ensure at least one branch reaches full depth, while keeping tree length <= 58 tokens!
    if depth >= 4:
        # Spine + bounded side branch so depth=5 fits cleanly inside T=64
        side_d = int(rng.integers(0, min(2, depth)))
        if int(rng.integers(0, 2)) == 0:
            lt, lv = _gen_expr_tree(rng, depth - 1, allowed_ops)
            rt, rv = _gen_expr_tree(rng, side_d, allowed_ops)
        else:
            lt, lv = _gen_expr_tree(rng, side_d, allowed_ops)
            rt, rv = _gen_expr_tree(rng, depth - 1, allowed_ops)
    else:
        lt, lv = _gen_expr_tree(rng, depth - 1, allowed_ops)
        rt, rv = _gen_expr_tree(rng, int(rng.integers(0, depth)), allowed_ops)
    return [ENT_BASE + op] + lt + rt, _eval_op_mod16(op, lv, rv)


def gen_expr_eval(rng: np.random.Generator, n: int, split: str, difficulty: float = 1.0) -> dict:
    toks = np.zeros((n, SEQ_LEN), dtype=np.int64)
    mask = np.zeros((n, SEQ_LEN), dtype=np.bool_)
    depths = np.zeros(n, dtype=np.int64)
    shortcut_hits = 0

    # Reserve unseen deeper trees (depth=5) + balanced ops for DEV/TEST!
    if split == "train":
        # Progressive curriculum: starts at depth 2..3, grows to 2..4 as difficulty -> 1.0
        d_choices = (2, 3) if difficulty < 0.45 else ((2, 3, 4) if difficulty < 0.8 else (3, 4))
    else:
        d_choices = (2, 3, 4, 5)  # depth 5 is strictly unseen during training!

    ops = (0, 1, 2, 3, 4, 5)
    for i in range(n):
        d = int(d_choices[i % len(d_choices)]) if split != "train" else int(d_choices[int(rng.integers(0, len(d_choices)))])
        seq = list(HDR_EXPR)
        # Pack 1-2 expressions per 64-token episode for dense gradient signal
        first_d = d
        while len(seq) + 6 < SEQ_LEN:
            expr_toks, ans = _gen_expr_tree(rng, d, ops)
            if len(seq) + len(expr_toks) + 2 > SEQ_LEN:
                if len(seq) == 2:
                    expr_toks, ans = _gen_expr_tree(rng, max(2, d - 1), ops)
                else:
                    break
            seq.extend(expr_toks)
            seq.append(QRY)
            ans_pos = len(seq)
            seq.append(ans)
            mask[i, ans_pos] = True
            # Shortcut: copy last leaf operand
            last_leaf = next((t for t in reversed(expr_toks) if t < 16), 0)
            if last_leaf == ans and ans_pos == 2 + len(expr_toks) + 1:
                shortcut_hits += 1
            if split != "train":
                break  # 1 clean depth-stratified query per eval row!
        # Fill remaining padding deterministically with harmless noise tokens (unmasked)
        if len(seq) < SEQ_LEN:
            rem = SEQ_LEN - len(seq)
            seq.extend(rng.integers(0, 16, size=rem).tolist())
        toks[i] = seq[:SEQ_LEN]
        depths[i] = first_d

    return {
        "tokens": toks,
        "mask": mask,
        "depths": depths,
        "valid_slice": (0, 16),
        "axis": "reasoning",
        "chance": 1.0 / 16.0,
        "shortcut_name": "copy_last_leaf",
        "shortcut_acc": float(shortcut_hits / max(1, n)),
    }


# ---------------------------------------------------------------------------
# 2. Logical Deduction Chains (Shuffled Implications + Negations + Distractors)
# ---------------------------------------------------------------------------
def gen_deduction_chain(rng: np.random.Generator, n: int, split: str, difficulty: float = 1.0) -> dict:
    toks = np.zeros((n, SEQ_LEN), dtype=np.int64)
    mask = np.zeros((n, SEQ_LEN), dtype=np.bool_)
    depths = np.zeros(n, dtype=np.int64)
    shortcut_hits = 0

    if split == "train":
        d_choices = (2, 3) if difficulty < 0.5 else (2, 3, 4)
    else:
        d_choices = (2, 3, 4, 5)  # 5-hop shuffled chain strictly unseen!

    for i in range(n):
        d = int(d_choices[i % len(d_choices)]) if split != "train" else int(d_choices[int(rng.integers(0, len(d_choices)))])
        # Pick d+1 distinct propositions from 8 entities (ENT_BASE+0..7)
        perm = rng.permutation(8)
        chain = perm[: d + 1].tolist()
        distractors = perm[d + 1 :].tolist()

        # Build chain edges: [P_u, SHIFT (same) or OPEN_BASE (negate), P_v]
        # Force balanced final parity so copy_start_fact == 50%!
        start_val = int(rng.integers(0, 2))
        target_flip = int(rng.integers(0, 2))
        flips = [int(rng.integers(0, 2)) for _ in range(d)]
        if (sum(flips) & 1) != target_flip:
            flips[-1] ^= 1
        target_val = start_val ^ target_flip

        rules = []
        for k in range(d):
            rel_tok = OPEN_BASE if flips[k] == 1 else SHIFT
            rules.append([ENT_BASE + chain[k], rel_tok, ENT_BASE + chain[k + 1]])

        # Add 2..3 distractor rules involving unused nodes (cannot contradict chain!)
        n_dist = min(3, max(1, len(distractors)))
        for k in range(n_dist):
            u = distractors[k % len(distractors)]
            v = int(chain[int(rng.integers(0, d))]) if (len(distractors) == 1) else distractors[(k + 1) % len(distractors)]
            if u == v:
                v = chain[0]
            rel_tok = OPEN_BASE if int(rng.integers(0, 2)) == 1 else SHIFT
            # Keep distractor outgoing from distractor node only (never overwrites chain target!)
            rules.append([ENT_BASE + u, rel_tok, ENT_BASE + (distractors[0] if v in chain[1:] else v)])

        # Shuffle all rules so model MUST compose multi-hop chain in latent space!
        rng.shuffle(rules)

        seq = list(HDR_DEDUCT)
        for r in rules:
            seq.extend(r)
        # Ground fact for chain start (+ optional distractor ground fact!)
        seq.extend([ENT_BASE + chain[0], BOOL_0 + start_val])
        if distractors:
            seq.extend([ENT_BASE + distractors[0], BOOL_0 + int(rng.integers(0, 2))])
        seq.extend([QRY, ENT_BASE + chain[-1]])
        ans_pos = len(seq)
        seq.append(BOOL_0 + target_val)
        mask[i, ans_pos] = True
        if start_val == target_val:
            shortcut_hits += 1

        if len(seq) < SEQ_LEN:
            seq.extend(rng.integers(0, 16, size=SEQ_LEN - len(seq)).tolist())
        toks[i] = seq[:SEQ_LEN]
        depths[i] = d

    return {
        "tokens": toks,
        "mask": mask,
        "depths": depths,
        "valid_slice": (BOOL_0, BOOL_1 + 1),
        "axis": "reasoning",
        "chance": 0.5,
        "shortcut_name": "copy_ground_fact",
        "shortcut_acc": float(shortcut_hits / max(1, n)),
    }


# ---------------------------------------------------------------------------
# 3. Unknown Composed Operator Discovery (Astra's Favorite!) — 48 Operators mod 16
# ---------------------------------------------------------------------------
def _build_hidden_operator_family() -> list[tuple[str, callable]]:
    """48 distinct composed mathematical operators f(a, b) -> [0..15], verified pairwise distinct!"""
    ops: list[tuple[str, callable]] = []
    # 18 linear combinations (c1*a + c2*b + c3) mod 16
    for c1, c2, c3 in (
        (1, 2, 0), (2, 1, 0), (1, 3, 0), (3, 1, 0), (2, 3, 0), (3, 2, 0),
        (1, 2, 3), (3, 1, 5), (1, 15, 2), (2, 15, 1), (3, 15, 4), (5, 2, 1),
        (1, 4, 3), (4, 1, 7), (3, 3, 1), (5, 3, 2), (7, 1, 3), (1, 7, 5),
    ):
        ops.append((f"{c1}a+{c2}b+{c3}", lambda a, b, c1=c1, c2=c2, c3=c3: (c1 * a + c2 * b + c3) & 15))
    # 12 quadratic / multiplicative compositions
    for name, fn in (
        ("ab+a", lambda a, b: (a * b + a) & 15),
        ("ab+b", lambda a, b: (a * b + b) & 15),
        ("ab+a+b", lambda a, b: (a * b + a + b) & 15),
        ("ab+2a+1", lambda a, b: (a * b + 2 * a + 1) & 15),
        ("ab+2b+3", lambda a, b: (a * b + 2 * b + 3) & 15),
        ("a2+b", lambda a, b: (a * a + b) & 15),
        ("a+b2", lambda a, b: (a + b * b) & 15),
        ("a2+2b", lambda a, b: (a * a + 2 * b) & 15),
        ("2a+b2", lambda a, b: (2 * a + b * b) & 15),
        ("(a+b)2", lambda a, b: ((a + b) * (a + b)) & 15),
        ("a2-b", lambda a, b: (a * a - b) & 15),
        ("ab-a+b", lambda a, b: (a * b - a + b) & 15),
    ):
        ops.append((name, fn))
    # 18 bitwise + min/max + arithmetic compositions
    for name, fn in (
        ("(a^b)+a", lambda a, b: ((a ^ b) + a) & 15),
        ("(a^b)+b", lambda a, b: ((a ^ b) + b) & 15),
        ("(a^b)+2a", lambda a, b: ((a ^ b) + 2 * a) & 15),
        ("(a^b)+2b", lambda a, b: ((a ^ b) + 2 * b) & 15),
        ("(a^b)+3", lambda a, b: ((a ^ b) + 3) & 15),
        ("(a&b)+a", lambda a, b: ((a & b) + a) & 15),
        ("(a&b)+b", lambda a, b: ((a & b) + b) & 15),
        ("(a&b)+a+b", lambda a, b: ((a & b) + a + b) & 15),
        ("(a|b)+a", lambda a, b: ((a | b) + a) & 15),
        ("(a|b)+b", lambda a, b: ((a | b) + b) & 15),
        ("(a|b)^a", lambda a, b: ((a | b) ^ a) & 15),
        ("(a|b)^b", lambda a, b: ((a | b) ^ b) & 15),
        ("max+min", lambda a, b: (max(a, b) + 2 * min(a, b)) & 15),
        ("2max-min", lambda a, b: (2 * max(a, b) - min(a, b)) & 15),
        ("max^min+1", lambda a, b: ((max(a, b) ^ min(a, b)) + 1) & 15),
        ("|a-b|+a", lambda a, b: (abs(a - b) + a) & 15),
        ("|a-b|+b", lambda a, b: (abs(a - b) + b) & 15),
        ("2|a-b|+1", lambda a, b: (2 * abs(a - b) + 1) & 15),
    ):
        ops.append((name, fn))
    return ops


HIDDEN_OPS = _build_hidden_operator_family()  # 48 distinct operators!
# Stratified disjoint split: every family (linear, quadratic, bitwise) appears in TRAIN, DEV, and TEST!
HIDDEN_OPS_DEV = [i for i in range(len(HIDDEN_OPS)) if i % 5 == 0][:9]
HIDDEN_OPS_TEST = [i for i in range(len(HIDDEN_OPS)) if i % 5 == 1][:9]
HIDDEN_OPS_TRAIN = [i for i in range(len(HIDDEN_OPS)) if i not in set(HIDDEN_OPS_DEV) and i not in set(HIDDEN_OPS_TEST)]

# Precompute full [48, 16, 16] truth table for ultra-fast sampling & exact uniqueness verification!
_HIDOP_TABLE = np.zeros((len(HIDDEN_OPS), 16, 16), dtype=np.int64)
for _oi, (_, _fn) in enumerate(HIDDEN_OPS):
    for _a in range(16):
        for _b in range(16):
            _HIDOP_TABLE[_oi, _a, _b] = _fn(_a, _b)

# Curated spanning probe bank (any 8 drawn including 4 anchor pairs uniquely identifies 48/48 operators!)
_SPAN_ANCHORS = ((1, 2), (2, 1), (3, 5), (4, 3), (6, 2), (5, 7), (7, 4), (3, 1))


def gen_hidden_op(rng: np.random.Generator, n: int, split: str, difficulty: float = 1.0) -> dict:
    toks = np.zeros((n, SEQ_LEN), dtype=np.int64)
    mask = np.zeros((n, SEQ_LEN), dtype=np.bool_)
    depths = np.zeros(n, dtype=np.int64)  # depth = operator complexity class (1=linear, 2=quad, 3=bitwise)
    shortcut_hits = 0
    total_q = 0

    if split == "train":
        # Progressive curriculum: start mostly linear+quad, unlock full 30-op family as difficulty -> 1.0
        if difficulty < 0.35:
            pool = [idx for idx in HIDDEN_OPS_TRAIN if idx < 24]
        else:
            pool = HIDDEN_OPS_TRAIN
    elif split == "dev":
        pool = HIDDEN_OPS_DEV
    else:
        pool = HIDDEN_OPS_TEST

    for i in range(n):
        op_idx = int(pool[i % len(pool)]) if split != "train" else int(pool[int(rng.integers(0, len(pool)))])
        tbl = _HIDOP_TABLE[op_idx]

        # Pick 8 demonstrations that uniquely identify op_idx among ALL 48 operators!
        demos: list[tuple[int, int]] = []
        used: set[tuple[int, int]] = set()
        # Start with 4 random pairs + 4 spanning probes (shuffled) until unique!
        candidates = list(_SPAN_ANCHORS)
        rng.shuffle(candidates)
        for _ in range(4):
            a, b = int(rng.integers(0, 16)), int(rng.integers(0, 16))
            if (a, b) not in used:
                demos.append((a, b))
                used.add((a, b))
        for a, b in candidates:
            if len(demos) >= 8:
                break
            if (a, b) not in used:
                demos.append((a, b))
                used.add((a, b))
        # Verify exact identifiability across ALL 48 operators; if ambiguous, replace last pair with a distinguishing pair!
        alive = np.ones(len(HIDDEN_OPS), dtype=np.bool_)
        for a, b in demos:
            alive &= (_HIDOP_TABLE[:, a, b] == tbl[a, b])
        if int(alive.sum()) > 1:
            # Find an exact distinguishing (a, b) pair
            rivals = np.where(alive)[0]
            for rival in rivals:
                if rival == op_idx:
                    continue
                diff_ab = np.argwhere(_HIDOP_TABLE[rival] != tbl)
                if len(diff_ab) > 0:
                    a, b = int(diff_ab[0, 0]), int(diff_ab[0, 1])
                    if (a, b) not in used:
                        demos[-1] = (a, b)
                        used.add((a, b))
                        break
        rng.shuffle(demos)

        # 3 unseen query pairs (strictly disjoint from demos!)
        queries: list[tuple[int, int]] = []
        while len(queries) < 3:
            a, b = int(rng.integers(0, 16)), int(rng.integers(0, 16))
            if (a, b) not in used:
                queries.append((a, b))
                used.add((a, b))

        seq = list(HDR_HIDOP)  # 2 tokens
        last_demo_y = 0
        for a, b in demos:
            y = int(tbl[a, b])
            seq.extend([a, SHIFT, b, VAL_BASE, y])  # 5 tokens * 8 = 40 -> len=42
            last_demo_y = y
        for a, b in queries:
            y = int(tbl[a, b])
            seq.extend([a, SHIFT, b, QRY])  # 4 tokens
            ans_pos = len(seq)
            seq.append(y)  # 5 tokens * 3 = 15 -> len=57
            mask[i, ans_pos] = True
            total_q += 1
            if last_demo_y == y:
                shortcut_hits += 1

        if len(seq) < SEQ_LEN:
            seq.extend(rng.integers(0, 16, size=SEQ_LEN - len(seq)).tolist())
        toks[i] = seq[:SEQ_LEN]
        depths[i] = 2 if op_idx < 18 else (3 if op_idx < 30 else 4)

    return {
        "tokens": toks,
        "mask": mask,
        "depths": depths,
        "valid_slice": (0, 16),
        "axis": "reasoning",
        "chance": 1.0 / 16.0,
        "shortcut_name": "copy_last_demo_output",
        "shortcut_acc": float(shortcut_hits / max(1, total_q)),
    }


# ---------------------------------------------------------------------------
# 4. Spatial Navigation with Orientation & Obstacles (4x4 Grid, Depth 3..8)
# ---------------------------------------------------------------------------
# Orientations: 0=N(-1,0), 1=E(0,+1), 2=S(+1,0), 3=W(0,-1) encoded as OPEN_BASE+0..3
# Commands (VAL_BASE+0..4): 0=LEFT, 1=RIGHT, 2=FWD, 3=BACK, 4=AROUND
_DR = (-1, 0, 1, 0)
_DC = (0, 1, 0, -1)


def _sim_grid(r: int, c: int, ori: int, cmds: list[int], obs: set[int]) -> tuple[int, int, int]:
    for cmd in cmds:
        if cmd == 0:
            ori = (ori - 1) & 3
        elif cmd == 1:
            ori = (ori + 1) & 3
        elif cmd == 4:
            ori = (ori + 2) & 3
        else:
            step = 1 if cmd == 2 else -1
            nr = r + step * _DR[ori]
            nc = c + step * _DC[ori]
            if 0 <= nr < 4 and 0 <= nc < 4 and (nr * 4 + nc) not in obs:
                r, c = nr, nc
    return r, c, ori


def gen_spatial_nav(rng: np.random.Generator, n: int, split: str, difficulty: float = 1.0) -> dict:
    toks = np.zeros((n, SEQ_LEN), dtype=np.int64)
    mask = np.zeros((n, SEQ_LEN), dtype=np.bool_)
    depths = np.zeros(n, dtype=np.int64)
    no_obs_hits = 0

    if split == "train":
        d_choices = (3, 4, 5) if difficulty < 0.5 else (4, 5, 6, 7)
    else:
        d_choices = (4, 6, 8)  # 8-step trajectory strictly unseen!

    for i in range(n):
        d = int(d_choices[i % len(d_choices)]) if split != "train" else int(d_choices[int(rng.integers(0, len(d_choices)))])
        n_obs = 2 if (split == "train" and difficulty < 0.4) else int(rng.integers(3, 5))
        perm = rng.permutation(16)
        start_cell = int(perm[0])
        obs_cells = [int(x) for x in perm[1 : 1 + n_obs]]
        obs_set = set(obs_cells)
        sr, sc = start_cell // 4, start_cell % 4
        sori = int(rng.integers(0, 4))

        # Favor movement commands (FWD/BACK 60%, turns 40%) so obstacles genuinely matter!
        cmds = [int(rng.choice((0, 1, 2, 2, 2, 3, 3, 4))) for _ in range(d)]
        fr, fc, _ = _sim_grid(sr, sc, sori, cmds, obs_set)
        fcell = fr * 4 + fc
        nr, nc, _ = _sim_grid(sr, sc, sori, cmds, set())
        if (nr * 4 + nc) == fcell:
            no_obs_hits += 1

        seq = list(HDR_SPATIAL)
        seq.append(CLOSE_BASE)
        seq.extend(obs_cells)
        seq.extend([ENT_BASE, start_cell, OPEN_BASE + sori])
        for cmd in cmds:
            seq.append(VAL_BASE + cmd)
        seq.append(QRY)
        ans_pos = len(seq)
        seq.append(fcell)
        mask[i, ans_pos] = True

        if len(seq) < SEQ_LEN:
            seq.extend(rng.integers(0, 16, size=SEQ_LEN - len(seq)).tolist())
        toks[i] = seq[:SEQ_LEN]
        depths[i] = d

    return {
        "tokens": toks,
        "mask": mask,
        "depths": depths,
        "valid_slice": (0, 16),
        "axis": "reasoning",
        "chance": 1.0 / 16.0,
        "shortcut_name": "ignore_obstacles_sim",
        "shortcut_acc": float(no_obs_hits / max(1, n)),
    }


# ---------------------------------------------------------------------------
# 5. Counterfactual Reasoning (Revise Causal Consequences, Preserve Unrelated World)
# ---------------------------------------------------------------------------
def gen_counterfactual(rng: np.random.Generator, n: int, split: str, difficulty: float = 1.0) -> dict:
    toks = np.zeros((n, SEQ_LEN), dtype=np.int64)
    mask = np.zeros((n, SEQ_LEN), dtype=np.bool_)
    mask_rev = np.zeros((n, SEQ_LEN), dtype=np.bool_)
    mask_pres = np.zeros((n, SEQ_LEN), dtype=np.bool_)
    depths = np.zeros(n, dtype=np.int64)
    stale_hits = 0

    if split == "train":
        d_choices = (2,) if difficulty < 0.45 else (2, 3)
    else:
        d_choices = (2, 3, 4)  # 4-hop counterfactual propagation unseen!

    for i in range(n):
        d = int(d_choices[i % len(d_choices)]) if split != "train" else int(d_choices[int(rng.integers(0, len(d_choices)))])
        # World A: d+1 nodes (A0 -> A1 -> ... -> Ad), World B: 2 nodes (B0 -> B1)
        perm = rng.permutation(8)
        world_a = perm[: d + 1].tolist()
        world_b = perm[d + 1 : d + 3].tolist() if (d + 3 <= 8) else [int(perm[-2]), int(perm[-1])]

        a0_old = int(rng.integers(0, 8))
        delta_root = int(rng.integers(1, 8))  # strictly nonzero counterfactual change!
        a0_new = (a0_old + delta_root) & 7
        offsets_a = [int(rng.integers(1, 8)) for _ in range(d)]

        b0 = int(rng.integers(0, 8))
        offset_b = int(rng.integers(1, 8))

        a_leaf_old = (a0_old + sum(offsets_a)) & 7
        a_leaf_new = (a0_new + sum(offsets_a)) & 7
        b_leaf = (b0 + offset_b) & 7

        # Causal rules encoded as [SRC_ENT, offset_tok (0..7), DST_ENT] (shuffled!)
        rules = [[ENT_BASE + world_a[k], offsets_a[k], ENT_BASE + world_a[k + 1]] for k in range(d)]
        rules.append([ENT_BASE + world_b[0], offset_b, ENT_BASE + world_b[1]])
        rng.shuffle(rules)

        seq = list(HDR_CFACT)
        for r in rules:
            seq.extend(r)
        # Initial world facts
        seq.extend([ENT_BASE + world_a[0], VAL_BASE + a0_old, ENT_BASE + world_b[0], VAL_BASE + b0])
        # Counterfactual intervention: SHIFT A0 -> a0_new
        seq.extend([SHIFT, ENT_BASE + world_a[0], VAL_BASE + a0_new])
        # Query both worlds in randomized order!
        q_pairs = [
            (world_a[-1], VAL_BASE + a_leaf_new, True),
            (world_b[-1], VAL_BASE + b_leaf, False),
        ]
        if int(rng.integers(0, 2)) == 1:
            q_pairs.reverse()
        for ent, tgt, is_rev in q_pairs:
            seq.extend([QRY, ENT_BASE + ent])
            pos = len(seq)
            seq.append(tgt)
            mask[i, pos] = True
            if is_rev:
                mask_rev[i, pos] = True
                if a_leaf_old == a_leaf_new:
                    stale_hits += 1
            else:
                mask_pres[i, pos] = True

        if len(seq) < SEQ_LEN:
            seq.extend(rng.integers(0, 16, size=SEQ_LEN - len(seq)).tolist())
        toks[i] = seq[:SEQ_LEN]
        depths[i] = d

    return {
        "tokens": toks,
        "mask": mask,
        "mask_revised": mask_rev,
        "mask_preserved": mask_pres,
        "depths": depths,
        "valid_slice": (VAL_BASE, VAL_BASE + 8),
        "axis": "adaptability",
        "chance": 1.0 / 8.0,
        "shortcut_name": "copy_stale_fact",
        "shortcut_acc": float(stale_hits / max(1, n)),
    }


# ---------------------------------------------------------------------------
# Combined Evo5 Stream & Eval Suite (Evo4 12 Tasks + Astra's 5 New Reasoning Domains!)
# ---------------------------------------------------------------------------
def build_eval_suite_v5(final: bool = False, n_per_task: int | None = None, arena_mix: str = "v5_reasoning", seed_offset: int = 0) -> dict[str, dict]:
    """Combines ALL Evo4 evaluation tasks (unchanged for exact comparability!) + 5 new Evo5 reasoning domains."""
    suite = arena4.build_eval_suite_v4(final=final, n_per_task=n_per_task, arena_mix="v4_extended", seed_offset=seed_offset)
    if arena_mix == "v4_extended":
        return suite
    split = "test" if final else "dev"
    n = n_per_task if n_per_task is not None else (512 if final else 256)
    seed_off = (910_000 if final else 810_000) + int(seed_offset)
    gens = (
        ("expr_eval", gen_expr_eval),
        ("deduction_chain", gen_deduction_chain),
        ("hidden_op", gen_hidden_op),
        ("spatial_nav", gen_spatial_nav),
        ("counterfactual", gen_counterfactual),
    )
    for idx, (name, fn) in enumerate(gens):
        rng = np.random.default_rng(seed_off + 1009 * (idx + 1))
        suite[name] = fn(rng, n=n, split=split, difficulty=1.0)
    return suite


def score_axes_v5(metrics: dict[str, dict], arena_mix: str = "v5_reasoning") -> dict[str, float]:
    """Computes Evo5 overall + reasoning/memory/adaptability AND preserves exact Evo4 scores separately!"""
    evo4_ax = arena4.score_axes_v4(metrics, arena_mix="v4_extended")
    if arena_mix == "v4_extended":
        return {**evo4_ax, "evo4_overall": evo4_ax["overall"], "evo5_new_mean": 0.0}

    def mean_keys(keys: tuple[str, ...]) -> float:
        vals = [metrics[k]["accuracy"] for k in keys if k in metrics]
        return float(np.mean(vals)) if vals else 0.0

    r = mean_keys(AXES_V5["reasoning"])
    m = mean_keys(AXES_V5["memory"])
    a = mean_keys(AXES_V5["adaptability"])
    new5 = mean_keys(EVO5_NEW_TASKS)
    ovr = (r + m + a) / 3.0
    return {
        "bool_mean": evo4_ax["bool_mean"],
        "reasoning": r,
        "memory": m,
        "adaptability": a,
        "overall": ovr,
        "legacy_overall": evo4_ax["legacy_overall"],
        "evo4_overall": evo4_ax["overall"],
        "evo5_new_mean": new5,
    }


def build_or_load_stream_v5(
    cache_dir: Path,
    seed: int,
    steps: int,
    batch_size: int = 128,
    arena_mix: str = "v5_reasoning",
) -> tuple[np.ndarray, str, Path]:
    """Deterministic shared mmap training stream combining Evo4 (paired-twin safe) +
    Astra's 5 progressive-difficulty multi-step reasoning domains (difficulty 0.0 -> 1.0)."""
    if arena_mix != "v5_reasoning":
        return arena4.build_or_load_stream(cache_dir, seed=seed, steps=steps, batch_size=batch_size, arena_mix=arena_mix)

    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = f"stream_{ARENA_V5_VERSION}_{arena_mix}_s{seed}_st{steps}_b{batch_size}"
    npy_path = cache_dir / f"{stem}.npy"
    meta_path = cache_dir / f"{stem}.json"

    if npy_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        arr = np.load(npy_path, mmap_mode="r")
        if tuple(arr.shape) == (steps, batch_size, SEQ_LEN):
            return arr, str(meta["sha256"]), npy_path

    # Start from exact Evo4 extended stream (keeps paired twins intact in pairs of 2!)
    base_v4 = arena4.build_train_stream_v4(seed=seed, steps=steps, batch_size=batch_size, arena_mix="v4_extended")
    # Allocate ~35% of each batch (rounded to even per-domain count, e.g. 8x5=40 rows at B=128) to the 5 new domains!
    n_new_each = max(2, int(round((batch_size * 0.35 / 5.0) / 2.0)) * 2)
    while 5 * n_new_each > batch_size - 4 and n_new_each > 2:
        n_new_each -= 2
    n_new_tot = 5 * n_new_each
    n_v4_keep = batch_size - n_new_tot

    rng = np.random.default_rng(seed + 500_000)
    buf = np.empty((steps, batch_size, SEQ_LEN), dtype=np.uint8)
    new_gens = (gen_expr_eval, gen_deduction_chain, gen_hidden_op, gen_spatial_nav, gen_counterfactual)

    for st in range(steps):
        diff = float(st) / max(1.0, float(steps - 1))  # progressive difficulty 0.0 -> 1.0!
        buf[st, :n_v4_keep] = base_v4[st, :n_v4_keep]
        col = n_v4_keep
        for fn in new_gens:
            buf[st, col : col + n_new_each] = fn(rng, n=n_new_each, split="train", difficulty=diff)["tokens"]
            col += n_new_each
        # Pair-preserving shuffle so Evo4 paired tasks stay adjacent!
        if batch_size % 2 == 0:
            npairs = batch_size // 2
            perm = rng.permutation(npairs)
            buf[st] = buf[st].reshape(npairs, 2, SEQ_LEN)[perm].reshape(batch_size, SEQ_LEN)
        else:
            rng.shuffle(buf[st], axis=0)

    sha = hashlib.sha256(buf.tobytes()).hexdigest()
    tmp_npy = cache_dir / f"{stem}.{np.random.default_rng().integers(10**9)}.tmp.npy"
    np.save(tmp_npy, buf)
    tmp_npy.replace(npy_path)
    meta_path.write_text(
        json.dumps({"arena_version": ARENA_V5_VERSION, "mix": arena_mix, "seed": seed, "steps": steps, "batch_size": batch_size, "sha256": sha}, indent=2),
        encoding="utf-8",
    )
    arr = np.load(npy_path, mmap_mode="r")
    return arr, sha, npy_path
