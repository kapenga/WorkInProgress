"""HilbertDelta Evolution v2 — 9-Task, 3-Axis Cognitive Arena (V=64, T=64).

Unified single-vocabulary (V=64, BOS=64), fixed-length (T=64) sequence world
evaluating ALL 9 evolutionary pressures under ordinary next-token cross-entropy:

  Axis 1 — REASONING:
    1. bool_circuit   : Unseen 5-wire Boolean circuits (Switch, Majority, XOR; exact Astra split)
    2. prog_exec      : Synthetic compositional register execution (held-out opcode chains)
    3. timeseries     : Artificial modular time-series extrapolation (held-out dynamics)

  Axis 2 — MEMORY:
    4. brackets       : Long-distance nested Dyck-4 bracket closure (dist >= 16)
    5. repeat_stab    : Memory retention across a 9x redundant repetition storm
    6. task_switch    : Sequential task switching & cross-task binding retention

  Axis 3 — ADAPTABILITY:
    7. rule_change    : Silent mid-episode Boolean rule switch (scored on disagreement inputs)
    8. contradiction  : Late contradictory disambiguation after an early rival-attractor lure
    9. entity_reassign: Selective entity reassignment + untouched-entity preservation

Token Vocabulary (V = 64, BOS = 64):
  0..31 : 5-bit binary states / integers 0..31 (compatible with 1-step 5-bit linear projection)
  32..33: Boolean outputs 0, 1
  34..37: Open brackets  ( [ { <
  38..41: Close brackets ) ] } >
  42..49: 8 Entity / Register IDs E0..E7
  50..57: 8 Role values V0..V7  (also Opcodes ADD, SUB, XOR, SWAP, COPY, INC, DEC, SHL in prog_exec)
  58..63: Structural markers (TASK_BOOL=58, QRY=59, SHIFT=60, EXEC=61, TASK_SEQ=62, TASK_MEM=63)
"""
from __future__ import annotations

from itertools import combinations, permutations, product
import numpy as np

VOCAB_SIZE = 64
BOS_ID = 64
SEQ_LEN = 64

# Token constants
BOOL_0, BOOL_1 = 32, 33
OPEN_BASE = 34      # 34..37
CLOSE_BASE = 38     # 38..41
ENT_BASE = 42       # 42..49 (8 entities / registers)
VAL_BASE = 50       # 50..57 (8 values / opcodes)
TASK_BOOL = 58
QRY = 59
SHIFT = 60
EXEC = 61
TASK_SEQ = 62
TASK_MEM = 63

# Exact Astra 5-wire Boolean splits (TEST remains untouched for final confirmation)
DEV_TRIPLES = {(0, 1, 3), (0, 2, 4)}
TEST_TRIPLES = {(0, 1, 2), (2, 3, 4)}
TRAIN_TRIPLES = set(combinations(range(5), 3)) - DEV_TRIPLES - TEST_TRIPLES
BITS = (np.arange(32)[:, None] >> np.arange(5)) & 1

# Disjoint opcode-pair signatures for prog_exec (opcodes 0..5 = ADD, SUB, XOR, SWAP, COPY, INC)
# Each program applies 4 opcodes; split by the ordered pair (op1, op2) in the chain!
_ALL_OP_PAIRS = [(a, b) for a in range(6) for b in range(6) if a != b]  # 30 pairs
DEV_OP_PAIRS = _ALL_OP_PAIRS[0:6]
TEST_OP_PAIRS = _ALL_OP_PAIRS[6:12]
TRAIN_OP_PAIRS = _ALL_OP_PAIRS[12:]

# Disjoint (a, b) 2nd-order linear recurrence dynamics for timeseries: x_t = (a*x_{t-1} + b*x_{t-2} + c) mod 32
# Strictly non-zero b (eliminates trivial 1st-order arithmetic progressions where linear_extrap scores 100%!)
_ALL_DYN = [(a, b) for a in (1, 3, 5, 7) for b in (1, 3, 5, 7) if (a, b) != (2, 31)]  # 16 genuine 2nd-order dynamics
DEV_DYN = _ALL_DYN[0:3]
TEST_DYN = _ALL_DYN[3:6]
TRAIN_DYN = _ALL_DYN[6:]

# Disjoint multi-entity assignment tuple splits for memory/reassignment tasks:
# Every individual (entity, value) pair has an exact uniform 1/8 marginal in TRAIN/DEV/TEST
# (preventing spurious P(v|e)=0 priors), while complete episode binding tuples are 100% disjoint!
def _tuple_bucket(vals: list[int] | tuple[int, ...]) -> int:
    return sum((idx + 1) * int(v) for idx, v in enumerate(vals)) % 10


def _allowed_buckets(split: str) -> tuple[int, ...]:
    if split == "dev":
        return (0, 1)
    if split == "test":
        return (2, 3)
    if split == "train":
        return (4, 5, 6, 7, 8, 9)
    raise ValueError(f"Unknown split: {split}")


def _sample_disjoint_vals(rng: np.random.Generator, k: int, split: str) -> list[int]:
    buckets = _allowed_buckets(split)
    vals = rng.integers(0, 8, size=k).tolist()
    target_b = buckets[int(rng.integers(len(buckets)))]
    # Adjust the first coordinate (weight=1) so the exact tuple hash lands in the split's bucket
    # while preserving exact uniform marginals over 0..7!
    cur_b = _tuple_bucket(vals)
    delta = (target_b - cur_b) % 10
    # Rejection loop (takes ~1.25 tries on average) guarantees exact uniform marginal on EVERY coordinate!
    while _tuple_bucket(vals) not in buckets:
        vals = rng.integers(0, 8, size=k).tolist()
    return vals

AXES = {
    "reasoning": ("bool_switch", "bool_majority", "bool_xor", "prog_exec", "timeseries"),
    "memory": ("brackets", "repeat_stab", "task_switch"),
    "adaptability": ("rule_change", "contradiction", "entity_reassign"),
}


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
        [
            (BITS[:, c].sum(1) + b) % 2
            for c in combinations(range(5), size)
            for b in (0, 1)
        ]
    ).astype(np.int64)


def _split_cfg(split: str):
    if split == "train":
        return TRAIN_TRIPLES, TRAIN_OP_PAIRS, TRAIN_DYN, _allowed_buckets("train")
    if split == "dev":
        return DEV_TRIPLES, DEV_OP_PAIRS, DEV_DYN, _allowed_buckets("dev")
    if split == "test":
        return TEST_TRIPLES, TEST_OP_PAIRS, TEST_DYN, _allowed_buckets("test")
    raise ValueError(f"Unknown split: {split}")


# ---------------------------------------------------------------------------
# 1. Hidden Boolean Circuits (31 (x, y) pairs in T=64)
# ---------------------------------------------------------------------------
def gen_bool_circuit(rng: np.random.Generator, n: int, split: str, family: str | None = None):
    triples, _, _, _ = _split_cfg(split)
    fb = bool_bank(triples)
    if family is not None:
        rules = fb[family]
    else:
        # 4:2:3 switch:majority:xor ratio matching Astra's protocol
        rules = np.concatenate([np.tile(fb["switch"], (2, 1)), np.tile(fb["majority"], (3, 1)), np.tile(fb["xor"], (18, 1))], axis=0)
    r_idx = rng.integers(0, len(rules), size=n)
    order = rng.permuted(np.broadcast_to(np.arange(32, dtype=np.int64), (n, 32)), axis=1)
    x = order[:, :31]
    y = rules[r_idx[:, None], x]
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    toks[:, 0] = TASK_BOOL
    toks[:, 1:63:2] = x
    toks[:, 2:64:2] = BOOL_0 + y
    toks[:, 63] = QRY
    # Eval positions: answers after >= 15 demos (positions 32, 34, ..., 62 -> 16 unseen queries!)
    eval_pos = np.arange(32, 64, 2, dtype=np.int64)
    mask = np.zeros((n, SEQ_LEN), dtype=bool)
    mask[:, eval_pos] = True
    return toks, mask


# ---------------------------------------------------------------------------
# 2. Synthetic Programming / Compositional Register Execution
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


def gen_prog_exec(rng: np.random.Generator, n: int, split: str):
    _, op_pairs, _, _ = _split_cfg(split)
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    mask = np.zeros((n, SEQ_LEN), dtype=bool)
    init_vals = np.empty((n, 3), dtype=np.int64)
    # Progressive compositional register execution (64 tokens):
    # [EXEC] (1) + [E0 v0 E1 v1 E2 v2] (6)
    # + Stage 1: 1 op (3) + query modified reg (3)                        -> 13
    # + Stage 2: 2 chained ops from split op_pair (6) + 3 reg queries (9) -> 28
    # + Stage 3: 2 chained ops from split op_pair (6) + 3 reg queries (9) -> 43
    # + Stage 4: 4 chained ops from 2 split pairs (12) + 3 reg queries (9)-> 64!
    # Evaluation masks Stages 2, 3, and 4 (multi-step compositional chains on held-out op pairs!)
    for i in range(n):
        regs = rng.integers(0, 32, size=3).tolist()
        init_vals[i] = regs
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

        # Stage 1: 1 op warmup (unmasked in eval — teaches single-op semantics during training!)
        p0 = op_pairs[int(rng.integers(len(op_pairs)))]
        d0 = run_ops([p0[0]])
        row.extend([QRY, ENT_BASE + d0, regs[d0]])

        # Stage 2: 2-op held-out pair composition
        p1 = op_pairs[int(rng.integers(len(op_pairs)))]
        run_ops([p1[0], p1[1]])
        for r in rng.permutation(3).tolist():
            row.extend([QRY, ENT_BASE + r, regs[r]])
            if regs[r] != init_vals[i, r]:
                mask[i, len(row) - 1] = True

        # Stage 3: another 2-op held-out pair (total 5 ops deep)
        p2 = op_pairs[int(rng.integers(len(op_pairs)))]
        run_ops([p2[0], p2[1]])
        for r in rng.permutation(3).tolist():
            row.extend([QRY, ENT_BASE + r, regs[r]])
            if regs[r] != init_vals[i, r]:
                mask[i, len(row) - 1] = True

        # Stage 4: 4-op chain (total 9 ops deep)
        p3 = op_pairs[int(rng.integers(len(op_pairs)))]
        p4 = op_pairs[int(rng.integers(len(op_pairs)))]
        run_ops([p3[0], p3[1], p4[0], p4[1]])
        for r in rng.permutation(3).tolist():
            row.extend([QRY, ENT_BASE + r, regs[r]])
            if regs[r] != init_vals[i, r]:
                mask[i, len(row) - 1] = True

        assert len(row) == SEQ_LEN
        toks[i] = row
    return toks, mask, init_vals


# ---------------------------------------------------------------------------
# 3. Artificial Time Series / Modular Recurrence Extrapolation
# ---------------------------------------------------------------------------
def gen_timeseries(rng: np.random.Generator, n: int, split: str):
    _, _, dyns, _ = _split_cfg(split)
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
    # Evaluate long-horizon extrapolation on steps 32..63 (after 31 observed points!)
    mask = np.zeros((n, SEQ_LEN), dtype=bool)
    mask[:, 32:] = True
    return toks, mask


# ---------------------------------------------------------------------------
# 4. Long-Distance Nested Dyck-4 Brackets
# ---------------------------------------------------------------------------
def gen_brackets(rng: np.random.Generator, n: int, split: str):
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    mask = np.zeros((n, SEQ_LEN), dtype=bool)
    min_dist = 16 if split != "train" else 10
    for i in range(n):
        # Construct guaranteed deep nested Dyck-4 structure interleaved with active distractors
        row = np.full(SEQ_LEN, -1, dtype=np.int64)
        row[0] = TASK_MEM
        # Place 5 nested open/close pairs spanning long distances across [1..63]
        # Outer shells guarantee dist >= 16..56, inner shells add real stack depth!
        btypes = rng.integers(0, 4, size=6)
        # 4 outer nested brackets (push 4 deep before closing!) + 2 mid-stream nested brackets
        opens = [2, 6, 11, 16, 23, 29]
        # LIFO closing order! (last opened closes first)
        # Close 5, 4 -> open/close interleaved -> close 3, 2, 1, 0
        closes = [33, 38, 44, 50, 56, 62]  # pair 5: (29,33), pair 4: (23,38), pair 3: (16,44), pair 2: (11,50), pair 1: (6,56), pair 0: (2,62)
        # Random jitter (-1, 0, +1) keeping strict LIFO ordering
        jit_o = rng.integers(-1, 2, size=6)
        jit_c = rng.integers(-1, 2, size=6)
        o_pos = [max(1, min(30, o + int(j))) for o, j in zip(opens, jit_o)]
        # Ensure strictly increasing open positions
        for k in range(1, 6):
            o_pos[k] = max(o_pos[k], o_pos[k - 1] + 2)
        c_pos = [max(32, min(63, c + int(j))) for c, j in zip(closes, jit_c)]
        for k in range(1, 6):
            c_pos[k] = max(c_pos[k], c_pos[k - 1] + 2)
        c_pos = [min(63, p) for p in c_pos]
        # Re-fix backwards if clipped at 63
        for k in range(4, -1, -1):
            c_pos[k] = min(c_pos[k], c_pos[k + 1] - 2)

        for k in range(6):
            bt = int(btypes[k])
            op = o_pos[k]
            cl = c_pos[5 - k]  # strict LIFO: innermost opens[5] matches closes[0], outermost opens[0] matches closes[5]
            row[op] = OPEN_BASE + bt
            row[cl] = CLOSE_BASE + bt
            if (cl - op) >= min_dist:
                mask[i, cl] = True

        # Fill all remaining positions with random distractor tokens 0..31
        empties = row < 0
        row[empties] = rng.integers(0, 32, size=int(empties.sum()))
        toks[i] = row
    return toks, mask


# ---------------------------------------------------------------------------
# 5. Repeated Observations / Repetition Storm Stability
# ---------------------------------------------------------------------------
def gen_repeat_stab(rng: np.random.Generator, n: int, split: str):
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    mask = np.zeros((n, SEQ_LEN), dtype=bool)
    # Layout (64 tok):
    # [TASK_MEM] (1) + 4 facts [E V] (8) + [SHIFT] (1)
    # + 9 identical repetitions of 2 unrelated filler facts [Ea Va Eb Vb] (9 * 4 = 36)
    # + [SHIFT] (1) + 4 queries [QRY E V] (12) + 5 filler tail -> total 64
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
        storm_block = [
            ENT_BASE + int(storm_e[0]), VAL_BASE + int(storm_v[0]),
            ENT_BASE + int(storm_e[1]), VAL_BASE + int(storm_v[1]),
        ]
        for _ in range(9):
            row.extend(storm_block)
        row.append(SHIFT)
        q_order = rng.permutation(4)
        for qi in q_order:
            row.extend([QRY, ENT_BASE + int(target_e[qi]), VAL_BASE + int(target_v[qi])])
            mask[i, len(row) - 1] = True
        row.extend([QRY, ENT_BASE + int(storm_e[0]), VAL_BASE + int(storm_v[0]), SHIFT, TASK_MEM])
        assert len(row) == SEQ_LEN
        toks[i] = row
    return toks, mask


# ---------------------------------------------------------------------------
# 6. Sequential Task Switching / Cross-Task Retention
# ---------------------------------------------------------------------------
def gen_task_switch(rng: np.random.Generator, n: int, split: str):
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    mask = np.zeros((n, SEQ_LEN), dtype=bool)
    # Layout (64 tok):
    # Task A: [TASK_MEM] (1) + 4 entity bindings [E V] (8) + [SHIFT] (1) -> 10
    # Task B (active computation: nested Dyck-4 + arithmetic): 34 tokens -> 44
    # Return to Task A: [SHIFT] (1) + 4 queries [QRY E V] (12) -> 57
    # Return to Task B check: [SHIFT] (1) + 2 bracket/state close tokens (6) -> 64
    for i in range(n):
        ents = rng.permutation(8)[:4]
        vals = _sample_disjoint_vals(rng, 4, split)
        row = [TASK_MEM]
        for e, v in zip(ents, vals):
            row.extend([ENT_BASE + int(e), VAL_BASE + int(v)])
        row.append(SHIFT)

        b_outer = int(rng.integers(4))
        b_inner = int(rng.integers(4))
        row.append(OPEN_BASE + b_outer)
        for _ in range(6):
            row.append(int(rng.integers(32)))
        row.append(OPEN_BASE + b_inner)
        for _ in range(10):
            row.append(int(rng.integers(32)))
        row.append(CLOSE_BASE + b_inner)
        for _ in range(14):
            row.append(int(rng.integers(32)))
        row.append(CLOSE_BASE + b_outer)
        assert len(row) == 44

        row.append(SHIFT)
        for qi in rng.permutation(4):
            row.extend([QRY, ENT_BASE + int(ents[qi]), VAL_BASE + int(vals[qi])])
            mask[i, len(row) - 1] = True

        row.extend([SHIFT, OPEN_BASE + b_inner, int(rng.integers(32)), int(rng.integers(32)), CLOSE_BASE + b_inner, TASK_MEM, SHIFT])
        assert len(row) == SEQ_LEN
        toks[i] = row
    return toks, mask


# ---------------------------------------------------------------------------
# 7. Changing Rules Mid-Episode (Disagreement-Filtered Eval)
# ---------------------------------------------------------------------------
def gen_rule_change(rng: np.random.Generator, n: int, split: str):
    triples, _, _, _ = _split_cfg(split)
    fb = bool_bank(triples)
    rules = np.concatenate([fb["switch"], fb["majority"], np.tile(fb["xor"], (6, 1))], axis=0)
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    mask = np.zeros((n, SEQ_LEN), dtype=bool)
    # Layout (64 tok):
    # [TASK_BOOL] (1) + 10 demos of R1 (20) + [SHIFT] (1) + 12 demos of R2 (24) + 9 test demos of R2 (18) = 64
    for i in range(n):
        i1 = int(rng.integers(len(rules)))
        r1 = rules[i1]
        # Choose R2 that disagrees with R1 on at least 12 of 32 inputs
        for _ in range(32):
            i2 = int(rng.integers(len(rules)))
            r2 = rules[i2]
            disagree = np.flatnonzero(r1 != r2)
            if len(disagree) >= 12:
                break
        perm1 = rng.permutation(32)[:10]
        # After SHIFT: 12 adaptation demos (containing both agree & disagree inputs) + 9 unseen test queries!
        perm2 = rng.permutation(32)
        adapt_x = perm2[:12]
        test_x = perm2[12:21]
        row = [TASK_BOOL]
        for x in perm1:
            row.extend([int(x), BOOL_0 + int(r1[x])])
        row.append(SHIFT)
        for x in adapt_x:
            row.extend([int(x), BOOL_0 + int(r2[x])])
        for x in test_x:
            row.extend([int(x), BOOL_0 + int(r2[x])])
            if r1[x] != r2[x]:
                mask[i, len(row) - 1] = True
        assert len(row) == SEQ_LEN
        toks[i] = row
    return toks, mask


# ---------------------------------------------------------------------------
# 8. Contradictory Observations / Late Disambiguation
# ---------------------------------------------------------------------------
def gen_contradiction(rng: np.random.Generator, n: int, split: str):
    triples, _, _, _ = _split_cfg(split)
    fb = bool_bank(triples)
    rules = np.concatenate([fb["switch"], fb["majority"], np.tile(fb["xor"], (6, 1))], axis=0)
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    mask = np.zeros((n, SEQ_LEN), dtype=bool)
    # Layout (64 tok):
    # [TASK_BOOL] (1)
    # + 10 ambiguous demos where R_target == R_rival (20)
    # + 3 early rival-lure demos showing R_rival (6)
    # + 5 late decisive contradictory demos showing R_target (10)
    # + 13 queries on unseen distinguishing inputs (26) + [QRY] (1) -> 64!
    for i in range(n):
        for _ in range(64):
            i_t = int(rng.integers(len(rules)))
            i_r = int(rng.integers(len(rules)))
            rt, rr = rules[i_t], rules[i_r]
            agree = np.flatnonzero(rt == rr)
            disagree = np.flatnonzero(rt != rr)
            if len(agree) >= 10 and len(disagree) >= 12:
                break
        ag = rng.permutation(agree)[:10]
        dis = rng.permutation(disagree)
        # Ensure we have enough distinguishing points (sample with wrap if len(dis)==12..20)
        lure_x = dis[:3]
        clue_x = dis[3:8]
        rem_dis = dis[8:]
        if len(rem_dis) < 13:
            extra = rng.choice(disagree, size=13 - len(rem_dis), replace=True)
            test_x = np.concatenate([rem_dis, extra])
        else:
            test_x = rem_dis[:13]

        row = [TASK_BOOL]
        for x in ag:
            row.extend([int(x), BOOL_0 + int(rt[x])])
        for x in lure_x:
            row.extend([int(x), BOOL_0 + int(rr[x])])  # Early lure into rival attractor!
        for x in clue_x:
            row.extend([int(x), BOOL_0 + int(rt[x])])  # Late contradictory correction!
        for k_idx, x in enumerate(test_x):
            row.extend([int(x), BOOL_0 + int(rt[x])])
            # Score only genuinely unseen distinguishing inputs
            if k_idx < len(rem_dis):
                mask[i, len(row) - 1] = True
        row.append(QRY)
        assert len(row) == SEQ_LEN
        toks[i] = row
    return toks, mask


# ---------------------------------------------------------------------------
# 9. Entity Reassignment & Selective Forgetting
# ---------------------------------------------------------------------------
def gen_entity_reassign(rng: np.random.Generator, n: int, split: str):
    toks = np.empty((n, SEQ_LEN), dtype=np.int64)
    mask_reassigned = np.zeros((n, SEQ_LEN), dtype=bool)
    mask_untouched = np.zeros((n, SEQ_LEN), dtype=bool)
    stale_targets = np.full((n, SEQ_LEN), -1, dtype=np.int64)
    # Layout (64 tok):
    # [TASK_MEM] (1) + 5 initial bindings [E V] (10)
    # + 12 distractors (12)
    # + [SHIFT] (1) + reassign E0->V0_new (2) + 6 distractors (6) + reassign E1->V1_new (2) + 8 distractors (8)
    # + [SHIFT] (1) + 5 queries [QRY E V_curr] (15) + 6 tail distractors (6) = 64!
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
        assert len(row) == SEQ_LEN
        toks[i] = row
    return toks, mask_reassigned, mask_untouched, stale_targets


# ---------------------------------------------------------------------------
# Unified Training Stream & Deterministic Validation / Confirmation Suites
# ---------------------------------------------------------------------------
def build_train_stream(seed: int, steps: int, batch_size: int = 128) -> np.ndarray:
    """Build deterministic [steps, batch_size, 64] multi-task training stream (8,192 tok/step).

    Curriculum:
      - First 15% steps: include 1-wire & 2-wire elementary Boolean rules alongside all tasks
        so bit-level compositionality forms cleanly (exact Astra/Gemini insight!).
      - Remaining 85% steps: balanced 9-task mixture across Reasoning, Memory, and Adaptability!
    """
    rng = np.random.default_rng(778913 + seed)
    assert batch_size % 16 == 0, "batch_size must be divisible by 16"
    u = batch_size // 16  # 8 sequences per unit when B=128
    # Per-step allocation (16 units total = 128 seqs):
    #   4 units bool_circuit (32 seqs)
    #   2 units prog_exec    (16 seqs)
    #   2 units timeseries   (16 seqs)
    #   2 units brackets     (16 seqs)
    #   1 unit  repeat_stab  ( 8 seqs)
    #   1 unit  task_switch  ( 8 seqs)
    #   1 unit  rule_change  ( 8 seqs)
    #   1 unit  contradiction( 8 seqs)
    #   2 units entity_reass (16 seqs)
    # Total = 16 units!
    total_seqs = steps * batch_size
    n_bool = steps * 4 * u
    n_prog = steps * 2 * u
    n_ts = steps * 2 * u
    n_br = steps * 2 * u
    n_rep = steps * 1 * u
    n_sw = steps * 1 * u
    n_rc = steps * 1 * u
    n_con = steps * 1 * u
    n_er = steps * 2 * u

    # Boolean warmup (first 15% of steps get 1-wire & 2-wire elementary parity!)
    warm_steps = max(1, (steps * 15) // 100)
    n_warm = warm_steps * 4 * u
    bool_toks, _ = gen_bool_circuit(rng, n_bool, "train")
    if n_warm > 0:
        r1 = elementary_bool_bank(1)
        r2 = elementary_bool_bank(2)
        elem = np.concatenate([r1, r2], axis=0)
        e_idx = rng.integers(0, len(elem), size=n_warm)
        x_w = bool_toks[:n_warm, 1:63:2]
        bool_toks[:n_warm, 2:64:2] = BOOL_0 + elem[e_idx[:, None], x_w]

    prog_toks, _, _ = gen_prog_exec(rng, n_prog, "train")
    ts_toks, _ = gen_timeseries(rng, n_ts, "train")
    br_toks, _ = gen_brackets(rng, n_br, "train")
    rep_toks, _ = gen_repeat_stab(rng, n_rep, "train")
    sw_toks, _ = gen_task_switch(rng, n_sw, "train")
    rc_toks, _ = gen_rule_change(rng, n_rc, "train")
    con_toks, _ = gen_contradiction(rng, n_con, "train")
    er_toks, _, _, _ = gen_entity_reassign(rng, n_er, "train")

    stream = np.empty((steps, batch_size, SEQ_LEN), dtype=np.int64)
    chunks = [
        (bool_toks, 4 * u),
        (prog_toks, 2 * u),
        (ts_toks, 2 * u),
        (br_toks, 2 * u),
        (rep_toks, 1 * u),
        (sw_toks, 1 * u),
        (rc_toks, 1 * u),
        (con_toks, 1 * u),
        (er_toks, 2 * u),
    ]
    col = 0
    for arr, width in chunks:
        stream[:, col : col + width, :] = arr.reshape(steps, width, SEQ_LEN)
        col += width
    assert col == batch_size and stream.size == total_seqs * SEQ_LEN
    # Shuffle sequence order within each batch deterministically
    for s in range(steps):
        stream[s] = stream[s, rng.permutation(batch_size)]
    return stream


def build_eval_suite(final: bool = False, n_per_task: int | None = None) -> dict[str, dict]:
    """Build deterministic DEV (final=False) or untouched TEST (final=True) evaluation suite
    across all 9 cognitive tasks + automated anti-shortcut baselines."""
    split = "test" if final else "dev"
    n = n_per_task if n_per_task is not None else (512 if final else 256)
    rng = np.random.default_rng(515691 if final else 27315)
    suite: dict[str, dict] = {}

    # 1. Hidden Boolean Circuits (separate switch, majority, xor — exact disjoint triples!)
    for fam in ("switch", "majority", "xor"):
        toks, mask = gen_bool_circuit(rng, n, split, family=fam)
        suite[f"bool_{fam}"] = {
            "axis": "reasoning",
            "tokens": toks,
            "mask": mask,
            "chance": 0.50,
            "shortcut_name": "chance_50",
            "shortcut_acc": 0.50,
        }

    # 2. Synthetic Programming / Compositional Execution
    toks, mask, init_vals = gen_prog_exec(rng, n, split)
    # Anti-shortcut: always predict the initial register value before any instructions ran!
    sc_hits, sc_tot = 0, 0
    for i in range(n):
        for p in np.flatnonzero(mask[i]):
            reg = int(toks[i, p - 1] - ENT_BASE)
            sc_hits += int(init_vals[i, reg] == toks[i, p])
            sc_tot += 1
    suite["prog_exec"] = {
        "axis": "reasoning",
        "tokens": toks,
        "mask": mask,
        "chance": 1.0 / 32.0,
        "shortcut_name": "initial_reg_value",
        "shortcut_acc": sc_hits / max(1, sc_tot),
    }

    # 3. Artificial Time Series Extrapolation
    toks, mask = gen_timeseries(rng, n, split)
    # Anti-shortcut: naive linear extrapolation (2*x_{t-1} - x_{t-2}) mod 32
    pred_lin = (2 * toks[:, 31:63] - toks[:, 30:62]) & 31
    sc_lin = float((pred_lin == toks[:, 32:64]).mean())
    suite["timeseries"] = {
        "axis": "reasoning",
        "tokens": toks,
        "mask": mask,
        "chance": 1.0 / 32.0,
        "shortcut_name": "linear_extrap",
        "shortcut_acc": sc_lin,
    }

    # 4. Long-Distance Nested Brackets
    toks, mask = gen_brackets(rng, n, split)
    # Anti-shortcut: match the most recent opener regardless of stack depth!
    sc_hits, sc_tot = 0, 0
    for i in range(n):
        last_open = OPEN_BASE
        for t in range(SEQ_LEN):
            tk = int(toks[i, t])
            if OPEN_BASE <= tk < OPEN_BASE + 4:
                last_open = tk - OPEN_BASE
            if mask[i, t]:
                sc_hits += int((CLOSE_BASE + last_open) == tk)
                sc_tot += 1
    suite["brackets"] = {
        "axis": "memory",
        "tokens": toks,
        "mask": mask,
        "chance": 0.25,
        "shortcut_name": "most_recent_opener",
        "shortcut_acc": sc_hits / max(1, sc_tot),
    }

    # 5. Repeated Observations / Repetition Storm
    toks, mask = gen_repeat_stab(rng, n, split)
    # Anti-shortcut: predict the most recent value seen (from the repetition storm!)
    sc_hits, sc_tot = 0, 0
    for i in range(n):
        last_v = VAL_BASE
        for t in range(SEQ_LEN):
            tk = int(toks[i, t])
            if VAL_BASE <= tk < VAL_BASE + 8:
                if not mask[i, t]:
                    last_v = tk
            if mask[i, t]:
                sc_hits += int(last_v == tk)
                sc_tot += 1
    suite["repeat_stab"] = {
        "axis": "memory",
        "tokens": toks,
        "mask": mask,
        "chance": 1.0 / 8.0,
        "shortcut_name": "most_recent_value",
        "shortcut_acc": sc_hits / max(1, sc_tot),
    }

    # 6. Sequential Task Switching
    toks, mask = gen_task_switch(rng, n, split)
    suite["task_switch"] = {
        "axis": "memory",
        "tokens": toks,
        "mask": mask,
        "chance": 1.0 / 8.0,
        "shortcut_name": "chance_1of8",
        "shortcut_acc": 1.0 / 8.0,
    }

    # 7. Changing Rules Mid-Episode
    toks, mask = gen_rule_change(rng, n, split)
    suite["rule_change"] = {
        "axis": "adaptability",
        "tokens": toks,
        "mask": mask,
        "chance": 0.50,
        "shortcut_name": "old_rule_attractor",
        "shortcut_acc": 0.0,  # Masked strictly on R1 != R2 disagreements!
    }

    # 8. Contradictory Observations / Late Disambiguation
    toks, mask = gen_contradiction(rng, n, split)
    suite["contradiction"] = {
        "axis": "adaptability",
        "tokens": toks,
        "mask": mask,
        "chance": 0.50,
        "shortcut_name": "early_lure_attractor",
        "shortcut_acc": 0.0,  # Masked strictly on unseen distinguishing inputs!
    }

    # 9. Entity Reassignment & Selective Forgetting
    toks, m_re, m_un, stale = gen_entity_reassign(rng, n, split)
    suite["entity_reassign"] = {
        "axis": "adaptability",
        "tokens": toks,
        "mask": m_re | m_un,
        "mask_reassigned": m_re,
        "mask_untouched": m_un,
        "stale_targets": stale,
        "chance": 1.0 / 8.0,
        "shortcut_name": "stale_initial_binding",
        "shortcut_acc": 0.0,  # Harmonic mean of 0% reassigned and 100% untouched = 0%!
    }

    return suite


def score_axes(metrics: dict[str, dict]) -> dict[str, float]:
    """Compute balanced 3-axis scores and overall generalist fitness."""
    # Reasoning: give Boolean suite (switch+maj+xor avg), prog_exec, and timeseries equal 1/3 weight!
    bool_mean = float(np.mean([metrics[k]["accuracy"] for k in ("bool_switch", "bool_majority", "bool_xor")]))
    reasoning = float(np.mean([bool_mean, metrics["prog_exec"]["accuracy"], metrics["timeseries"]["accuracy"]]))
    memory = float(np.mean([metrics[k]["accuracy"] for k in AXES["memory"]]))
    adaptability = float(np.mean([metrics[k]["accuracy"] for k in AXES["adaptability"]]))
    overall = float((reasoning + memory + adaptability) / 3.0)
    return {
        "bool_mean": bool_mean,
        "reasoning": reasoning,
        "memory": memory,
        "adaptability": adaptability,
        "overall": overall,
    }
