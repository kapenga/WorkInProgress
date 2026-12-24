"""Uncertainty-Aware Anti-Overfit Graph Neural Surrogate Ensemble for NM Labs Ever_Evo (v1).

Purpose:
  Predict multi-axis training outcomes `(P_stable, Q, Leg, Know, Swap, H1CF, H2CF, PreB)` AND
  epistemic uncertainty `sigma(g)` directly from an executable `EverEvoGraph` structure BEFORE
  spending H200 training time.

Core Anti-Overfit & Anti-Monoculture Design:
  1. Pure structural featurization on expanded primitive graphs (100% representation-invariant;
     never uses human labels, origins, or family tags as model inputs).
  2. Bidirectional edge-conditioned message-passing GNN (`GraphOutcomeNet`, ~45k params) with
     LayerNorm, dropout, weight decay, and canonical-hash-grouped early stopping.
  3. 5-member Deep Ensemble (`SurrogateEnsembleV1`) trained on distinct bootstraps with
     inverse-sqrt family reweighting so dominant families (e.g. GRU) cannot drown out aliens.
  4. Epistemic Active-Learning Selection (`select_surrogate_batch`) with a mandatory ~20%
     high-certainty balance & calibration-audit floor so the predictor can NEVER collapse
     architectural diversity or hide blind spots!
"""
from __future__ import annotations

from collections import defaultdict, deque
import math
import random
import sqlite3
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ever_evo.config import extract_hop2_cf_scores
from ever_evo.graph_ir import (
    EDGE_TYPES_V8,
    EXECUTABLE_PRIMITIVE_OPS_V1,
    INIT_MODES_V8,
    NODE_BOUNDS_V8,
    EverEvoGraph,
    expand_all_components,
    has_delayed_query_dependency,
)

# Fixed deterministic vocabularies for structural featurization (pure ASCII)
SURROGATE_OPS_V1: tuple[str, ...] = tuple(
    ["input", "output", "reg_read", "component"]
    + [op for op in EXECUTABLE_PRIMITIVE_OPS_V1 if op not in ("input", "output", "reg_read", "vreg_read")]
    + ["other"]
)
_OP_TO_IDX: dict[str, int] = {op: i for i, op in enumerate(SURROGATE_OPS_V1)}
_BND_TO_IDX: dict[str, int] = {b: i for i, b in enumerate(NODE_BOUNDS_V8)}
_INIT_TO_IDX: dict[str, int] = {im: i for i, im in enumerate(INIT_MODES_V8)}
_ETYPE_TO_IDX: dict[str, int] = {et: i for i, et in enumerate(EDGE_TYPES_V8)}

REG_TARGETS_V1: tuple[str, ...] = ("q", "leg", "know", "swap", "h1cf", "h2cf", "pre_b_norm")
NODE_FEAT_DIM_V1: int = len(SURROGATE_OPS_V1) + len(NODE_BOUNDS_V8) + len(INIT_MODES_V8) + 12
EDGE_FEAT_DIM_V1: int = len(EDGE_TYPES_V8) + 5
GLOB_FEAT_DIM_V1: int = 10


def classify_genome_family_v1(genome: dict[str, Any]) -> str:
    """Classify recurrent family purely for stratified balancing & per-family calibration reporting."""
    ops: set[str] = set()
    for nd in genome.get("nodes") or []:
        if nd.get("op") == "component":
            ops.add(str(nd.get("component_id") or ""))
        else:
            ops.add(str(nd.get("op") or ""))
    txt = " ".join(ops)
    if "gru" in txt:
        return "gru"
    if "hilbert_delta" in txt:
        return "hilbert_delta"
    if "gated_bilinear" in txt:
        return "evo8_gated_bilinear"
    if "d17194ce" in txt:
        return "evo8_d17194ce"
    return "alien_scratch"


def _bfs_dists(n_nodes: int, adj: dict[int, list[int]], starts: list[int]) -> list[float]:
    dist = [-1] * n_nodes
    q: deque[int] = deque()
    for s in starts:
        if 0 <= s < n_nodes and dist[s] < 0:
            dist[s] = 0
            q.append(s)
    while q:
        u = q.popleft()
        for v in adj.get(u, ()):
            if 0 <= v < n_nodes and dist[v] < 0:
                dist[v] = dist[u] + 1
                q.append(v)
    return [(float(d) / 10.0) if d >= 0 else 1.5 for d in dist]


def featurize_graph_for_surrogate(
    genome: dict[str, Any] | EverEvoGraph,
    *,
    params_override: int | None = None,
    state_override: int | None = None,
) -> dict[str, Any]:
    """Convert an `EverEvoGraph` (or dict) into pure structural tensors (expanded & representation-invariant)."""
    g_obj = genome if isinstance(genome, EverEvoGraph) else EverEvoGraph.from_dict(genome)
    exp = expand_all_components(g_obj)
    nodes = exp.nodes
    edges = exp.edges
    N = max(1, len(nodes))
    E = len(edges)

    fwd_adj: dict[int, list[int]] = defaultdict(list)
    rev_adj: dict[int, list[int]] = defaultdict(list)
    in_deg = [0] * N
    out_deg = [0] * N
    has_self = [0.0] * N
    max_out_dly = [0] * N
    reg_idxs: list[int] = []
    n_delayed_edges = 0
    max_delay = 0
    on_delayed_cycle = [0.0] * N

    for e in edges:
        if 0 <= e.src < N and 0 <= e.dst < N:
            fwd_adj[e.src].append(e.dst)
            rev_adj[e.dst].append(e.src)
            out_deg[e.src] += 1
            in_deg[e.dst] += 1
            if e.src == e.dst:
                has_self[e.src] = 1.0
            if e.delay > 0:
                n_delayed_edges += 1
                max_delay = max(max_delay, int(e.delay))
                max_out_dly[e.src] = max(max_out_dly[e.src], int(e.delay))
                on_delayed_cycle[e.src] = 1.0
                on_delayed_cycle[e.dst] = 1.0

    for i, nd in enumerate(nodes):
        if nd.op == "reg_read":
            reg_idxs.append(i)

    d_from_in = _bfs_dists(N, fwd_adj, [0])
    d_to_out = _bfs_dists(N, rev_adj, [N - 1])
    d_to_reg = _bfs_dists(N, rev_adj, reg_idxs) if reg_idxs else [1.5] * N
    d_from_reg = _bfs_dists(N, fwd_adj, reg_idxs) if reg_idxs else [1.5] * N

    x_nodes = np.zeros((N, NODE_FEAT_DIM_V1), dtype=np.float32)
    off_bnd = len(SURROGATE_OPS_V1)
    off_init = off_bnd + len(NODE_BOUNDS_V8)
    off_num = off_init + len(INIT_MODES_V8)

    for i, nd in enumerate(nodes):
        op_i = _OP_TO_IDX.get(str(nd.op), _OP_TO_IDX["other"])
        x_nodes[i, op_i] = 1.0
        b_i = _BND_TO_IDX.get(str(nd.bound), 0)
        x_nodes[i, off_bnd + b_i] = 1.0
        im_i = _INIT_TO_IDX.get(str(nd.init_mode), 0)
        x_nodes[i, off_init + im_i] = 1.0
        x_nodes[i, off_num + 0] = float(i) / float(max(1, N - 1))
        x_nodes[i, off_num + 1] = min(2.0, float(in_deg[i]) / 6.0)
        x_nodes[i, off_num + 2] = min(2.0, float(out_deg[i]) / 6.0)
        x_nodes[i, off_num + 3] = has_self[i]
        x_nodes[i, off_num + 4] = float(max_out_dly[i]) / 4.0
        x_nodes[i, off_num + 5] = 1.0 if nd.op == "reg_read" else 0.0
        x_nodes[i, off_num + 6] = d_from_in[i]
        x_nodes[i, off_num + 7] = d_to_out[i]
        x_nodes[i, off_num + 8] = d_to_reg[i]
        x_nodes[i, off_num + 9] = d_from_reg[i]
        x_nodes[i, off_num + 10] = on_delayed_cycle[i]
        x_nodes[i, off_num + 11] = min(2.0, float(nd.dim) / 128.0)

    e_src: list[int] = []
    e_dst: list[int] = []
    e_attr_list: list[list[float]] = []
    for e in edges:
        if 0 <= e.src < N and 0 <= e.dst < N:
            e_src.append(int(e.src))
            e_dst.append(int(e.dst))
            row = [0.0] * EDGE_FEAT_DIM_V1
            row[_ETYPE_TO_IDX.get(str(e.etype), 0)] = 1.0
            base_e = len(EDGE_TYPES_V8)
            row[base_e + 0] = float(e.delay) / 4.0
            row[base_e + 1] = 1.0 if e.delay > 0 else 0.0
            row[base_e + 2] = 1.0 if e.port == 0 else 0.0
            row[base_e + 3] = 1.0 if e.port == 1 else 0.0
            row[base_e + 4] = 1.0 if e.port >= 2 else 0.0
            e_attr_list.append(row)

    if not e_src:
        e_src = [0]
        e_dst = [min(1, N - 1)]
        e_attr_list = [[1.0] + [0.0] * (EDGE_FEAT_DIM_V1 - 1)]

    # Approximate parameter & state counts cleanly when overrides are not supplied
    if state_override is not None and int(state_override) > 0:
        st_f = int(state_override)
    else:
        st_f = sum(int(nodes[u].dim) * int(max_out_dly[u]) for u in range(N) if max_out_dly[u] > 0)
    if params_override is not None and int(params_override) > 0:
        n_params = int(params_override)
    else:
        # Fast structural parameter proxy (linear edges + reg_read adapters + embeddings)
        d0 = int(nodes[0].dim)
        n_lin_edges = sum(1 for e in edges if e.etype == "linear")
        n_params = d0 * 128 + n_lin_edges * (d0 * d0) + len(reg_idxs) * (d0 * d0 * 2) + N * d0 * 2

    has_del_q = 1.0 if has_delayed_query_dependency(exp) else 0.0
    reg_mask = np.zeros((N,), dtype=np.float32)
    for ri in reg_idxs:
        reg_mask[ri] = 1.0

    g_feat = np.array([
        math.log1p(max(0, n_params)) / 15.0,
        math.log1p(max(0, st_f)) / 10.0,
        float(N) / 48.0,
        float(E) / 96.0,
        float(n_delayed_edges) / 16.0,
        float(len(reg_idxs)) / 4.0,
        float(max_delay) / 4.0,
        has_del_q,
        1.0 if g_obj.is_access_disabled_control else 0.0,
        float(nodes[0].dim) / 128.0,
    ], dtype=np.float32)

    return {
        "x_nodes": x_nodes,
        "e_src": np.array(e_src, dtype=np.int64),
        "e_dst": np.array(e_dst, dtype=np.int64),
        "e_attr": np.array(e_attr_list, dtype=np.float32),
        "reg_mask": reg_mask,
        "exit_idx": int(N - 1),
        "g_feat": g_feat,
        "canonical_hash": g_obj.canonical_hash,
        "family": classify_genome_family_v1(g_obj.to_dict()),
        "n_nodes": int(N),
        "n_params_est": int(n_params),
        "state_floats_est": int(st_f),
    }


def _collate_graph_batch(feats: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    """Pack variable-size computation graphs into one disjoint batched graph for vectorized GPU/CPU GNN forward!"""
    x_list: list[np.ndarray] = []
    src_list: list[np.ndarray] = []
    dst_list: list[np.ndarray] = []
    ea_list: list[np.ndarray] = []
    g_idx_list: list[np.ndarray] = []
    reg_m_list: list[np.ndarray] = []
    exit_idxs: list[int] = []
    gf_list: list[np.ndarray] = []

    node_off = 0
    for gi, f in enumerate(feats):
        n = int(f["x_nodes"].shape[0])
        x_list.append(f["x_nodes"])
        src_list.append(f["e_src"] + node_off)
        dst_list.append(f["e_dst"] + node_off)
        ea_list.append(f["e_attr"])
        g_idx_list.append(np.full((n,), gi, dtype=np.int64))
        reg_m_list.append(f["reg_mask"])
        exit_idxs.append(node_off + int(f["exit_idx"]))
        gf_list.append(f["g_feat"])
        node_off += n

    return {
        "x": torch.from_numpy(np.concatenate(x_list, axis=0)).to(device),
        "src": torch.from_numpy(np.concatenate(src_list, axis=0)).to(device),
        "dst": torch.from_numpy(np.concatenate(dst_list, axis=0)).to(device),
        "e_attr": torch.from_numpy(np.concatenate(ea_list, axis=0)).to(device),
        "g_idx": torch.from_numpy(np.concatenate(g_idx_list, axis=0)).to(device),
        "reg_mask": torch.from_numpy(np.concatenate(reg_m_list, axis=0)).to(device),
        "exit_idx": torch.tensor(exit_idxs, dtype=torch.long, device=device),
        "g_feat": torch.from_numpy(np.stack(gf_list, axis=0)).to(device),
        "num_graphs": torch.tensor(len(feats), dtype=torch.long, device=device),
    }


class _BiDirEdgeMPLayer(nn.Module):
    """Bidirectional edge-conditioned residual message-passing block with LayerNorm & Dropout."""

    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float = 0.15):
        super().__init__()
        self.msg_fwd = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.msg_rev = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.upd = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, e_attr: torch.Tensor) -> torch.Tensor:
        N, D = h.shape
        mf = self.msg_fwd(torch.cat((h[src], h[dst], e_attr), dim=-1))
        mr = self.msg_rev(torch.cat((h[dst], h[src], e_attr), dim=-1))

        agg_f = torch.zeros((N, D), device=h.device, dtype=h.dtype)
        agg_r = torch.zeros((N, D), device=h.device, dtype=h.dtype)
        deg_f = torch.zeros((N, 1), device=h.device, dtype=h.dtype)
        deg_r = torch.zeros((N, 1), device=h.device, dtype=h.dtype)
        ones = torch.ones((src.shape[0], 1), device=h.device, dtype=h.dtype)

        agg_f.index_add_(0, dst, mf)
        deg_f.index_add_(0, dst, ones)
        agg_r.index_add_(0, src, mr)
        deg_r.index_add_(0, src, ones)

        agg_f = agg_f / deg_f.clamp_min(1.0)
        agg_r = agg_r / deg_r.clamp_min(1.0)
        return self.norm(h + self.upd(torch.cat((h, agg_f, agg_r), dim=-1)))


class GraphOutcomeNet(nn.Module):
    """Lightweight (~45k-param) bidirectional GNN predicting stability + 7 continuous metrics."""

    def __init__(self, hidden_dim: int = 48, n_layers: int = 3, dropout: float = 0.15):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.node_in = nn.Sequential(
            nn.Linear(NODE_FEAT_DIM_V1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList([
            _BiDirEdgeMPLayer(hidden_dim, EDGE_FEAT_DIM_V1, dropout=dropout)
            for _ in range(max(1, int(n_layers)))
        ])
        self.attn_gate = nn.Linear(hidden_dim, 1)
        readout_dim = hidden_dim * 4 + GLOB_FEAT_DIM_V1
        self.head = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
        )
        self.stable_head = nn.Linear(hidden_dim, 1)
        self.reg_head = nn.Linear(hidden_dim, len(REG_TARGETS_V1))

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.node_in(batch["x"])
        src, dst, ea = batch["src"], batch["dst"], batch["e_attr"]
        for lyr in self.layers:
            h = lyr(h, src, dst, ea)

        G = int(batch["num_graphs"].item())
        g_idx = batch["g_idx"]
        D = h.shape[-1]

        # 1) Mean pool
        sum_p = torch.zeros((G, D), device=h.device, dtype=h.dtype)
        cnt_p = torch.zeros((G, 1), device=h.device, dtype=h.dtype)
        sum_p.index_add_(0, g_idx, h)
        cnt_p.index_add_(0, g_idx, torch.ones((h.shape[0], 1), device=h.device, dtype=h.dtype))
        mean_p = sum_p / cnt_p.clamp_min(1.0)

        # 2) Attention-weighted pool
        w_att = torch.sigmoid(self.attn_gate(h))
        att_num = torch.zeros((G, D), device=h.device, dtype=h.dtype)
        att_den = torch.zeros((G, 1), device=h.device, dtype=h.dtype)
        att_num.index_add_(0, g_idx, h * w_att)
        att_den.index_add_(0, g_idx, w_att)
        att_p = att_num / att_den.clamp_min(1e-4)

        # 3) Explicit register-node readout pool
        rm = batch["reg_mask"].unsqueeze(-1)
        reg_num = torch.zeros((G, D), device=h.device, dtype=h.dtype)
        reg_den = torch.zeros((G, 1), device=h.device, dtype=h.dtype)
        reg_num.index_add_(0, g_idx, h * rm)
        reg_den.index_add_(0, g_idx, rm)
        reg_p = reg_num / reg_den.clamp_min(1.0)

        # 4) Explicit exit-node readout
        exit_p = h[batch["exit_idx"]]

        z = self.head(torch.cat((mean_p, att_p, reg_p, exit_p, batch["g_feat"]), dim=-1))
        stable_logit = self.stable_head(z).squeeze(-1)
        reg_pred = torch.sigmoid(self.reg_head(z))  # All 7 targets live cleanly in [0, 1]!
        return stable_logit, reg_pred, z


class SurrogateEnsembleV1:
    """5-member anti-overfit Deep Ensemble GNN predicting outcomes + epistemic uncertainty `sigma(g)`."""

    def __init__(
        self,
        *,
        n_members: int = 5,
        hidden_dim: int = 48,
        n_layers: int = 3,
        dropout: float = 0.15,
        device_str: str = "cpu",
        seed: int = 2026,
    ):
        self.n_members = max(2, int(n_members))
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        self.dropout = float(dropout)
        self.device = torch.device(device_str)
        self.seed = int(seed)
        self.models: list[GraphOutcomeNet] = []
        self.train_embeddings: np.ndarray | None = None
        self.train_summary: dict[str, Any] = {}

    def fit(
        self,
        records: list[dict[str, Any]],
        *,
        epochs: int = 45,
        batch_size: int = 64,
        lr: float = 2e-3,
        weight_decay: float = 1e-2,
        val_frac: float = 0.15,
    ) -> dict[str, Any]:
        """Train M ensemble members on inverse-sqrt family-reweighted bootstraps with early stopping!"""
        t0 = time.monotonic()
        if len(records) < 10:
            raise ValueError(f"Need at least 10 records to train SurrogateEnsembleV1 (got {len(records)})")

        # Group by canonical_hash so seed 1 & seed 2 of the same graph NEVER leak between train & val!
        by_h: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            by_h[str(r["canonical_hash"])].append(r)
        uniq_hashes = list(by_h.keys())

        # Compute inverse-sqrt family weights (anti-GRU-overfitting!)
        fam_counts: dict[str, int] = defaultdict(int)
        for r in records:
            fam_counts[str(r["family"])] += 1
        mean_cnt = float(len(records)) / max(1.0, float(len(fam_counts)))
        fam_weight = {
            fam: float(min(2.5, max(0.5, math.sqrt(mean_cnt / max(1.0, float(cnt))))))
            for fam, cnt in fam_counts.items()
        }

        self.models = []
        member_val_losses: list[float] = []
        member_train_losses: list[float] = []

        for m_idx in range(self.n_members):
            rng = random.Random(self.seed + m_idx * 1009)
            torch.manual_seed(self.seed + m_idx * 1009)
            shuffled_h = list(uniq_hashes)
            rng.shuffle(shuffled_h)
            n_val_h = max(2, int(round(len(shuffled_h) * float(val_frac))))
            val_h = set(shuffled_h[:n_val_h])
            tr_h = shuffled_h[n_val_h:]
            # Bootstrap sample training hashes for genuine epistemic diversity across ensemble members
            boot_h = [rng.choice(tr_h) for _ in range(len(tr_h))]

            tr_recs = [r for h in boot_h for r in by_h[h]]
            val_recs = [r for h in val_h for r in by_h[h]]

            model = GraphOutcomeNet(
                hidden_dim=self.hidden_dim, n_layers=self.n_layers, dropout=self.dropout,
            ).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

            best_val = float("inf")
            best_sd: dict[str, torch.Tensor] | None = None
            last_tr_loss = 0.0
            patience = 8
            no_imp = 0

            for ep in range(max(5, int(epochs))):
                model.train()
                rng.shuffle(tr_recs)
                ep_loss = 0.0
                n_b = 0
                for start in range(0, len(tr_recs), max(8, int(batch_size))):
                    chunk = tr_recs[start : start + batch_size]
                    if len(chunk) < 2:
                        continue
                    bat = _collate_graph_batch([c["feat"] for c in chunk], self.device)
                    y_st = torch.tensor([1.0 if c["stable"] else 0.0 for c in chunk], dtype=torch.float32, device=self.device)
                    y_reg = torch.tensor([c["targets"] for c in chunk], dtype=torch.float32, device=self.device)
                    y_msk = torch.tensor([c["target_mask"] for c in chunk], dtype=torch.float32, device=self.device)
                    w_row = torch.tensor([fam_weight[c["family"]] for c in chunk], dtype=torch.float32, device=self.device)

                    opt.zero_grad(set_to_none=True)
                    st_logit, reg_pred, _ = model(bat)
                    bce = F.binary_cross_entropy_with_logits(st_logit, y_st, reduction="none")
                    loss_st = (bce * w_row).mean()

                    # Regression loss strictly on stable rows & valid target masks (emphasize Q, Swap, H2CF!)
                    axis_w = torch.tensor([2.0, 1.0, 1.0, 1.5, 1.2, 1.8, 0.8], dtype=torch.float32, device=self.device)
                    reg_err = F.smooth_l1_loss(reg_pred, y_reg, reduction="none", beta=0.05) * axis_w
                    eff_m = y_msk * y_st.unsqueeze(-1) * w_row.unsqueeze(-1)
                    loss_reg = (reg_err * eff_m).sum() / eff_m.sum().clamp_min(1.0)
                    loss = 0.35 * loss_st + 4.0 * loss_reg
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    ep_loss += float(loss.item())
                    n_b += 1
                last_tr_loss = ep_loss / max(1, n_b)

                # Held-out validation loss (grouped by canonical_hash!)
                model.eval()
                with torch.no_grad():
                    v_bat = _collate_graph_batch([c["feat"] for c in val_recs], self.device)
                    vy_st = torch.tensor([1.0 if c["stable"] else 0.0 for c in val_recs], dtype=torch.float32, device=self.device)
                    vy_reg = torch.tensor([c["targets"] for c in val_recs], dtype=torch.float32, device=self.device)
                    vy_msk = torch.tensor([c["target_mask"] for c in val_recs], dtype=torch.float32, device=self.device)
                    vst_l, vreg_p, _ = model(v_bat)
                    v_bce = F.binary_cross_entropy_with_logits(vst_l, vy_st).item()
                    axis_w = torch.tensor([2.0, 1.0, 1.0, 1.5, 1.2, 1.8, 0.8], dtype=torch.float32, device=self.device)
                    v_em = vy_msk * vy_st.unsqueeze(-1)
                    v_reg = ((F.smooth_l1_loss(vreg_p, vy_reg, reduction="none", beta=0.05) * axis_w) * v_em).sum() / v_em.sum().clamp_min(1.0)
                    v_tot = 0.35 * float(v_bce) + 4.0 * float(v_reg.item())

                if v_tot < best_val - 1e-5:
                    best_val = v_tot
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= patience:
                        break

            if best_sd is not None:
                model.load_state_dict({k: v.to(self.device) for k, v in best_sd.items()})
            model.eval()
            self.models.append(model)
            member_val_losses.append(round(best_val, 5))
            member_train_losses.append(round(last_tr_loss, 5))

        # Store normalized ensemble mean embeddings of training graphs for novelty-distance bonus!
        self.train_embeddings = self._compute_mean_embeddings([r["feat"] for r in records])
        self.train_summary = {
            "n_records": len(records),
            "n_unique_hashes": len(uniq_hashes),
            "n_members": len(self.models),
            "family_counts": dict(fam_counts),
            "family_weights": {k: round(v, 3) for k, v in fam_weight.items()},
            "member_train_losses": member_train_losses,
            "member_val_losses": member_val_losses,
            "fit_seconds": round(time.monotonic() - t0, 3),
        }
        return self.train_summary

    @torch.no_grad()
    def _compute_mean_embeddings(self, feats: list[dict[str, Any]], batch_size: int = 128) -> np.ndarray:
        embs_all: list[np.ndarray] = []
        for s in range(0, len(feats), batch_size):
            bat = _collate_graph_batch(feats[s : s + batch_size], self.device)
            zs = []
            for m in self.models:
                _, _, z = m(bat)
                zs.append(F.normalize(z, dim=-1).cpu().numpy())
            embs_all.append(np.mean(np.stack(zs, axis=0), axis=0))
        arr = np.concatenate(embs_all, axis=0)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr / np.maximum(norms, 1e-6)

    @torch.no_grad()
    def predict(self, feats: list[dict[str, Any]], batch_size: int = 128) -> list[dict[str, Any]]:
        """Predict per-graph mean outcomes `mu`, ensemble epistemic disagreement `sigma`, and novelty distance!"""
        if not self.models:
            raise RuntimeError("SurrogateEnsembleV1 must be fit() before predict()")
        if not feats:
            return []

        st_probs_all: list[np.ndarray] = []
        reg_preds_all: list[np.ndarray] = []
        emb_all: list[np.ndarray] = []

        for s in range(0, len(feats), batch_size):
            bat = _collate_graph_batch(feats[s : s + batch_size], self.device)
            st_m, reg_m, z_m = [], [], []
            for m in self.models:
                stl, rp, z = m(bat)
                st_m.append(torch.sigmoid(stl).cpu().numpy())
                reg_m.append(rp.cpu().numpy())
                z_m.append(F.normalize(z, dim=-1).cpu().numpy())
            st_probs_all.append(np.stack(st_m, axis=0))     # [M, B]
            reg_preds_all.append(np.stack(reg_m, axis=0))   # [M, B, 7]
            z_mean = np.mean(np.stack(z_m, axis=0), axis=0)
            z_mean = z_mean / np.maximum(np.linalg.norm(z_mean, axis=-1, keepdims=True), 1e-6)
            emb_all.append(z_mean)

        st_arr = np.concatenate(st_probs_all, axis=1)       # [M, N]
        reg_arr = np.concatenate(reg_preds_all, axis=1)     # [M, N, 7]
        emb_arr = np.concatenate(emb_all, axis=0)           # [N, D]

        # Cosine distance to nearest training architecture in learned GNN embedding space (OOD detector!)
        if self.train_embeddings is not None and len(self.train_embeddings) > 0:
            sims = emb_arr @ self.train_embeddings.T        # [N, N_tr]
            max_sim = np.max(sims, axis=1)
            ood_dist = np.clip(1.0 - max_sim, 0.0, 2.0)
        else:
            ood_dist = np.zeros((len(feats),), dtype=np.float32)

        st_mu = np.mean(st_arr, axis=0)
        st_sd = np.std(st_arr, axis=0)
        reg_mu = np.mean(reg_arr, axis=0)                   # [N, 7]
        reg_sd = np.std(reg_arr, axis=0)                    # [N, 7]

        out: list[dict[str, Any]] = []
        for i in range(len(feats)):
            mu_d = {k: float(reg_mu[i, j]) for j, k in enumerate(REG_TARGETS_V1)}
            sd_d = {k: float(reg_sd[i, j]) for j, k in enumerate(REG_TARGETS_V1)}
            # Combined epistemic uncertainty: ensemble disagreement on key axes + stability std + OOD novelty
            epistemic_unc = float(
                0.35 * sd_d["q"]
                + 0.30 * sd_d["h2cf"]
                + 0.20 * sd_d["swap"]
                + 0.15 * float(st_sd[i])
                + 0.08 * float(ood_dist[i])
            )
            # Multi-axis optimistic potential (UCB across Q, 2-hop, Swap, selective-skip!)
            skip_pot = max(0.0, 1.0 - mu_d["pre_b_norm"]) * (1.0 if mu_d["swap"] >= 0.45 else 0.3)
            multi_axis_ucb = float(max(
                (mu_d["q"] + 0.5 * sd_d["q"]) / 0.45,
                (mu_d["h2cf"] + 0.5 * sd_d["h2cf"]) / 0.75,
                (mu_d["swap"] + 0.5 * sd_d["swap"]) / 0.95,
                0.75 * skip_pot + 0.35 * mu_d["q"] / 0.45,
            ) * (0.25 + 0.75 * float(st_mu[i])))
            out.append({
                "canonical_hash": feats[i]["canonical_hash"],
                "family": feats[i]["family"],
                "p_stable_mu": round(float(st_mu[i]), 5),
                "p_stable_sd": round(float(st_sd[i]), 5),
                "mu": {k: round(v, 5) for k, v in mu_d.items()},
                "sigma": {k: round(v, 5) for k, v in sd_d.items()},
                "ood_distance": round(float(ood_dist[i]), 5),
                "uncertainty_score": round(epistemic_unc, 5),
                "multi_axis_ucb": round(multi_axis_ucb, 5),
            })
        return out


def select_surrogate_batch(
    predictions: list[dict[str, Any]],
    *,
    k_select: int,
    uncertain_frac: float = 0.45,
    ucb_frac: float = 0.35,
    high_certainty_balance_frac: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    """Select `k_select` candidates from a larger pool using Wybren's Uncertainty + 20% Certainty-Balance Rule!

    Allocation:
      - ~45% High-Uncertainty (`uncertainty_score`): whenever the ensemble is UNSURE -> ALWAYS TEST!
      - ~35% Multi-Axis Predicted Frontier (`multi_axis_ucb`): strong predicted Q / H2CF / Swap / Skip!
      - ~20% Mandatory High-Certainty Balance & Calibration Audit Floor (`high_certainty_balance_frac`):
          * Half stratified across non-dominant families with high certainty (anti-monoculture balance!),
          * Half randomly sampled from confident-skip candidates (live calibration audit to catch blind spots!).
    """
    n_tot = len(predictions)
    k = max(0, min(int(k_select), n_tot))
    if k == 0:
        return {"selected_indices": [], "skipped_indices": list(range(n_tot)), "buckets": {}}

    rng = random.Random(int(seed))
    k_bal = max(1, int(round(k * float(high_certainty_balance_frac)))) if k >= 5 else 0
    k_unc = max(1, int(round(k * float(uncertain_frac)))) if k >= 2 else k
    k_ucb = max(0, k - k_unc - k_bal)

    chosen: list[int] = []
    chosen_set: set[int] = set()
    buckets: dict[str, list[int]] = {
        "uncertain_explorer": [],
        "multi_axis_ucb": [],
        "high_certainty_balance": [],
        "high_certainty_skip_audit": [],
    }

    # 1) High-uncertainty explorers (unsure -> test!)
    for idx in sorted(range(n_tot), key=lambda i: predictions[i]["uncertainty_score"], reverse=True):
        if len(buckets["uncertain_explorer"]) >= k_unc:
            break
        if idx not in chosen_set:
            chosen.append(idx)
            chosen_set.add(idx)
            buckets["uncertain_explorer"].append(idx)

    # 2) Multi-axis optimistic winners (sure it's strong on ANY axis -> test!)
    for idx in sorted(range(n_tot), key=lambda i: predictions[i]["multi_axis_ucb"], reverse=True):
        if len(buckets["multi_axis_ucb"]) >= k_ucb:
            break
        if idx not in chosen_set:
            chosen.append(idx)
            chosen_set.add(idx)
            buckets["multi_axis_ucb"].append(idx)

    # 3) Mandatory ~20% High-Certainty Balance + Calibration Audit Floor!
    rem = [i for i in range(n_tot) if i not in chosen_set]
    rem_by_cert = sorted(rem, key=lambda i: predictions[i]["uncertainty_score"])  # Lowest sigma = highest certainty!
    k_fam_bal = k_bal // 2
    k_audit = k_bal - k_fam_bal

    # 3a) Family-balanced confident candidates (prevents surrogate scaling toward a single family!)
    by_fam: dict[str, list[int]] = defaultdict(list)
    for idx in rem_by_cert:
        by_fam[str(predictions[idx].get("family", "other"))].append(idx)
    fam_keys = sorted(by_fam.keys(), key=lambda fk: len(by_fam[fk]))  # Underrepresented families first!
    f_ptr = 0
    while len(buckets["high_certainty_balance"]) < k_fam_bal and fam_keys:
        fk = fam_keys[f_ptr % len(fam_keys)]
        pool_f = [i for i in by_fam[fk] if i not in chosen_set]
        if pool_f:
            # Pick highest-UCB among the confident half of this family
            pick = max(pool_f[: max(1, len(pool_f) // 2)], key=lambda i: predictions[i]["multi_axis_ucb"])
            chosen.append(pick)
            chosen_set.add(pick)
            buckets["high_certainty_balance"].append(pick)
        else:
            fam_keys.remove(fk)
            continue
        f_ptr += 1

    # 3b) Pure random calibration audit from the confident-skip remainder!
    rem_audit = [i for i in rem_by_cert if i not in chosen_set]
    rng.shuffle(rem_audit)
    for idx in rem_audit[:k_audit]:
        chosen.append(idx)
        chosen_set.add(idx)
        buckets["high_certainty_skip_audit"].append(idx)

    # Fill any tiny rounding remainder if needed
    for idx in rem:
        if len(chosen) >= k:
            break
        if idx not in chosen_set:
            chosen.append(idx)
            chosen_set.add(idx)
            buckets["high_certainty_skip_audit"].append(idx)

    skipped = [i for i in range(n_tot) if i not in chosen_set]
    return {
        "selected_indices": chosen,
        "skipped_indices": skipped,
        "buckets": buckets,
        "selected_frac": round(len(chosen) / max(1, n_tot), 4),
        "skipped_frac": round(len(skipped) / max(1, n_tot), 4),
    }


def load_ever_evo_r2_dataset_from_sqlite(
    db_path: str | Any,
    *,
    dim: int | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Read-only load of unique chronological R2 architectures (+ Vault hashes) from an Ever_Evo SQLite DB."""
    import json
    from pathlib import Path

    con = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT exp_id, arch_id, canonical_hash, seed, stable, gen, origin, genome_json, metrics_json, cost_json, created_utc "
            "FROM experiments WHERE source_version='ever_evo' AND rung=2 AND is_fixture=0 AND is_sealed_holdout=0 "
            "AND quarantined=0 ORDER BY created_utc ASC, exp_id ASC"
        ).fetchall()
        try:
            vault_hashes = {
                str(r["canonical_hash"])
                for r in con.execute("SELECT canonical_hash FROM mechanism_vault").fetchall()
            }
        except sqlite3.OperationalError:
            vault_hashes = set()
    finally:
        con.close()

    by_h: dict[str, list[dict[str, Any]]] = defaultdict(list)
    first_seen_order: list[str] = []
    for r in rows:
        g = json.loads(r["genome_json"] or "{}")
        if not g.get("nodes"):
            continue
        if dim is not None and int(g["nodes"][0].get("dim", 0) or 0) != int(dim):
            continue
        ch = str(r["canonical_hash"])
        if ch not in by_h:
            first_seen_order.append(ch)
        by_h[ch].append({
            "exp_id": str(r["exp_id"]),
            "canonical_hash": ch,
            "seed": int(r["seed"]),
            "stable": bool(r["stable"]),
            "gen": int(r["gen"] or 0),
            "origin": str(r["origin"] or ""),
            "genome": g,
            "metrics": json.loads(r["metrics_json"] or "{}"),
            "cost": json.loads(r["cost_json"] or "{}"),
            "created_utc": str(r["created_utc"] or ""),
        })

    records: list[dict[str, Any]] = []
    for ch in first_seen_order:
        grp = by_h[ch]
        st_rows = [x for x in grp if x["stable"]]
        is_stable = len(st_rows) > 0 and len(st_rows) == len(grp)
        rep = st_rows[0] if st_rows else grp[0]
        c0 = rep["cost"] or {}
        try:
            feat = featurize_graph_for_surrogate(
                rep["genome"],
                params_override=int(c0.get("parameters", 0) or 0) or None,
                state_override=int(c0.get("total_state_floats", 0) or 0) or None,
            )
        except Exception:
            continue

        if is_stable:
            qs = [float(x["metrics"].get("quality_q", 0.0) or 0.0) for x in st_rows]
            legs = [float(x["metrics"].get("evo8_legacy_overall", 0.0) or 0.0) for x in st_rows]
            knows = [float(x["metrics"].get("knowledge_mean", 0.0) or 0.0) for x in st_rows]
            sws = [float((x["metrics"].get("world_swap_probe") or {}).get("both_correct_frac", 0.0) or 0.0) for x in st_rows]
            h1s, h2s = [], []
            for x in st_rows:
                ex_h = extract_hop2_cf_scores(x["metrics"].get("hop2_cf_probe"))
                if ex_h["valid"] and ex_h["hop1_cf_both"] is not None:
                    h1s.append(float(ex_h["hop1_cf_both"]))
                if ex_h["valid"] and ex_h["hop2_cf_both"] is not None:
                    h2s.append(float(ex_h["hop2_cf_both"]))
            pre_bs = [
                float((x["metrics"].get("reg_telemetry") or {}).get("pre_answer_bytes_per_pos")
                      or (x["metrics"].get("reg_telemetry") or {}).get("bytes_read_per_tok", 8832.0) or 8832.0)
                for x in st_rows
            ]
            t_vec = [
                float(np.clip(np.mean(qs), 0.0, 1.0)),
                float(np.clip(np.mean(legs), 0.0, 1.0)),
                float(np.clip(np.mean(knows), 0.0, 1.0)),
                float(np.clip(np.mean(sws), 0.0, 1.0)),
                float(np.clip(np.mean(h1s) if h1s else 0.0, 0.0, 1.0)),
                float(np.clip(np.mean(h2s) if h2s else 0.0, 0.0, 1.0)),
                float(np.clip(np.mean(pre_bs) / 9000.0, 0.0, 1.0)),
            ]
            t_msk = [1.0, 1.0, 1.0, 1.0, 1.0 if h1s else 0.0, 1.0 if h2s else 0.0, 1.0]
        else:
            t_vec = [0.0] * len(REG_TARGETS_V1)
            t_msk = [0.0] * len(REG_TARGETS_V1)

        records.append({
            "canonical_hash": ch,
            "exp_id": rep["exp_id"],
            "gen": min(x["gen"] for x in grp),
            "n_seeds": len({x["seed"] for x in st_rows}),
            "stable": is_stable,
            "family": feat["family"],
            "is_vault": ch in vault_hashes,
            "feat": feat,
            "targets": t_vec,
            "target_mask": t_msk,
        })
    return records, vault_hashes
