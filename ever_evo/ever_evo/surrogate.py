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


# ---------------------------------------------------------------------------
# Ever_Evo v9.9 Surrogate Engine v2 (M7):
#   Heterogeneous DeepGatedGNN-R0MT + DAG-Graphormer-R0MT Ensemble
#   with Dual Epistemic+Aleatoric Uncertainty, q85 Pinball Quantile,
#   P(grok_h2) Classifier, Blowup-Safe Selection & Live A/B Control Arm!
# ---------------------------------------------------------------------------
GATE_MODES_V2: tuple[str, ...] = ("vector", "scalar", "none")
GATE_SOURCES_V2: tuple[str, ...] = ("input", "state", "both", "none")
QIV_MODES_V2: tuple[str, ...] = ("none", "zero", "shuffle")

_GM_TO_IDX_V2 = {k: i for i, k in enumerate(GATE_MODES_V2)}
_GS_TO_IDX_V2 = {k: i for i, k in enumerate(GATE_SOURCES_V2)}
_QIV_TO_IDX_V2 = {k: i for i, k in enumerate(QIV_MODES_V2)}

NODE_FEAT_DIM_V2 = (
    len(SURROGATE_OPS_V1)
    + len(NODE_BOUNDS_V8)
    + len(INIT_MODES_V8)
    + len(GATE_MODES_V2)
    + len(GATE_SOURCES_V2)
    + len(QIV_MODES_V2)
    + 18
)
EDGE_FEAT_DIM_V2 = len(EDGE_TYPES_V8) + 7
GLOBAL_FEAT_DIM_V2 = 24
MOTIF_HASH_DIM_V2 = 96


def _all_pairs_bfs_v2(n: int, adj: dict[int, list[int]], max_d: int = 8) -> np.ndarray:
    mat = np.full((n, n), max_d + 1, dtype=np.int64)
    for s in range(n):
        mat[s, s] = 0
        q: deque[int] = deque([s])
        while q:
            u = q.popleft()
            du = int(mat[s, u])
            if du >= max_d:
                continue
            for v in adj.get(u, ()):
                if 0 <= v < n and mat[s, v] > du + 1:
                    mat[s, v] = du + 1
                    q.append(v)
    return mat


def _stable_motif_bucket(key: str, mod: int = MOTIF_HASH_DIM_V2) -> int:
    h = 2166136261
    for ch in key:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return int(h % mod)


def featurize_graph_for_surrogate_v2(
    genome: dict[str, Any] | EverEvoGraph,
    *,
    params_override: int | None = None,
    state_override: int | None = None,
) -> dict[str, Any]:
    """Rich representation-invariant v2 structural featurizer (supports both DeepGatedGNN & DAG-Graphormer)."""
    g_obj = genome if isinstance(genome, EverEvoGraph) else EverEvoGraph.from_dict(genome)
    exp = expand_all_components(g_obj)
    nodes = exp.nodes
    edges = exp.edges
    N = max(1, len(nodes))
    E = len(edges)

    fwd_all: dict[int, list[int]] = defaultdict(list)
    fwd_d0: dict[int, list[int]] = defaultdict(list)
    in_deg = [0] * N
    out_deg = [0] * N
    in_dly = [0] * N
    out_dly = [0] * N
    has_self = [0.0] * N
    max_out_dly = [0] * N
    reg_idxs = [i for i, nd in enumerate(nodes) if nd.op == "reg_read"]

    n_dly_e = 0
    max_dly = 0
    n_self_e = 0
    for e in edges:
        if 0 <= e.src < N and 0 <= e.dst < N:
            fwd_all[e.src].append(e.dst)
            out_deg[e.src] += 1
            in_deg[e.dst] += 1
            if e.src == e.dst:
                has_self[e.src] = 1.0
                n_self_e += 1
            if e.delay > 0:
                n_dly_e += 1
                max_dly = max(max_dly, int(e.delay))
                max_out_dly[e.src] = max(max_out_dly[e.src], int(e.delay))
                out_dly[e.src] += 1
                in_dly[e.dst] += 1
            else:
                fwd_d0[e.src].append(e.dst)

    spd_fwd = _all_pairs_bfs_v2(N, fwd_all, max_d=8)
    spd_d0 = _all_pairs_bfs_v2(N, fwd_d0, max_d=8)

    d_from_in = np.where(spd_fwd[0] <= 8, spd_fwd[0] / 8.0, 1.5)
    d_to_out = np.where(spd_fwd[:, N - 1] <= 8, spd_fwd[:, N - 1] / 8.0, 1.5)
    if reg_idxs:
        d_to_reg = np.min(np.where(spd_fwd[:, reg_idxs] <= 8, spd_fwd[:, reg_idxs] / 8.0, 1.5), axis=1)
        d_from_reg = np.min(np.where(spd_fwd[reg_idxs, :] <= 8, spd_fwd[reg_idxs, :] / 8.0, 1.5), axis=0)
        d0_to_reg = np.min(np.where(spd_d0[:, reg_idxs] <= 8, spd_d0[:, reg_idxs] / 8.0, 1.5), axis=1)
    else:
        d_to_reg = np.full((N,), 1.5)
        d_from_reg = np.full((N,), 1.5)
        d0_to_reg = np.full((N,), 1.5)

    on_cycle = np.zeros((N,), dtype=np.float32)
    on_reg_cycle = np.zeros((N,), dtype=np.float32)
    for u in range(N):
        for v in range(N):
            if spd_fwd[u, v] <= 8 and spd_fwd[v, u] <= 8 and (u != v or has_self[u] > 0.5):
                on_cycle[u] = 1.0
                if reg_idxs and any(spd_fwd[u, ri] <= 8 and spd_fwd[ri, u] <= 8 for ri in reg_idxs):
                    on_reg_cycle[u] = 1.0
                break

    x_nodes = np.zeros((N, NODE_FEAT_DIM_V2), dtype=np.float32)
    o_bnd = len(SURROGATE_OPS_V1)
    o_init = o_bnd + len(NODE_BOUNDS_V8)
    o_gm = o_init + len(INIT_MODES_V8)
    o_gs = o_gm + len(GATE_MODES_V2)
    o_qiv = o_gs + len(GATE_SOURCES_V2)
    o_num = o_qiv + len(QIV_MODES_V2)

    op_hist = np.zeros((len(SURROGATE_OPS_V1),), dtype=np.float32)
    bnd_hist = np.zeros((len(NODE_BOUNDS_V8),), dtype=np.float32)
    n_unbounded = 0
    for i, nd in enumerate(nodes):
        oi = _OP_TO_IDX.get(str(nd.op), _OP_TO_IDX["other"])
        bi = _BND_TO_IDX.get(str(nd.bound), 0)
        ii = _INIT_TO_IDX.get(str(nd.init_mode), 0)
        gmi = _GM_TO_IDX_V2.get(str(getattr(nd, "gate_mode", "none")), 2)
        gsi = _GS_TO_IDX_V2.get(str(getattr(nd, "gate_source", "none")), 3)
        qi = _QIV_TO_IDX_V2.get(str(getattr(nd, "query_state_intervention", "none")), 0)
        x_nodes[i, oi] = 1.0
        x_nodes[i, o_bnd + bi] = 1.0
        x_nodes[i, o_init + ii] = 1.0
        x_nodes[i, o_gm + gmi] = 1.0
        x_nodes[i, o_gs + gsi] = 1.0
        x_nodes[i, o_qiv + qi] = 1.0
        op_hist[oi] += 1.0
        bnd_hist[bi] += 1.0
        if str(nd.bound) == "none":
            n_unbounded += 1

        x_nodes[i, o_num + 0] = float(i) / float(max(1, N - 1))
        x_nodes[i, o_num + 1] = min(2.0, float(in_deg[i]) / 6.0)
        x_nodes[i, o_num + 2] = min(2.0, float(out_deg[i]) / 6.0)
        x_nodes[i, o_num + 3] = min(2.0, float(in_dly[i]) / 4.0)
        x_nodes[i, o_num + 4] = min(2.0, float(out_dly[i]) / 4.0)
        x_nodes[i, o_num + 5] = has_self[i]
        x_nodes[i, o_num + 6] = float(max_out_dly[i]) / 4.0
        x_nodes[i, o_num + 7] = 1.0 if nd.op == "reg_read" else 0.0
        x_nodes[i, o_num + 8] = float(d_from_in[i])
        x_nodes[i, o_num + 9] = float(d_to_out[i])
        x_nodes[i, o_num + 10] = float(d_to_reg[i])
        x_nodes[i, o_num + 11] = float(d_from_reg[i])
        x_nodes[i, o_num + 12] = float(d0_to_reg[i])
        x_nodes[i, o_num + 13] = float(on_cycle[i])
        x_nodes[i, o_num + 14] = float(on_reg_cycle[i])
        x_nodes[i, o_num + 15] = min(2.0, float(nd.dim) / 128.0)
        x_nodes[i, o_num + 16] = 1.0 if bool(getattr(nd, "use_pub_bus", False)) else 0.0
        x_nodes[i, o_num + 17] = float(getattr(nd, "gate_bias_init", 0.0) or 0.0) / 3.0

    e_src: list[int] = []
    e_dst: list[int] = []
    e_attr: list[np.ndarray] = []
    et_hist = np.zeros((len(EDGE_TYPES_V8),), dtype=np.float32)
    motif_bag = np.zeros((MOTIF_HASH_DIM_V2,), dtype=np.float32)
    pair_edge_feat = np.zeros((N, N, EDGE_FEAT_DIM_V2), dtype=np.float32)

    for e in edges:
        if 0 <= e.src < N and 0 <= e.dst < N:
            e_src.append(int(e.src))
            e_dst.append(int(e.dst))
            row = np.zeros((EDGE_FEAT_DIM_V2,), dtype=np.float32)
            eti = _ETYPE_TO_IDX.get(str(e.etype), 0)
            row[eti] = 1.0
            et_hist[eti] += 1.0
            be = len(EDGE_TYPES_V8)
            row[be + 0] = float(e.delay) / 4.0
            row[be + 1] = 1.0 if e.delay > 0 else 0.0
            row[be + 2] = 1.0 if e.port == 0 else 0.0
            row[be + 3] = 1.0 if e.port == 1 else 0.0
            row[be + 4] = 1.0 if e.port >= 2 else 0.0
            row[be + 5] = 1.0 if e.src == e.dst else 0.0
            row[be + 6] = 1.0 if (nodes[e.src].op == "reg_read" or nodes[e.dst].op == "reg_read") else 0.0
            e_attr.append(row)
            pair_edge_feat[e.src, e.dst] += row

            ou, ov = str(nodes[e.src].op), str(nodes[e.dst].op)
            dtag = "D0" if e.delay == 0 else ("D1" if e.delay == 1 else "D2+")
            m1 = f"{ou}->{ov}:{dtag}:p{min(2, int(e.port))}"
            m2 = f"{ou}->{ov}:{e.etype}:{dtag}"
            m3 = f"bnd:{nodes[e.src].bound}->{nodes[e.dst].bound}:{dtag}"
            motif_bag[_stable_motif_bucket(m1)] += 1.0
            motif_bag[_stable_motif_bucket(m2)] += 0.7
            motif_bag[_stable_motif_bucket(m3)] += 0.4

    for ri in reg_idxs:
        for e_in in edges:
            if e_in.dst == ri and 0 <= e_in.src < N:
                for e_out in edges:
                    if e_out.src == ri and 0 <= e_out.dst < N:
                        mk = f"REG2:{nodes[e_in.src].op}({e_in.delay > 0})->reg->{nodes[e_out.dst].op}({e_out.delay > 0})"
                        motif_bag[_stable_motif_bucket(mk)] += 1.5

    if not e_src:
        e_src, e_dst = [0], [min(1, N - 1)]
        e_attr = [np.zeros((EDGE_FEAT_DIM_V2,), dtype=np.float32)]

    st_f = int(state_override) if (state_override is not None and int(state_override) > 0) else sum(
        int(nodes[u].dim) * int(max_out_dly[u]) for u in range(N) if max_out_dly[u] > 0
    )
    if params_override is not None and int(params_override) > 0:
        n_params = int(params_override)
    else:
        d0 = int(nodes[0].dim)
        n_lin = sum(1 for e in edges if e.etype == "linear")
        n_params = d0 * 128 + n_lin * (d0 * d0) + len(reg_idxs) * (d0 * d0 * 2) + N * d0 * 2

    has_del_q = 1.0 if has_delayed_query_dependency(exp) else 0.0
    reg_mask = np.zeros((N,), dtype=np.float32)
    for ri in reg_idxs:
        reg_mask[ri] = 1.0

    n_unbounded_cycle = sum(1 for i in range(N) if on_cycle[i] > 0.5 and str(nodes[i].bound) == "none")
    n_mul_cycle = sum(1 for i in range(N) if on_cycle[i] > 0.5 and nodes[i].op in ("mul", "bilinear", "complex_mul", "einstein"))
    d_in_to_out = float(spd_fwd[0, N - 1]) / 10.0 if spd_fwd[0, N - 1] <= 8 else 1.5
    d_in_to_reg = float(min((spd_fwd[0, ri] for ri in reg_idxs), default=9)) / 10.0
    d_reg_to_out = float(min((spd_fwd[ri, N - 1] for ri in reg_idxs), default=9)) / 10.0
    reg_self_cycle_len = float(min((spd_fwd[ri, ri] for ri in reg_idxs if on_reg_cycle[ri] > 0.5), default=9)) / 10.0
    n_dly_into_reg_anc = sum(1 for e in edges if e.delay > 0 and d0_to_reg[e.dst] < 1.4)

    g_feat = np.array([
        math.log1p(max(0, n_params)) / 15.0,
        math.log1p(max(0, st_f)) / 10.0,
        float(N) / 48.0,
        float(E) / 96.0,
        float(E) / float(max(1, N)) / 4.0,
        float(n_dly_e) / 16.0,
        float(n_self_e) / 8.0,
        float(len(reg_idxs)) / 4.0,
        float(max_dly) / 4.0,
        has_del_q,
        1.0 if g_obj.is_access_disabled_control else 0.0,
        float(nodes[0].dim) / 128.0,
        float(np.mean(on_cycle)),
        float(np.mean(on_reg_cycle)),
        float(n_unbounded) / float(max(1, N)),
        float(n_unbounded_cycle) / 8.0,
        float(n_mul_cycle) / 8.0,
        d_in_to_out,
        d_in_to_reg,
        d_reg_to_out,
        reg_self_cycle_len,
        float(n_dly_into_reg_anc) / 6.0,
        float(max(in_deg)) / 8.0,
        float(max(out_deg)) / 8.0,
    ], dtype=np.float32)

    motif_vec = np.concatenate([
        g_feat,
        op_hist / float(max(1, N)),
        np.log1p(op_hist) / 3.0,
        bnd_hist / float(max(1, N)),
        et_hist / float(max(1, E)),
        np.log1p(et_hist) / 4.0,
        np.log1p(motif_bag) / 3.0,
    ], axis=0).astype(np.float32)

    return {
        "x_nodes": x_nodes,
        "e_src": np.array(e_src, dtype=np.int64),
        "e_dst": np.array(e_dst, dtype=np.int64),
        "e_attr": np.stack(e_attr, axis=0).astype(np.float32),
        "spd_fwd": spd_fwd,
        "pair_edge": pair_edge_feat,
        "reg_mask": reg_mask,
        "exit_idx": int(N - 1),
        "g_feat": g_feat,
        "motif_vec": motif_vec,
        "canonical_hash": g_obj.canonical_hash,
        "family": classify_genome_family_v1(g_obj.to_dict()),
        "n_nodes": int(N),
        "n_params_est": int(n_params),
        "state_floats_est": int(st_f),
    }


def _collate_gnn_v2(feats: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    xs, srcs, dsts, eas, gidx, rmask, exits, gfs, mvs = [], [], [], [], [], [], [], [], []
    off = 0
    for gi, f in enumerate(feats):
        n = int(f["x_nodes"].shape[0])
        xs.append(f["x_nodes"])
        srcs.append(f["e_src"] + off)
        dsts.append(f["e_dst"] + off)
        eas.append(f["e_attr"])
        gidx.append(np.full((n,), gi, dtype=np.int64))
        rmask.append(f["reg_mask"])
        exits.append(off + int(f["exit_idx"]))
        gfs.append(f["g_feat"])
        mvs.append(f["motif_vec"])
        off += n
    return {
        "x": torch.from_numpy(np.concatenate(xs, axis=0)).to(device),
        "src": torch.from_numpy(np.concatenate(srcs, axis=0)).to(device),
        "dst": torch.from_numpy(np.concatenate(dsts, axis=0)).to(device),
        "ea": torch.from_numpy(np.concatenate(eas, axis=0)).to(device),
        "g_idx": torch.from_numpy(np.concatenate(gidx, axis=0)).to(device),
        "reg_mask": torch.from_numpy(np.concatenate(rmask, axis=0)).to(device),
        "exit_idx": torch.tensor(exits, dtype=torch.long, device=device),
        "g_feat": torch.from_numpy(np.stack(gfs, axis=0)).to(device),
        "motif_vec": torch.from_numpy(np.stack(mvs, axis=0)).to(device),
        "n_graphs": len(feats),
    }


def _collate_graphormer_v2(feats: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    B = len(feats)
    max_n = max(int(f["x_nodes"].shape[0]) for f in feats)
    x = np.zeros((B, max_n, NODE_FEAT_DIM_V2), dtype=np.float32)
    mask = np.zeros((B, max_n), dtype=np.bool_)
    spd = np.full((B, max_n, max_n), 9, dtype=np.int64)
    spd_rev = np.full((B, max_n, max_n), 9, dtype=np.int64)
    pe = np.zeros((B, max_n, max_n, EDGE_FEAT_DIM_V2), dtype=np.float32)
    rmask = np.zeros((B, max_n), dtype=np.float32)
    exits = np.zeros((B,), dtype=np.int64)
    gfs = np.stack([f["g_feat"] for f in feats], axis=0)
    mvs = np.stack([f["motif_vec"] for f in feats], axis=0)
    for b, f in enumerate(feats):
        n = int(f["x_nodes"].shape[0])
        x[b, :n] = f["x_nodes"]
        mask[b, :n] = True
        spd[b, :n, :n] = f["spd_fwd"]
        spd_rev[b, :n, :n] = f["spd_fwd"].T
        pe[b, :n, :n] = f["pair_edge"]
        rmask[b, :n] = f["reg_mask"]
        exits[b] = int(f["exit_idx"])
    return {
        "x": torch.from_numpy(x).to(device),
        "mask": torch.from_numpy(mask).to(device),
        "spd": torch.from_numpy(spd).to(device),
        "spd_rev": torch.from_numpy(spd_rev).to(device),
        "pe": torch.from_numpy(pe).to(device),
        "reg_mask": torch.from_numpy(rmask).to(device),
        "exit_idx": torch.from_numpy(exits).to(device),
        "g_feat": torch.from_numpy(gfs).to(device),
        "motif_vec": torch.from_numpy(mvs).to(device),
    }


class DualUncertaintyHeadV2(nn.Module):
    """Multi-task head predicting P(stable), P(grok_h2), mean mu, aleatoric log_var, q85 quantile, and R0 aux."""

    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.15):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.st_head = nn.Linear(hidden, 1)
        self.grok_head = nn.Linear(hidden, 1)
        self.mu_head = nn.Linear(hidden, len(REG_TARGETS_V1))
        self.lv_head = nn.Linear(hidden, len(REG_TARGETS_V1))
        self.q85_head = nn.Linear(hidden, len(REG_TARGETS_V1))
        self.r0_head = nn.Linear(hidden, 3)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.trunk(z)
        return {
            "st": self.st_head(h).squeeze(-1),
            "grok": self.grok_head(h).squeeze(-1),
            "mu": torch.sigmoid(self.mu_head(h)),
            "lv": torch.clamp(self.lv_head(h), min=-6.0, max=-1.0),
            "q85": torch.sigmoid(self.q85_head(h)),
            "r0": torch.sigmoid(self.r0_head(h)),
            "z": h,
        }


class _GatedEdgeLayerV2(nn.Module):
    def __init__(self, h: int, e_dim: int, dropout: float = 0.12):
        super().__init__()
        self.fwd_msg = nn.Linear(h * 2 + e_dim, h)
        self.fwd_gate = nn.Linear(h * 2 + e_dim, h)
        self.rev_msg = nn.Linear(h * 2 + e_dim, h)
        self.rev_gate = nn.Linear(h * 2 + e_dim, h)
        self.upd = nn.Sequential(
            nn.Linear(h * 3, h * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(h * 2, h),
        )
        self.ln = nn.LayerNorm(h)

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, ea: torch.Tensor) -> torch.Tensor:
        N = h.shape[0]
        f_in = torch.cat([h[src], h[dst], ea], dim=-1)
        f_m = torch.sigmoid(self.fwd_gate(f_in)) * F.silu(self.fwd_msg(f_in))
        agg_f = torch.zeros_like(h)
        agg_f.index_add_(0, dst, f_m)
        deg_f = torch.zeros((N, 1), device=h.device, dtype=h.dtype)
        deg_f.index_add_(0, dst, torch.ones((dst.shape[0], 1), device=h.device, dtype=h.dtype))
        agg_f = agg_f / deg_f.clamp_min(1.0)

        r_in = torch.cat([h[dst], h[src], ea], dim=-1)
        r_m = torch.sigmoid(self.rev_gate(r_in)) * F.silu(self.rev_msg(r_in))
        agg_r = torch.zeros_like(h)
        agg_r.index_add_(0, src, r_m)
        deg_r = torch.zeros((N, 1), device=h.device, dtype=h.dtype)
        deg_r.index_add_(0, src, torch.ones((src.shape[0], 1), device=h.device, dtype=h.dtype))
        agg_r = agg_r / deg_r.clamp_min(1.0)

        return self.ln(h + self.upd(torch.cat([h, agg_f, agg_r], dim=-1)))


class DeepGatedGNNv2(nn.Module):
    """6-layer residual gated-message GNN with 2-head attention pooling + motif encoder."""

    def __init__(self, hidden: int = 96, n_layers: int = 6, motif_dim: int = 0, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(NODE_FEAT_DIM_V2, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.layers = nn.ModuleList([_GatedEdgeLayerV2(hidden, EDGE_FEAT_DIM_V2, dropout=dropout) for _ in range(n_layers)])
        self.attn_pool = nn.Linear(hidden, 2)
        self.motif_enc = nn.Sequential(nn.Linear(motif_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.head = DualUncertaintyHeadV2(hidden * 5 + GLOBAL_FEAT_DIM_V2 + hidden, hidden=128, dropout=dropout)

    def forward(self, bat: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h = self.in_proj(bat["x"])
        for lyr in self.layers:
            h = lyr(h, bat["src"], bat["dst"], bat["ea"])
        B = int(bat["n_graphs"])
        g_idx = bat["g_idx"]
        p_mean = torch.zeros((B, h.shape[-1]), device=h.device, dtype=h.dtype)
        cnt = torch.zeros((B, 1), device=h.device, dtype=h.dtype)
        p_mean.index_add_(0, g_idx, h)
        cnt.index_add_(0, g_idx, torch.ones((h.shape[0], 1), device=h.device, dtype=h.dtype))
        p_mean = p_mean / cnt.clamp_min(1.0)

        att_logits = self.attn_pool(h)
        att_pools = []
        for k in range(2):
            a = torch.exp(torch.clamp(att_logits[:, k], -8.0, 8.0)).unsqueeze(-1)
            num = torch.zeros((B, h.shape[-1]), device=h.device, dtype=h.dtype)
            den = torch.zeros((B, 1), device=h.device, dtype=h.dtype)
            num.index_add_(0, g_idx, h * a)
            den.index_add_(0, g_idx, a)
            att_pools.append(num / den.clamp_min(1e-6))

        rm = bat["reg_mask"].unsqueeze(-1)
        p_reg = torch.zeros((B, h.shape[-1]), device=h.device, dtype=h.dtype)
        rc = torch.zeros((B, 1), device=h.device, dtype=h.dtype)
        p_reg.index_add_(0, g_idx, h * rm)
        rc.index_add_(0, g_idx, rm)
        p_reg = p_reg / rc.clamp_min(1.0)

        p_exit = h[bat["exit_idx"]]
        m_emb = self.motif_enc(bat["motif_vec"])
        z = torch.cat([p_mean, att_pools[0], att_pools[1], p_reg, p_exit, bat["g_feat"], m_emb], dim=-1)
        return self.head(z)


class _GraphormerBlockV2(nn.Module):
    def __init__(self, d: int, n_heads: int = 4, dropout: float = 0.12):
        super().__init__()
        self.nh = n_heads
        self.hd = d // n_heads
        self.qkv = nn.Linear(d, d * 3)
        self.proj = nn.Linear(d, d)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d * 2, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, N, 3, self.nh, self.hd)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd) + attn_bias
        scores = scores.masked_fill(~mask[:, None, None, :], -1e9)
        w = self.drop(torch.softmax(scores, dim=-1))
        out = (w @ v).transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.drop(self.proj(out))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x


class DAGGraphormerV2(nn.Module):
    """4-layer all-pairs Graph Transformer with forward/reverse shortest-path and edge-delay attention biases."""

    def __init__(self, d: int = 96, n_layers: int = 4, n_heads: int = 4, motif_dim: int = 0, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(NODE_FEAT_DIM_V2, d), nn.LayerNorm(d), nn.SiLU())
        self.spd_fwd_emb = nn.Embedding(10, n_heads)
        self.spd_rev_emb = nn.Embedding(10, n_heads)
        self.edge_bias = nn.Linear(EDGE_FEAT_DIM_V2, n_heads)
        self.blocks = nn.ModuleList([_GraphormerBlockV2(d, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)])
        self.attn_pool = nn.Linear(d, 2)
        self.motif_enc = nn.Sequential(nn.Linear(motif_dim, d), nn.LayerNorm(d), nn.SiLU())
        self.head = DualUncertaintyHeadV2(d * 5 + GLOBAL_FEAT_DIM_V2 + d, hidden=128, dropout=dropout)

    def forward(self, bat: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x = self.in_proj(bat["x"])
        mask = bat["mask"]
        b_fwd = self.spd_fwd_emb(bat["spd"])
        b_rev = self.spd_rev_emb(bat["spd_rev"])
        b_e = self.edge_bias(bat["pe"]) + 0.5 * self.edge_bias(bat["pe"].transpose(1, 2))
        bias = (b_fwd + b_rev + b_e).permute(0, 3, 1, 2)
        for blk in self.blocks:
            x = blk(x, mask, bias)
        mf = mask.float().unsqueeze(-1)
        p_mean = (x * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
        al = self.attn_pool(x).masked_fill(~mask.unsqueeze(-1), -1e9)
        aw = torch.softmax(al, dim=1)
        p_a0 = (x * aw[:, :, 0:1]).sum(dim=1)
        p_a1 = (x * aw[:, :, 1:2]).sum(dim=1)
        rm = bat["reg_mask"].unsqueeze(-1)
        p_reg = (x * rm).sum(dim=1) / rm.sum(dim=1).clamp_min(1.0)
        b_idx = torch.arange(x.shape[0], device=x.device)
        p_exit = x[b_idx, bat["exit_idx"]]
        m_emb = self.motif_enc(bat["motif_vec"])
        z = torch.cat([p_mean, p_a0, p_a1, p_reg, p_exit, bat["g_feat"], m_emb], dim=-1)
        return self.head(z)


def _compute_dual_loss_v2(
    out: dict[str, torch.Tensor],
    y_st: torch.Tensor,
    y_reg: torch.Tensor,
    y_msk: torch.Tensor,
    y_w: torch.Tensor,
    axis_w: torch.Tensor,
) -> torch.Tensor:
    bce_st = F.binary_cross_entropy_with_logits(out["st"], y_st, reduction="none")
    loss_st = (bce_st * y_w).mean()

    y_grok = (y_reg[:, 5] >= 0.45).float()
    g_msk = y_st * y_msk[:, 5]
    bce_g = F.binary_cross_entropy_with_logits(out["grok"], y_grok, reduction="none")
    loss_grok = (bce_g * g_msk * y_w).sum() / (g_msk * y_w).sum().clamp_min(1.0)

    eff_m = y_msk * y_st.unsqueeze(-1)
    w_eff = eff_m * y_w.unsqueeze(-1) * axis_w.unsqueeze(0)
    l_sl1 = F.smooth_l1_loss(out["mu"], y_reg, reduction="none", beta=0.04)
    loss_mu = (l_sl1 * w_eff).sum() / w_eff.sum().clamp_min(1.0)

    sq_err = (y_reg - out["mu"].detach()) ** 2
    lv = out["lv"]
    nll = 0.5 * (torch.exp(-lv) * sq_err + lv)
    loss_nll = (nll * w_eff).sum() / w_eff.sum().clamp_min(1.0)

    tau = 0.85
    diff_q = y_reg - out["q85"]
    pinball = torch.maximum(tau * diff_q, (tau - 1.0) * diff_q)
    loss_q85 = (pinball * w_eff).sum() / w_eff.sum().clamp_min(1.0)

    return 0.35 * loss_st + 0.25 * loss_grok + 4.0 * loss_mu + 0.12 * loss_nll + 2.0 * loss_q85


class SurrogateEnsembleV2:
    """M7 Heterogeneous Surrogate Ensemble: `n_gnn` DeepGatedGNNv2 + `n_graphormer` DAGGraphormerV2 with R0 Multi-Task!"""

    def __init__(
        self,
        *,
        n_gnn: int = 2,
        n_graphormer: int = 2,
        hidden: int = 96,
        dropout: float = 0.15,
        device_str: str = "cpu",
        seed: int = 2026,
    ):
        self.n_gnn = max(1, int(n_gnn))
        self.n_graphormer = max(1, int(n_graphormer))
        self.hidden = int(hidden)
        self.dropout = float(dropout)
        self.device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
        self.seed = int(seed)
        self.members: list[tuple[str, nn.Module]] = []
        self.train_embeddings: np.ndarray | None = None
        self.train_summary: dict[str, Any] = {}

    def fit(
        self,
        records: list[dict[str, Any]],
        *,
        r0_records: list[dict[str, Any]] | None = None,
        epochs: int = 50,
        batch_size: int = 64,
        lr: float = 1.5e-3,
        weight_decay: float = 2e-3,
        val_frac: float = 0.15,
        patience: int = 12,
    ) -> dict[str, Any]:
        if len(records) < 8:
            raise ValueError(f"SurrogateEnsembleV2 requires >= 8 R2 records (got {len(records)})")
        t_fit0 = time.monotonic()

        fam_counts: dict[str, int] = defaultdict(int)
        for r in records:
            fam_counts[str(r.get("family", "other"))] += 1
        raw_w = {f: 1.0 / math.sqrt(max(1, c)) for f, c in fam_counts.items()}
        mw = sum(raw_w[str(r.get("family", "other"))] for r in records) / max(1, len(records))
        fam_weight = {f: w / max(1e-6, mw) for f, w in raw_w.items()}

        by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            by_hash[str(r["canonical_hash"])].append(r)
        uniq_hashes = sorted(by_hash.keys())
        motif_dim = int(records[0]["feat_v2"]["motif_vec"].shape[0])
        axis_w = torch.tensor([2.2, 1.0, 1.0, 1.4, 1.3, 2.0, 0.8], dtype=torch.float32, device=self.device)
        r0_pool = list(r0_records or [])

        member_plan = [("gnn_v2", i) for i in range(self.n_gnn)] + [("graphormer", i) for i in range(self.n_graphormer)]
        self.members = []
        member_val_losses: list[float] = []

        for m_idx, (kind, sub_i) in enumerate(member_plan):
            m_seed = self.seed + m_idx * 97 + sub_i * 17
            rng = random.Random(m_seed)
            torch.manual_seed(m_seed)
            np.random.seed(m_seed % (2**31 - 1))

            shuf_h = list(uniq_hashes)
            rng.shuffle(shuf_h)
            n_val_h = max(2, min(len(shuf_h) // 3, int(round(len(shuf_h) * float(val_frac)))))
            val_h = set(shuf_h[:n_val_h])
            tr_h = shuf_h[n_val_h:]
            boot_h = [rng.choice(tr_h) for _ in range(len(tr_h))]

            tr_recs = [r for h in boot_h for r in by_hash[h]]
            val_recs = [r for h in val_h for r in by_hash[h]]

            if kind == "gnn_v2":
                model: nn.Module = DeepGatedGNNv2(
                    hidden=self.hidden, n_layers=6, motif_dim=motif_dim, dropout=self.dropout
                ).to(self.device)
                collate = _collate_gnn_v2
            else:
                model = DAGGraphormerV2(
                    d=self.hidden, n_layers=4, n_heads=4, motif_dim=motif_dim, dropout=self.dropout
                ).to(self.device)
                collate = _collate_graphormer_v2

            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-4)

            best_val = float("inf")
            best_sd: dict[str, torch.Tensor] | None = None
            no_imp = 0

            for _ep in range(max(1, int(epochs))):
                model.train()
                rng.shuffle(tr_recs)
                for s in range(0, len(tr_recs), batch_size):
                    chunk = tr_recs[s : s + batch_size]
                    bat = collate([c["feat_v2"] for c in chunk], self.device)
                    y_st = torch.tensor([1.0 if c["stable"] else 0.0 for c in chunk], dtype=torch.float32, device=self.device)
                    y_reg = torch.tensor([c["targets"] for c in chunk], dtype=torch.float32, device=self.device)
                    y_msk = torch.tensor([c["target_mask"] for c in chunk], dtype=torch.float32, device=self.device)
                    y_w = torch.tensor([fam_weight[str(c.get("family", "other"))] for c in chunk], dtype=torch.float32, device=self.device)

                    opt.zero_grad(set_to_none=True)
                    out = model(bat)
                    loss = _compute_dual_loss_v2(out, y_st, y_reg, y_msk, y_w, axis_w)

                    if r0_pool:
                        r0_c = [rng.choice(r0_pool) for _ in range(min(48, len(r0_pool)))]
                        b0 = collate([c["feat_v2"] for c in r0_c], self.device)
                        o0 = model(b0)
                        st0 = torch.tensor([1.0 if c["stable"] else 0.0 for c in r0_c], dtype=torch.float32, device=self.device)
                        r0_t = torch.tensor([c["r0_targets"] for c in r0_c], dtype=torch.float32, device=self.device)
                        l_r0_st = F.binary_cross_entropy_with_logits(o0["st"], st0)
                        l_r0_reg = (
                            F.smooth_l1_loss(o0["r0"], r0_t, reduction="none", beta=0.05) * st0.unsqueeze(-1)
                        ).sum() / st0.sum().clamp_min(1.0)
                        loss = loss + 0.15 * l_r0_st + 0.60 * l_r0_reg

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                model.eval()
                with torch.no_grad():
                    vb = collate([c["feat_v2"] for c in val_recs], self.device)
                    vy_st = torch.tensor([1.0 if c["stable"] else 0.0 for c in val_recs], dtype=torch.float32, device=self.device)
                    vy_reg = torch.tensor([c["targets"] for c in val_recs], dtype=torch.float32, device=self.device)
                    vy_msk = torch.tensor([c["target_mask"] for c in val_recs], dtype=torch.float32, device=self.device)
                    vy_w = torch.ones_like(vy_st)
                    vout = model(vb)
                    vloss = float(_compute_dual_loss_v2(vout, vy_st, vy_reg, vy_msk, vy_w, axis_w).item())

                if vloss < best_val - 1e-5:
                    best_val = vloss
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= patience:
                        break

            if best_sd is not None:
                model.load_state_dict({k: v.to(self.device) for k, v in best_sd.items()})
            model.eval()
            self.members.append((kind, model))
            member_val_losses.append(round(best_val, 5))

        self.train_embeddings = self._compute_mean_embeddings([r["feat_v2"] for r in records])
        self.train_summary = {
            "model_kind": f"M7_{self.n_gnn}xGatedGNN+{self.n_graphormer}xGraphormer_R0MT",
            "n_records": len(records),
            "n_r0_records": len(r0_pool),
            "n_unique_hashes": len(uniq_hashes),
            "n_members": len(self.members),
            "family_counts": dict(fam_counts),
            "member_val_losses": member_val_losses,
            "fit_seconds": round(time.monotonic() - t_fit0, 3),
        }
        return self.train_summary

    @torch.no_grad()
    def _run_members(self, feats: list[dict[str, Any]], batch_size: int = 128):
        st_l, gk_l, mu_l, al_l, q85_l, z_l = [], [], [], [], [], []
        for kind, m in self.members:
            collate = _collate_graphormer_v2 if kind == "graphormer" else _collate_gnn_v2
            st_c, gk_c, mu_c, al_c, q85_c, z_c = [], [], [], [], [], []
            for s in range(0, len(feats), batch_size):
                bat = collate(feats[s : s + batch_size], self.device)
                o = m(bat)
                st_c.append(torch.sigmoid(o["st"]).cpu().numpy())
                gk_c.append(torch.sigmoid(o["grok"]).cpu().numpy())
                mu_c.append(o["mu"].cpu().numpy())
                al_c.append(torch.exp(0.5 * o["lv"]).cpu().numpy())
                q85_c.append(o["q85"].cpu().numpy())
                z_c.append(F.normalize(o["z"], dim=-1).cpu().numpy())
            st_l.append(np.concatenate(st_c, axis=0))
            gk_l.append(np.concatenate(gk_c, axis=0))
            mu_l.append(np.concatenate(mu_c, axis=0))
            al_l.append(np.concatenate(al_c, axis=0))
            q85_l.append(np.concatenate(q85_c, axis=0))
            z_l.append(np.concatenate(z_c, axis=0))
        z_mean = np.mean(np.stack(z_l, axis=0), axis=0)
        z_mean = z_mean / np.maximum(np.linalg.norm(z_mean, axis=-1, keepdims=True), 1e-6)
        return (
            np.stack(st_l, axis=0),
            np.stack(gk_l, axis=0),
            np.stack(mu_l, axis=0),
            np.stack(al_l, axis=0),
            np.stack(q85_l, axis=0),
            z_mean,
        )

    @torch.no_grad()
    def _compute_mean_embeddings(self, feats: list[dict[str, Any]], batch_size: int = 128) -> np.ndarray:
        _, _, _, _, _, z_mean = self._run_members(feats, batch_size=batch_size)
        return z_mean

    @torch.no_grad()
    def predict(self, feats: list[dict[str, Any]], batch_size: int = 128) -> list[dict[str, Any]]:
        if not self.members:
            raise RuntimeError("SurrogateEnsembleV2 must be fit() before predict()")
        if not feats:
            return []
        st_arr, gk_arr, mu_arr, al_arr, q85_arr, z_te = self._run_members(feats, batch_size=batch_size)
        if self.train_embeddings is not None and len(self.train_embeddings) > 0:
            ood = np.clip(1.0 - np.max(z_te @ self.train_embeddings.T, axis=1), 0.0, 2.0)
        else:
            ood = np.zeros((len(feats),), dtype=np.float32)

        st_mu, st_sd = np.mean(st_arr, axis=0), np.std(st_arr, axis=0)
        gk_mu, gk_sd = np.mean(gk_arr, axis=0), np.std(gk_arr, axis=0)
        mu_m, epi_sd = np.mean(mu_arr, axis=0), np.std(mu_arr, axis=0)
        alea_sd = np.mean(al_arr, axis=0)
        q85_m = np.mean(q85_arr, axis=0)

        out: list[dict[str, Any]] = []
        for i in range(len(feats)):
            mu_d = {k: float(mu_m[i, j]) for j, k in enumerate(REG_TARGETS_V1)}
            ep_d = {k: float(epi_sd[i, j]) for j, k in enumerate(REG_TARGETS_V1)}
            al_d = {k: float(alea_sd[i, j]) for j, k in enumerate(REG_TARGETS_V1)}
            q85_d = {k: float(q85_m[i, j]) for j, k in enumerate(REG_TARGETS_V1)}
            tot_sd = {k: math.sqrt(ep_d[k] ** 2 + al_d[k] ** 2) for k in REG_TARGETS_V1}
            epi_unc = float(
                0.35 * ep_d["q"]
                + 0.25 * ep_d["h2cf"]
                + 0.15 * ep_d["swap"]
                + 0.15 * float(st_sd[i])
                + 0.10 * float(gk_sd[i])
                + 0.08 * float(ood[i])
            )
            p_st_w = 0.25 + 0.75 * float(st_mu[i])
            q_opt = max(mu_d["q"] + 0.75 * ep_d["q"] + 0.75 * al_d["q"], q85_d["q"]) * p_st_w
            h2_opt = (
                0.5 * max(mu_d["h2cf"] + 0.75 * ep_d["h2cf"] + 0.5 * al_d["h2cf"], q85_d["h2cf"])
                + 0.5 * float(gk_mu[i])
            ) * p_st_w
            sw_opt = max(mu_d["swap"] + 0.75 * ep_d["swap"], q85_d["swap"]) * p_st_w
            joint_opt = 0.55 * (q_opt / 0.45) + 0.30 * (h2_opt / 0.75) + 0.15 * (sw_opt / 0.95)
            skip_opt = max(0.0, 1.0 - mu_d["pre_b_norm"]) * (1.0 if mu_d["swap"] >= 0.45 else 0.3) * p_st_w
            out.append({
                "canonical_hash": feats[i]["canonical_hash"],
                "family": feats[i]["family"],
                "p_stable_mu": round(float(st_mu[i]), 5),
                "p_stable_sd": round(float(st_sd[i]), 5),
                "p_grok_h2": round(float(gk_mu[i]), 5),
                "mu": {k: round(v, 5) for k, v in mu_d.items()},
                "sigma": {k: round(v, 5) for k, v in tot_sd.items()},
                "sigma_epi": {k: round(v, 5) for k, v in ep_d.items()},
                "sigma_alea": {k: round(v, 5) for k, v in al_d.items()},
                "q85": {k: round(v, 5) for k, v in q85_d.items()},
                "ood_distance": round(float(ood[i]), 5),
                "uncertainty_score": round(epi_unc, 5),
                "axis_ucb": {
                    "q": round(float(q_opt), 5),
                    "h2": round(float(h2_opt), 5),
                    "swap": round(float(sw_opt), 5),
                    "joint": round(float(joint_opt), 5),
                    "skip": round(float(skip_opt), 5),
                },
            })
        return out

    def to_cpu(self) -> None:
        """Move weights off GPU and release CUDA memory between waves."""
        for _, m in self.members:
            m.to("cpu")
        self.device = torch.device("cpu")
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


def select_surrogate_batch_v2(
    predictions: list[dict[str, Any]],
    *,
    k_select: int,
    ucb_frac: float = 0.40,
    uncertain_frac: float = 0.35,
    high_certainty_balance_frac: float = 0.20,
    unfiltered_control_frac: float = 0.05,
    blowup_skip_prob_thresh: float = 0.60,
    seed: int = 2026,
) -> dict[str, Any]:
    """Select `k_select` candidates from an overproposed pool using M7 Dual-Uncertainty + Anti-Overfit Rules:

      1. ~5% Pure Unfiltered Random Control Arm (`surrogate_ab_control`): sampled FIRST uniformly at
         random BEFORE surrogate ranking so live H200 A/B telemetry is strictly unbiased!
      2. ~40% Rank-Balanced Multi-Axis Upper-Quantile Frontier (`surrogate_ucb`): round-robin across
         (Q, Joint-Milestone, H2-Grok, Q, Joint, Swap, Skip), excluding confident predicted blowups!
      3. ~35% High-Epistemic-Uncertainty Novelty Explorers (`surrogate_uncertain`): stability-gated
         `uncertainty_score * (p_stable_mu ** 1.5)` so uncertain novel topologies are ALWAYS tested
         while predicted blowups don't waste GPU slots!
      4. ~20% Mandatory High-Certainty Balance & Random Calibration Audit Floor:
         - 10% family-stratified confident candidates (`surrogate_cert_balance`, prevents single-family bias),
         - 10% pure random calibration audit across ALL remaining confident-skip candidates (`surrogate_skip_audit`).
    """
    n_tot = len(predictions)
    k = max(0, min(int(k_select), n_tot))
    if k == 0:
        return {
            "selected_indices": [],
            "skipped_indices": list(range(n_tot)),
            "buckets": {},
            "selection_tags": {},
            "predicted_blowups_skipped": 0,
        }
    rng = random.Random(int(seed))
    k_ctrl = max(1, int(round(k * float(unfiltered_control_frac)))) if (unfiltered_control_frac > 0 and k >= 10) else 0
    k_bal = max(1, int(round(k * float(high_certainty_balance_frac)))) if k >= 5 else 0
    k_ucb = max(1, int(round(k * float(ucb_frac)))) if k >= 3 else max(0, k - k_ctrl - k_bal)
    k_unc = max(0, k - k_ctrl - k_bal - k_ucb)

    chosen: list[int] = []
    chosen_set: set[int] = set()
    selection_tags: dict[int, str] = {}
    buckets: dict[str, list[int]] = {
        "surrogate_ab_control": [],
        "surrogate_ucb": [],
        "surrogate_uncertain": [],
        "surrogate_cert_balance": [],
        "surrogate_skip_audit": [],
    }

    def _add(idx: int, bname: str) -> None:
        chosen.append(idx)
        chosen_set.add(idx)
        selection_tags[idx] = bname
        buckets[bname].append(idx)

    # 1) Unbiased Live A/B Control Arm FIRST!
    if k_ctrl > 0:
        all_idx = list(range(n_tot))
        rng.shuffle(all_idx)
        for idx in all_idx[:k_ctrl]:
            _add(idx, "surrogate_ab_control")

    plausible = [
        i for i in range(n_tot)
        if i not in chosen_set and float(predictions[i]["p_stable_mu"]) >= float(blowup_skip_prob_thresh)
    ]
    if len(plausible) < (k_ucb + k_unc):
        rem_all = [i for i in range(n_tot) if i not in chosen_set]
        plausible = sorted(rem_all, key=lambda i: float(predictions[i]["p_stable_mu"]), reverse=True)[: max(k_ucb + k_unc, len(plausible))]

    # 2) Rank-Balanced Multi-Axis Optimistic Frontier (guarantees slots for Q, Joint, H2, Swap, Skip!)
    axes = ("q", "joint", "h2", "q", "joint", "swap", "skip")
    ranked = {
        ax: sorted(plausible, key=lambda i, a=ax: float(predictions[i]["axis_ucb"][a]), reverse=True)
        for ax in set(axes)
    }
    ptrs = {ax: 0 for ax in set(axes)}
    step = 0
    while len(buckets["surrogate_ucb"]) < k_ucb:
        ax = axes[step % len(axes)]
        step += 1
        arr = ranked[ax]
        while ptrs[ax] < len(arr) and arr[ptrs[ax]] in chosen_set:
            ptrs[ax] += 1
        if ptrs[ax] < len(arr):
            _add(arr[ptrs[ax]], "surrogate_ucb")
            ptrs[ax] += 1
        elif all(ptrs[a] >= len(ranked[a]) for a in set(axes)):
            break

    # 3) Stability-Gated Epistemic-Uncertainty Explorers ("unsure -> test!", skip confident blowups!)
    unc_order = sorted(
        [i for i in plausible if i not in chosen_set],
        key=lambda i: float(predictions[i]["uncertainty_score"]) * (float(predictions[i]["p_stable_mu"]) ** 1.5),
        reverse=True,
    )
    for idx in unc_order:
        if len(buckets["surrogate_uncertain"]) >= k_unc:
            break
        _add(idx, "surrogate_uncertain")

    # 4) Mandatory ~20% High-Certainty Balance + Random Calibration Skip-Audit Floor
    rem_plaus = [i for i in plausible if i not in chosen_set]
    rem_cert = sorted(rem_plaus, key=lambda i: float(predictions[i]["uncertainty_score"]))
    k_fam = k_bal // 2
    k_aud = k_bal - k_fam
    by_fam: dict[str, list[int]] = defaultdict(list)
    for idx in rem_cert:
        by_fam[str(predictions[idx].get("family", "other"))].append(idx)
    fkeys = sorted(by_fam.keys(), key=lambda fk: len(by_fam[fk]))
    fp = 0
    while len(buckets["surrogate_cert_balance"]) < k_fam and fkeys:
        fk = fkeys[fp % len(fkeys)]
        pool_f = [i for i in by_fam[fk] if i not in chosen_set]
        if pool_f:
            pick = max(pool_f[: max(1, len(pool_f) // 2)], key=lambda i: float(predictions[i]["axis_ucb"]["joint"]))
            _add(pick, "surrogate_cert_balance")
        else:
            fkeys.remove(fk)
            continue
        fp += 1

    # Pure random skip-audit across ALL remaining candidates (including confident skips & predicted blowups!)
    rem_all_aud = [i for i in range(n_tot) if i not in chosen_set]
    rng.shuffle(rem_all_aud)
    for idx in rem_all_aud[:k_aud]:
        _add(idx, "surrogate_skip_audit")

    # Fill any tiny rounding shortfall from highest p_stable remainder
    if len(chosen) < k:
        rem_fill = sorted(
            [i for i in range(n_tot) if i not in chosen_set],
            key=lambda i: float(predictions[i]["p_stable_mu"]),
            reverse=True,
        )
        for idx in rem_fill[: max(0, k - len(chosen))]:
            _add(idx, "surrogate_skip_audit")

    skipped = [i for i in range(n_tot) if i not in chosen_set]
    pred_blowups_skp = sum(1 for i in skipped if float(predictions[i]["p_stable_mu"]) < float(blowup_skip_prob_thresh))
    mean_q_kept = float(np.mean([predictions[i]["mu"]["q"] for i in chosen])) if chosen else 0.0
    mean_q_skp = float(np.mean([predictions[i]["mu"]["q"] for i in skipped])) if skipped else 0.0
    return {
        "selected_indices": chosen,
        "skipped_indices": skipped,
        "buckets": buckets,
        "selection_tags": selection_tags,
        "pool_size": n_tot,
        "selected_frac": round(len(chosen) / max(1, n_tot), 4),
        "skipped_frac": round(len(skipped) / max(1, n_tot), 4),
        "predicted_blowups_skipped": int(pred_blowups_skp),
        "mean_pred_q_kept": round(mean_q_kept, 5),
        "mean_pred_q_skipped": round(mean_q_skp, 5),
    }


def load_ever_evo_surrogate_dataset_v2(
    db_path: str | Any,
    *,
    dim: int | None = None,
    exclude_invalid_graph: bool = True,
    include_r0: bool = True,
) -> tuple[list[dict[str, Any]], set[str], list[dict[str, Any]]]:
    """Read-only load of unique chronological R2 (+ optional R0) architectures with v2 features.

    Strictly excludes `invalid_graph:*` policy aborts from stability labels so the surrogate
    learns real neural/CUDA training stability rather than historical schema/node-cap rejections.
    """
    import json
    from pathlib import Path

    con = sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT exp_id, arch_id, canonical_hash, seed, stable, abort_reason, gen, origin, genome_json, metrics_json, cost_json, created_utc "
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
        r0_rows_raw = (
            con.execute(
                "SELECT canonical_hash, stable, abort_reason, genome_json, metrics_json, cost_json "
                "FROM experiments WHERE source_version='ever_evo' AND rung=0 AND is_fixture=0 AND is_sealed_holdout=0 "
                "AND quarantined=0 ORDER BY created_utc ASC, exp_id ASC"
            ).fetchall()
            if include_r0
            else []
        )
    finally:
        con.close()

    by_h: dict[str, list[dict[str, Any]]] = defaultdict(list)
    first_seen_order: list[str] = []
    for r in rows:
        ab = str(r["abort_reason"] or "")
        if exclude_invalid_graph and ab.startswith("invalid_graph"):
            continue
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
        })

    records: list[dict[str, Any]] = []
    for ch in first_seen_order:
        grp = by_h[ch]
        st_rows = [x for x in grp if x["stable"]]
        is_stable = len(st_rows) > 0 and len(st_rows) == len(grp)
        rep = st_rows[0] if st_rows else grp[0]
        c0 = rep["cost"] or {}
        try:
            feat_v2 = featurize_graph_for_surrogate_v2(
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
            sws = []
            for x in st_rows:
                wsp = x["metrics"].get("world_swap_probe") or {}
                sw_v = wsp.get("multi_pair_both_mean") if wsp.get("multi_pair_both_mean") is not None else wsp.get("both_correct_frac")
                sws.append(float(sw_v or 0.0))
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
            "family": feat_v2["family"],
            "is_vault": ch in vault_hashes,
            "feat_v2": feat_v2,
            "targets": t_vec,
            "target_mask": t_msk,
        })

    r0_recs: list[dict[str, Any]] = []
    if include_r0 and r0_rows_raw:
        seen_r0: set[str] = set()
        for r in r0_rows_raw:
            ab = str(r["abort_reason"] or "")
            if exclude_invalid_graph and ab.startswith("invalid_graph"):
                continue
            ch = str(r["canonical_hash"])
            if ch in seen_r0:
                continue
            g = json.loads(r["genome_json"] or "{}")
            if not g.get("nodes"):
                continue
            if dim is not None and int(g["nodes"][0].get("dim", 0) or 0) != int(dim):
                continue
            m = json.loads(r["metrics_json"] or "{}")
            c0 = json.loads(r["cost_json"] or "{}")
            is_st = bool(r["stable"])
            q_v = m.get("quality_q")
            if is_st and q_v is None:
                continue
            try:
                f2 = featurize_graph_for_surrogate_v2(
                    g,
                    params_override=int(c0.get("parameters", 0) or 0) or None,
                    state_override=int(c0.get("total_state_floats", 0) or 0) or None,
                )
            except Exception:
                continue
            seen_r0.add(ch)
            r0_recs.append({
                "canonical_hash": ch,
                "stable": is_st,
                "family": f2["family"],
                "r0_targets": [
                    float(np.clip(float(q_v or 0.0), 0.0, 1.0)),
                    float(np.clip(float(m.get("evo8_legacy_overall", 0.0) or 0.0), 0.0, 1.0)),
                    float(np.clip(float(m.get("knowledge_mean", 0.0) or 0.0), 0.0, 1.0)),
                ],
                "feat_v2": f2,
            })

    return records, vault_hashes, r0_recs
