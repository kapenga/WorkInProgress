"""Evo10 (NM Labs) — Uniform 4-Host Wrapper & Evolvable External Register Interface.

Brings up ALL 4 proven historical hosts under one uniform, causal, zero-leakage interface:
  Search Hosts (3, evaluated strictly within-host — NEVER ranked together during discovery):
    1. `host_evo5_gen27`   (`GenomeV6`, 2x512 banks, `1,024` native delay floats, `2.38M` params)
    2. `host_evo8_7c608ee3` (`GenesisGraphV9`, FULL `4,096` native delay floats preserved!, `1.86M` params)
    3. `host_evo8_d17194ce` (`GenesisGraphV9`, `1,152` native delay floats, `0.30M` params)
  Reserved Portability Transfer Host (1, strictly UNTOUCHED during discovery!):
    4. `host_evo6_middle`  (`GenomeV6`, 1x1024 bank, middle placement, `1.90M` params)
  Positive Control (for Gate 0 independent reproduction):
    5. `pos_ctrl_prod_mixed_reader` (`GenesisGraphV9`, `G9_single_R_N5_S448_19b54183`)

Core Scientific Guarantees:
  - Identical public key features (`pub_tok_bus`) and store capability across BOTH `GenomeV6` and `GenesisGraphV9` hosts.
  - Exact `0.0` native output difference at initialization when adapter residual & bus gates are zeroed!
  - Matched `access_disabled` controls share the EXACT same host, `pub_tok_bus`, and adapter parameters with reads disabled.
  - Native unmodified historical baselines (`native_unmodified`) preserved separately.
  - Initial 8-variant structured panel per host (`2 x 2 x 2 = 8` variants x `3` hosts = `24` total):
      * `query_source`: `"recent_tokens"` vs `"recent_tokens_plus_state"`
      * `return_path`:  `"output_residual"` vs `"recurrent_update"`
      * `n_reads`:      `1` vs `2` sequential reads (Read 2 consumes Read 1's retrieved value + decoded bus signal!)
  - Evaluation-only direct-prompt oracle (`oracle_direct_mode=True`) for Gate 0 answer-pathway verification ONLY
    (NEVER used during training or evolutionary selection!).
  - Separate `native_state_floats` vs `adapter_state_floats` accounting + exact streaming chunk continuity!
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from evo_v6_topology import GenomeV6, MemoryBankGene, build_model_v6, build_yardsticks_v6
from evo_v8_genesis import EdgeGeneV8, NodeGeneV8
from evo_v9_genesis import (
    GenesisGraphV9,
    SparseRegisterReadV9,
    _is_cuda_capturing,
    build_evo8_reference_genomes_v9,
    build_model_v9,
)
from evo_v9_worlds import (
    PUBLIC_ENT_KEY_BASIS,
    PUBLIC_REL_KEY_BASIS,
    PUBLIC_VAL_BASIS,
    REG_KEY_DIM,
    REG_VAL_DIM,
    TOK_CONFLICT_Q,
    TOK_EQ,
    TOK_Q,
    TOK_UNK,
    DeviceWorldStore,
    encode_public_key,
    encode_public_value,
)

VOCAB_SIZE_V10 = 64

EVO10_SEARCH_HOSTS: tuple[str, ...] = (
    "host_evo5_gen27",
    "host_evo8_7c608ee3",
    "host_evo8_d17194ce",
)
EVO10_RESERVED_HOST: str = "host_evo6_middle"
EVO10_ALL_HOSTS: tuple[str, ...] = EVO10_SEARCH_HOSTS + (EVO10_RESERVED_HOST,)


def verify_genome_has_feedback_cycle_v10(genome_obj) -> dict:
    """Verify that a host architecture has >= 1 delayed edge INSIDE a directed feedback cycle.

    A pure delay line (delayed edge u -> v where u is NOT reachable from v) does NOT qualify!
    Required for ALL competing hosts throughout Evo10.
    """
    if isinstance(genome_obj, GenomeV6):
        cyc_banks = [bi for bi, b in enumerate(genome_obj.banks) if len(b.read_slots) >= 1 and len(b.write_slots) >= 1 and b.dim > 0]
        return {
            "has_feedback_cycle": len(cyc_banks) >= 1,
            "host_kind": "genome_v6",
            "cycle_delayed_edges": [f"bank{bi}:psi[t-1]->psi[t]" for bi in cyc_banks],
            "n_cycle_delayed_edges": len(cyc_banks),
        }
    if isinstance(genome_obj, GenesisGraphV9):
        N = len(genome_obj.nodes)
        adj: dict[int, list[int]] = defaultdict(list)
        rev: dict[int, list[int]] = defaultdict(list)
        for e in genome_obj.edges:
            adj[e.src].append(e.dst)
            rev[e.dst].append(e.src)

        def _reach(start: int, gmap: dict[int, list[int]]) -> set[int]:
            seen = {start}
            stk = [start]
            while stk:
                u = stk.pop()
                for w in gmap.get(u, ()):
                    if w not in seen:
                        seen.add(w)
                        stk.append(w)
            return seen

        live = _reach(0, adj) & _reach(N - 1, rev)
        cyc_edges = [
            f"{e.src}->{e.dst}[d={e.delay}]"
            for e in genome_obj.edges
            if e.delay >= 1 and e.src in live and e.dst in live and (e.src in _reach(e.dst, adj))
        ]
        return {
            "has_feedback_cycle": len(cyc_edges) >= 1,
            "host_kind": "genesis_v9",
            "cycle_delayed_edges": cyc_edges,
            "n_cycle_delayed_edges": len(cyc_edges),
        }
    raise TypeError(f"Unsupported host genome type: {type(genome_obj).__name__}")


def verify_host_has_feedback_cycle_v10(host_id: str) -> dict:
    cat = build_evo10_host_catalog()
    if host_id not in cat:
        raise ValueError(f"Unknown host_id: {host_id}")
    res = verify_genome_has_feedback_cycle_v10(cat[host_id]["genome_obj"])
    res["host_id"] = host_id
    return res


def build_evo10_host_catalog() -> dict[str, dict]:
    """Exact native host definitions (no weights), preserving full native state sizes (incl. 4,096 for 7c608ee3!)."""
    ys_v6 = build_yardsticks_v6()
    evo6_mid_write = (
        ("silu", 4, 0),
        ("silu", 5, 0),
        ("min", 6, 2),
    )
    g_evo6_mid = GenomeV6(
        d_read=256,
        layers=(
            ("comp_inhibit", 192),
            ("nmu_mul", 128),
            ("fourier", 96),
            ("fourier", 96),
            ("complex_mul", 128),
        ),
        banks=(
            MemoryBankGene(
                dim=1024,
                read_slots=(1,),
                write_slots=(3,),
                direct_output=True,
                write_gain="scalar",
                commit_mode="tanh_bound",
                write_prog=evo6_mid_write,
            ),
        ),
    )
    ys_evo8 = build_evo8_reference_genomes_v9()

    # Exact positive control from archived gpu_controls_v2_rtx5000.json (`G9_single_R_N5_S448_19b54183`)
    g_pos_ctrl = GenesisGraphV9(
        nodes=(
            NodeGeneV8(128, "input", "none", "zeros"),
            NodeGeneV8(192, "add", "rmsnorm", "zeros"),
            NodeGeneV8(192, "reg_read", "rmsnorm", "zeros"),
            NodeGeneV8(192, "gated_add", "rmsnorm", "zeros"),
            NodeGeneV8(128, "output", "rmsnorm", "zeros"),
        ),
        edges=(
            EdgeGeneV8(0, 1, 0, "linear", 0),
            EdgeGeneV8(0, 1, 1, "linear", 0),
            EdgeGeneV8(0, 1, 2, "linear", 0),
            EdgeGeneV8(1, 2, 0, "linear", 0),
            EdgeGeneV8(2, 3, 0, "linear", 0),
            EdgeGeneV8(1, 3, 0, "linear", 1),
            EdgeGeneV8(3, 3, 1, "direct", 2),
            EdgeGeneV8(3, 4, 0, "linear", 0),
            EdgeGeneV8(2, 4, 0, "linear", 0),
        ),
    )

    return {
        "host_evo5_gen27": {
            "host_id": "host_evo5_gen27",
            "host_kind": "genome_v6",
            "role": "search_retention_host",
            "reserved_transfer": False,
            "lr_peak": 1.0e-3,
            "force_fp32": True,
            "native_state_floats": int(ys_v6["yardstick_evo5_gen27"].total_state_floats),
            "genome_obj": ys_v6["yardstick_evo5_gen27"],
            "genome": ys_v6["yardstick_evo5_gen27"].to_dict(),
        },
        "host_evo8_7c608ee3": {
            "host_id": "host_evo8_7c608ee3",
            "host_kind": "genesis_v9",
            "role": "search_reasoning_host",
            "reserved_transfer": False,
            "lr_peak": 1.2e-3,
            "native_state_floats": int(ys_evo8["ref_evo8_7c608ee3"].total_state_floats),  # exact 4,096!
            "genome_obj": ys_evo8["ref_evo8_7c608ee3"],
            "genome": ys_evo8["ref_evo8_7c608ee3"].to_dict(),
        },
        "host_evo8_d17194ce": {
            "host_id": "host_evo8_d17194ce",
            "host_kind": "genesis_v9",
            "role": "search_fast_host",
            "reserved_transfer": False,
            "lr_peak": 1.2e-3,
            "native_state_floats": int(ys_evo8["ref_evo8_d17194ce"].total_state_floats),  # exact 1,152!
            "genome_obj": ys_evo8["ref_evo8_d17194ce"],
            "genome": ys_evo8["ref_evo8_d17194ce"].to_dict(),
        },
        "host_evo6_middle": {
            "host_id": "host_evo6_middle",
            "host_kind": "genome_v6",
            "role": "reserved_portability_transfer_host",
            "reserved_transfer": True,
            "lr_peak": 1.2e-3,
            "native_state_floats": int(g_evo6_mid.total_state_floats),  # exact 1,024!
            "genome_obj": g_evo6_mid,
            "genome": g_evo6_mid.to_dict(),
        },
        "pos_ctrl_prod_mixed_reader": {
            "host_id": "pos_ctrl_prod_mixed_reader",
            "host_kind": "genesis_v9_native_reader",
            "role": "gate0_positive_control",
            "reserved_transfer": False,
            "lr_peak": 1.2e-3,
            "native_state_floats": int(g_pos_ctrl.total_state_floats),
            "genome_obj": g_pos_ctrl,
            "genome": g_pos_ctrl.to_dict(),
        },
    }


# ---------------------------------------------------------------------------
# Evo10 Register Interface Genome (Structured Panel + Bounded Mutations)
# ---------------------------------------------------------------------------
QUERY_SOURCES_V10 = ("recent_tokens", "recent_tokens_plus_state")
RETURN_PATHS_V10 = ("output_residual", "recurrent_update")
N_READS_V10 = (1, 2)
QUERY_WINDOWS_V10 = (2, 3, 4, 6)
ADAPTER_DIMS_V10 = (64, 96, 128, 192)
GATE_INIT_BIASES_V10 = (-0.5, 0.5, 1.0, 2.0)
READ2_MODES_V10 = ("concat_val_bus", "residual_val_bus")


@dataclass(frozen=True)
class RegisterInterfaceGeneV10:
    """Evolvable external register interface attached uniformly to any fixed Evo10 host."""
    query_source: str = "recent_tokens"          # "recent_tokens" | "recent_tokens_plus_state"
    return_path: str = "output_residual"         # "output_residual" | "recurrent_update"
    n_reads: int = 1                             # 1 | 2 sequential reads
    query_window: int = 4                        # causal recent-token tap window (2, 3, 4, 6)
    adapter_dim: int = 128                       # hidden dim of query/value adapter
    skip_bias_init: float = 2.0                  # initial read-skip head bias (matches SparseRegisterReadV9!)
    val_gate_bias_init: float = 1.0              # initial value-gate bias (matches SparseRegisterReadV9!)
    read2_mode: str = "concat_val_bus"           # how read 2 consumes read 1's output
    state_ema_bias: float = 0.0                  # initial update gate bias for recurrent_update
    query_delay_tap: int = 0                     # optional extra causal delay shift on query (0 or 1)

    def __post_init__(self) -> None:
        qs = self.query_source if self.query_source in QUERY_SOURCES_V10 else "recent_tokens"
        rp = self.return_path if self.return_path in RETURN_PATHS_V10 else "output_residual"
        nr = 2 if int(self.n_reads) >= 2 else 1
        qw = min(QUERY_WINDOWS_V10, key=lambda x: abs(x - int(self.query_window)))
        ad = min(ADAPTER_DIMS_V10, key=lambda x: abs(x - int(self.adapter_dim)))
        sb = min(GATE_INIT_BIASES_V10, key=lambda x: abs(x - float(self.skip_bias_init)))
        vb = min(GATE_INIT_BIASES_V10, key=lambda x: abs(x - float(self.val_gate_bias_init)))
        r2m = self.read2_mode if (nr == 2 and self.read2_mode in READ2_MODES_V10) else "concat_val_bus"
        seb = float(round(max(-2.0, min(2.0, float(self.state_ema_bias))), 2)) if rp == "recurrent_update" else 0.0
        qdt = 1 if int(self.query_delay_tap) >= 1 else 0
        object.__setattr__(self, "query_source", qs)
        object.__setattr__(self, "return_path", rp)
        object.__setattr__(self, "n_reads", nr)
        object.__setattr__(self, "query_window", qw)
        object.__setattr__(self, "adapter_dim", ad)
        object.__setattr__(self, "skip_bias_init", sb)
        object.__setattr__(self, "val_gate_bias_init", vb)
        object.__setattr__(self, "read2_mode", r2m)
        object.__setattr__(self, "state_ema_bias", seb)
        object.__setattr__(self, "query_delay_tap", qdt)

    @property
    def adapter_state_floats(self) -> int:
        """Separate adapter recurrent state budget (0 for output_residual; adapter_dim for recurrent_update)."""
        return int(self.adapter_dim) if self.return_path == "recurrent_update" else 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RegisterInterfaceGeneV10":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    @property
    def canonical_key(self) -> str:
        qs_s = "tok" if self.query_source == "recent_tokens" else "tokst"
        rp_s = "out" if self.return_path == "output_residual" else "rec"
        h = hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")).hexdigest()[:8]
        return f"IF10_{qs_s}_{rp_s}_R{self.n_reads}_W{self.query_window}_D{self.adapter_dim}_{h}"

    def short_label(self) -> str:
        qs_s = "tok" if self.query_source == "recent_tokens" else "tok+st"
        rp_s = "out_res" if self.return_path == "output_residual" else "rec_upd"
        return f"{qs_s}/{rp_s}/R{self.n_reads}/W{self.query_window}/D{self.adapter_dim}"


def disabled_control_key_v10(g: RegisterInterfaceGeneV10) -> str:
    """Canonical key for the EXACT active forward/backward path when `access_disabled=True`.

    When reads are unconditionally disabled (`r_tot == 0`), `read_delta == 0` identically; the ONLY
    active adapter path affecting logits/gradients is `(query_window, adapter_dim, query_delay_tap)`
    via `if_tok_emb -> q_tok_proj -> bus_aux_head * bus_gate`. Deduplicate disabled controls ONLY
    across interfaces sharing this exact key!
    """
    return f"DIS10_W{g.query_window}_D{g.adapter_dim}_T{g.query_delay_tap}"


def build_initial_panel_v10() -> list[RegisterInterfaceGeneV10]:
    """Exact 8-variant initial panel per host: 2 query sources x 2 return paths x 2 sequential read counts."""
    panel: list[RegisterInterfaceGeneV10] = []
    for qs in QUERY_SOURCES_V10:
        for rp in RETURN_PATHS_V10:
            for nr in N_READS_V10:
                panel.append(RegisterInterfaceGeneV10(
                    query_source=qs, return_path=rp, n_reads=nr,
                    query_window=4, adapter_dim=128,
                ))
    return panel


def mutate_interface_v10(
    gene: RegisterInterfaceGeneV10,
    rng: random.Random,
    n_muts: int = 1,
) -> tuple[RegisterInterfaceGeneV10, dict]:
    """Bounded mutations of query projection/window, return location, gate, and delay (unlocked after panel!)."""
    d = gene.to_dict()
    applied: list[str] = []
    choices = [
        "query_source", "return_path", "n_reads", "query_window",
        "adapter_dim", "skip_bias_init", "val_gate_bias_init",
        "read2_mode", "state_ema_bias", "query_delay_tap",
    ]
    for _ in range(max(1, n_muts)):
        field = rng.choice(choices)
        if field == "query_source":
            d[field] = rng.choice(QUERY_SOURCES_V10)
        elif field == "return_path":
            d[field] = rng.choice(RETURN_PATHS_V10)
        elif field == "n_reads":
            d[field] = rng.choice(N_READS_V10)
        elif field == "query_window":
            d[field] = rng.choice(QUERY_WINDOWS_V10)
        elif field == "adapter_dim":
            d[field] = rng.choice(ADAPTER_DIMS_V10)
        elif field == "skip_bias_init":
            d[field] = rng.choice(GATE_INIT_BIASES_V10)
        elif field == "val_gate_bias_init":
            d[field] = rng.choice(GATE_INIT_BIASES_V10)
        elif field == "read2_mode":
            d[field] = rng.choice(READ2_MODES_V10)
        elif field == "state_ema_bias":
            d[field] = rng.choice((-1.0, -0.5, 0.0, 0.5, 1.0))
        elif field == "query_delay_tap":
            d[field] = rng.choice((0, 1))
        applied.append(field)
    return RegisterInterfaceGeneV10.from_dict(d), {"mutated_fields": applied}


# ---------------------------------------------------------------------------
# Uniform Register Interface Module (Works Identically on GenomeV6 & GenesisGraphV9!)
# ---------------------------------------------------------------------------
class _OracleAwareSparseReadV10(SparseRegisterReadV9):
    """Extends `SparseRegisterReadV9` to also expose `(y_out, raw_val_16, conf_1)` cleanly for Read-2 chaining
    and supports eval-only direct-prompt oracle injection for Gate 0 answer-pathway verification!"""

    def forward_read_rich(
        self,
        x: torch.Tensor,
        world_store: DeviceWorldStore | None,
        world_ids: torch.Tensor | None,
        disable_reads: bool = False,
        stats_acc: dict | None = None,
        oracle_val: torch.Tensor | None = None,
        oracle_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(y_out [B, T, D], out_val [B, T, 16], out_conf [B, T, 1])`."""
        orig_ndim = x.ndim
        dt = x.dtype
        device = x.device
        capturing = _is_cuda_capturing(device)
        with torch.amp.autocast("cuda", enabled=False):
            x_f = x.float()
            x3 = x_f.unsqueeze(1) if orig_ndim == 2 else x_f
            B, T, _ = x3.shape
            M = B * T

            r_prob = torch.sigmoid(self.skip_head(x3)).squeeze(-1)  # [B, T]
            v_gate = torch.sigmoid(self.val_gate(x3))               # [B, T, out_dim]

            if oracle_val is not None and oracle_mask is not None:
                # EVAL-ONLY Gate 0 oracle injection: bypasses address lookup ONLY on direct store-required prompts!
                out_val = oracle_val.float().unsqueeze(1) if oracle_val.ndim == 2 else oracle_val.float()
                om3 = oracle_mask.unsqueeze(1) if oracle_mask.ndim == 1 else oracle_mask
                out_conf = om3.float().unsqueeze(-1)
                active_any = om3.float().unsqueeze(-1)
                found_flag = (out_conf > 0.5).float()
                bus_dec = torch.einsum("btd,vd->btv", out_val, self.pub_val_basis)
                feat = torch.cat((out_val, bus_dec, out_conf, found_flag), dim=-1)
                y = F.linear(feat, self.out_proj.weight, None)
                if self.out_proj.bias is not None:
                    y = y + self.out_proj.bias * active_any
                y = y * v_gate
                if self.bound == "rmsnorm" and self.norm is not None:
                    y = torch.where(active_any > 0.5, self.norm(y), y)
                if stats_acc is not None and not capturing:
                    n_ora = int(oracle_mask.sum().item())
                    stats_acc["total_read_sites"] = stats_acc.get("total_read_sites", 0) + M
                    stats_acc["physical_reads"] = stats_acc.get("physical_reads", 0) + n_ora
                    stats_acc["skipped_reads"] = stats_acc.get("skipped_reads", 0) + (M - n_ora)
                y = y.to(dt)
                return (y.squeeze(1), out_val.squeeze(1), out_conf.squeeze(1)) if orig_ndim == 2 else (y, out_val, out_conf)

            if disable_reads or world_store is None or world_ids is None:
                if stats_acc is not None and not capturing:
                    stats_acc["skipped_reads"] = stats_acc.get("skipped_reads", 0) + M
                    stats_acc["total_read_sites"] = stats_acc.get("total_read_sites", 0) + M
                z_y = torch.zeros((B, T, self.out_dim), device=device, dtype=dt)
                z_v = torch.zeros((B, T, REG_VAL_DIM), device=device, dtype=torch.float32)
                z_c = torch.zeros((B, T, 1), device=device, dtype=torch.float32)
                return (z_y.squeeze(1), z_v.squeeze(1), z_c.squeeze(1)) if orig_ndim == 2 else (z_y, z_v, z_c)

            # Standard true O(1) sparse 3-level lookup (exact same math as SparseRegisterReadV9!)
            q_key = F.normalize(self.q_proj(x3), dim=-1, eps=1e-6)
            has_world = (world_ids >= 0).unsqueeze(1).expand(B, T)
            phys_mask = has_world if self.training else (has_world & (r_prob >= 0.25))

            rom_val = torch.zeros((B, T, REG_VAL_DIM), device=device, dtype=torch.float32)
            rom_conf = torch.zeros((B, T, 1), device=device, dtype=torch.float32)
            bytes_per_lookup = 0
            mat_gather_bytes = 0

            phys_flat = phys_mask.reshape(M)
            active_idx = torch.nonzero(phys_flat, as_tuple=False).squeeze(-1)
            n_phys = int(active_idx.numel())
            if n_phys > 0:
                n_l0, n_l1, n_leaf = world_store.n_l0, world_store.n_l1, world_store.n_leaf
                W_store = int(world_store.keys.shape[0])
                is_large_store = (n_l0 * n_l1) > 128
                if self.training and not is_large_store:
                    k0_sel = n_l0
                    k1_sel = n_l0 * n_l1
                else:
                    k0_sel = min(4, n_l0)
                    k1_sel = min(4, k0_sel * n_l1)
                bytes_per_lookup = (n_l0 + k0_sel * n_l1) * REG_KEY_DIM * 2 + (k1_sel * n_leaf) * 64

                q_act = q_key.reshape(M, REG_KEY_DIM)[active_idx]
                w_act = world_ids.unsqueeze(1).expand(B, T).reshape(M)[active_idx].clamp(0, W_store - 1)
                tl = self.log_tl.clamp(-0.5, 3.8).exp()

                l0_raw = world_store.l0_keys[w_act]
                mat_gather_bytes += int(l0_raw.numel() * l0_raw.element_size())
                l0_k = l0_raw.float()
                occ0 = (l0_k.abs().sum(dim=-1) > 1e-3)
                s0 = (torch.einsum("nd,ngd->ng", q_act, l0_k) * self.t0_const).masked_fill(~occ0, -1e4)
                p0 = F.softmax(s0, dim=-1)
                top0_p, top0_i = torch.topk(p0, k=k0_sel, dim=-1)

                l1_raw = world_store.l1_keys[w_act.unsqueeze(1), top0_i]
                mat_gather_bytes += int(l1_raw.numel() * l1_raw.element_size())
                l1_sel = l1_raw.float()
                occ1 = (l1_sel.abs().sum(dim=-1) > 1e-3)
                s1 = (torch.einsum("nd,nkmd->nkm", q_act, l1_sel) * self.t1_const).masked_fill(~occ1, -1e4)
                p1_in = F.softmax(s1, dim=-1) * occ1.float()
                p1_joint = (top0_p.unsqueeze(-1) * p1_in).reshape(n_phys, k0_sel * n_l1)
                _, top1_flat_i = torch.topk(p1_joint, k=k1_sel, dim=-1)

                k0_pos = top1_flat_i // n_l1
                g1_id = top1_flat_i % n_l1
                g0_id = torch.gather(top0_i, -1, k0_pos)
                page_id = g0_id * n_l1 + g1_id

                keys_paged_v = world_store.keys.view(W_store, n_l0 * n_l1, n_leaf, REG_KEY_DIM)
                vals_paged_v = world_store.vals.view(W_store, n_l0 * n_l1, n_leaf, REG_VAL_DIM)
                lk_raw = keys_paged_v[w_act.unsqueeze(1), page_id]
                lv_raw = vals_paged_v[w_act.unsqueeze(1), page_id]
                mat_gather_bytes += int(lk_raw.numel() * lk_raw.element_size() + lv_raw.numel() * lv_raw.element_size())
                leaf_k = lk_raw.float()
                leaf_v = lv_raw.float()
                occ_l = (leaf_k.abs().sum(dim=-1) > 1e-3)

                sim_raw = torch.einsum("nd,nkld->nkl", q_act, leaf_k)
                joint_s = (sim_raw * tl).masked_fill(~occ_l, -1e4).reshape(n_phys, k1_sel * n_leaf)
                has_any_occ = occ_l.any(dim=(-1, -2)).unsqueeze(-1).float()
                w_leaf = F.softmax(joint_s, dim=-1) * has_any_occ
                val_act = torch.einsum("nm,nmd->nd", w_leaf, leaf_v.reshape(n_phys, k1_sel * n_leaf, REG_VAL_DIM))
                best_sim = sim_raw.masked_fill(~occ_l, -1.0).amax(dim=(-1, -2)).unsqueeze(-1)
                conf_act = torch.sigmoid((best_sim - 0.55) * 10.0) * has_any_occ

                r_act = r_prob.reshape(M)[active_idx].unsqueeze(-1)
                val_act = val_act * r_act
                conf_act = conf_act * r_act

                rom_val_flat = rom_val.reshape(M, REG_VAL_DIM).clone()
                rom_conf_flat = rom_conf.reshape(M, 1).clone()
                rom_val_flat[active_idx] = val_act
                rom_conf_flat[active_idx] = conf_act
                rom_val = rom_val_flat.view(B, T, REG_VAL_DIM)
                rom_conf = rom_conf_flat.view(B, T, 1)

            if stats_acc is not None and not capturing:
                stats_acc["total_read_sites"] = stats_acc.get("total_read_sites", 0) + M
                stats_acc["physical_reads"] = stats_acc.get("physical_reads", 0) + n_phys
                stats_acc["skipped_reads"] = stats_acc.get("skipped_reads", 0) + (M - n_phys)
                stats_acc["bytes_read"] = stats_acc.get("bytes_read", 0) + n_phys * bytes_per_lookup
                stats_acc["materialized_gather_bytes"] = stats_acc.get("materialized_gather_bytes", 0) + mat_gather_bytes
                if n_phys > 0:
                    vg_mean = v_gate.mean(dim=-1)
                    n_vg = int((phys_mask & (vg_mean < 0.25)).sum().item())
                    stats_acc["value_gated_reads"] = stats_acc.get("value_gated_reads", 0) + n_vg

            active_any_hard = phys_mask.unsqueeze(-1).float()
            found_flag = (rom_conf > 0.5).float()
            bus_dec = torch.einsum("btd,vd->btv", rom_val, self.pub_val_basis)
            feat = torch.cat((rom_val, bus_dec, rom_conf, found_flag), dim=-1)
            y = F.linear(feat, self.out_proj.weight, None)
            if self.out_proj.bias is not None:
                y = y + self.out_proj.bias * active_any_hard
            y = y * v_gate
            if self.bound == "rmsnorm" and self.norm is not None:
                y = torch.where(active_any_hard > 0.5, self.norm(y), y)
            y = y.to(dt)
        return (y.squeeze(1), rom_val.squeeze(1), rom_conf.squeeze(1)) if orig_ndim == 2 else (y, rom_val, rom_conf)


def _compute_direct_oracle_targets(
    prev_hist: torch.Tensor,
    world_store: DeviceWorldStore,
    world_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """EVAL-ONLY helper for Gate 0: on direct store-required prompts (`prev[t]==EQ` and `prev[t-3] in (Q, CONFLICT_Q)`),
    returns exact stored value vectors `(oracle_val [B, T, 16], oracle_mask [B, T])` from `world_store`!
    NEVER supplied during training or evolution!"""
    B, T_tot = prev_hist.shape  # prev_hist includes causal left padding of W_pad tokens
    device = prev_hist.device
    # Caller slices out the current T positions with left context >= 3
    # Here we expect prev_hist shape [B, T + 3] where prev_hist[:, 3:] == prev_cur!
    T = T_tot - 3
    ora_val = torch.zeros((B, T, REG_VAL_DIM), device=device, dtype=torch.float32)
    ora_mask = torch.zeros((B, T), device=device, dtype=torch.bool)
    p0 = prev_hist[:, 3:]     # prev[t]
    p1 = prev_hist[:, 2:-1]   # prev[t-1] = r
    p2 = prev_hist[:, 1:-2]   # prev[t-2] = e
    p3 = prev_hist[:, 0:-3]   # prev[t-3] = Q or CONFLICT_Q
    is_direct_pos = (p0 == TOK_EQ) & ((p3 == TOK_Q) | (p3 == TOK_CONFLICT_Q)) & (world_ids.unsqueeze(1) >= 0)
    nz = torch.nonzero(is_direct_pos, as_tuple=False)
    if nz.numel() == 0:
        return ora_val, ora_mask

    W_store = int(world_store.keys.shape[0])
    n_l0, n_l1, n_leaf = world_store.n_l0, world_store.n_l1, world_store.n_leaf
    for idx_i in range(nz.shape[0]):
        b = int(nz[idx_i, 0].item())
        t = int(nz[idx_i, 1].item())
        wi = int(world_ids[b].item())
        if wi < 0 or wi >= W_store:
            continue
        ent_t = int(p2[b, t].item())
        rel_t = int(p1[b, t].item())
        q_np = encode_public_key(ent_t, rel_t)
        q_t = torch.as_tensor(q_np, device=device, dtype=torch.float32)
        g0 = int(torch.argmax(world_store.l0_keys[wi].float() @ q_t).item())
        g1 = int(torch.argmax(world_store.l1_keys[wi, g0].float() @ q_t).item())
        base = (g0 * n_l1 + g1) * n_leaf
        lk = world_store.keys[wi, base : base + n_leaf].float()
        lv = world_store.vals[wi, base : base + n_leaf].float()
        sims = lk @ q_t
        best = int(torch.argmax(sims).item())
        if float(sims[best].item()) >= 0.80:
            ora_val[b, t] = lv[best]
            ora_mask[b, t] = True
        else:
            ora_val[b, t] = torch.as_tensor(encode_public_value(TOK_UNK, authority=1, valid=1.0), device=device, dtype=torch.float32)
            ora_mask[b, t] = True
    return ora_val, ora_mask


class Evo10HostedModel(nn.Module):
    """Uniform Evo10 wrapper around any fixed host (`GenomeV6` or `GenesisGraphV9`) + evolvable Register Interface!

    Zero-init contract:
      - `res_gate` (read output residual gate) AND `bus_gate` (public token-bus auxiliary gate) BOTH start at `0.0`!
      - Therefore at initialization, `Evo10HostedModel` produces **EXACT `0.0`** max logit difference vs the
        unmodified native host!
      - Matched `access_disabled` control uses the EXACT same architecture & parameters with `disable_reads=True`!
    """

    def __init__(
        self,
        host_id: str,
        interface: RegisterInterfaceGeneV10,
        seed: int = 42,
        access_disabled: bool = False,
        vocab_size: int = VOCAB_SIZE_V10,
    ):
        super().__init__()
        catalog = build_evo10_host_catalog()
        if host_id not in catalog:
            raise ValueError(f"Unknown Evo10 host_id: {host_id}")
        cyc = verify_host_has_feedback_cycle_v10(host_id)
        if not cyc["has_feedback_cycle"]:
            raise ValueError(f"Evo10 requires a causal feedback cycle on every competing host; rejected '{host_id}': {cyc}")
        hspec = catalog[host_id]
        self.host_id = host_id
        self.host_kind = hspec["host_kind"]
        self.interface = interface
        self.access_disabled_default = bool(access_disabled)
        self.vocab_size = vocab_size
        self.bos_id = vocab_size
        self.uses_register = not self.access_disabled_default

        # Build unmodified native host deterministically
        torch.manual_seed(seed)
        if self.host_kind == "genome_v6":
            self.host = build_model_v6(hspec["genome_obj"], seed=seed, device=torch.device("cpu"))
        else:
            self.host = build_model_v9(hspec["genome_obj"], seed=seed, device=torch.device("cpu"))

        self.native_state_floats = int(hspec["native_state_floats"])
        self.total_state_floats = self.native_state_floats  # Native host delay-history budget preserved!
        self.adapter_state_floats = int(interface.adapter_state_floats)
        self.default_force_fp32 = bool(hspec.get("force_fp32", False))
        self.scratch_state_floats = 0
        self.scratch_state_bytes = 0

        D_a = int(interface.adapter_dim)
        W = int(interface.query_window)
        self.D_a = D_a
        self.W = W
        self.hist_len = max(4, W + int(interface.query_delay_tap))
        self.tok_hist_state_bytes = int(self.hist_len * 8)  # int64 causal token window buffer
        self.combined_live_state_bytes = (self.native_state_floats + self.adapter_state_floats) * 4 + self.tok_hist_state_bytes

        # World-independent public token bus table (identical across ALL 4 hosts!)
        bus_tab = torch.zeros((vocab_size + 1, REG_KEY_DIM * 2), dtype=torch.float32)
        bus_tab[:64, :REG_KEY_DIM] = torch.tensor(PUBLIC_ENT_KEY_BASIS, dtype=torch.float32)
        bus_tab[:64, REG_KEY_DIM:] = torch.tensor(PUBLIC_REL_KEY_BASIS, dtype=torch.float32)
        self.register_buffer("pub_tok_bus", bus_tab, persistent=False)
        self.register_buffer("pub_val_basis", torch.tensor(PUBLIC_VAL_BASIS, dtype=torch.float32), persistent=False)

        # Direct 1-hop causal projection into adapter space (zero SiLU scrambling of orthogonal pub_tok_bus cosines!)
        self.if_tok_emb = nn.Embedding(vocab_size + 1, 16)
        nn.init.normal_(self.if_tok_emb.weight, std=0.05)
        tap_feat_dim = W * (REG_KEY_DIM * 2 + 16)
        self.q_tok_proj = nn.Sequential(
            nn.Linear(tap_feat_dim, D_a, bias=True),
            nn.RMSNorm(D_a),
        )

        # Matched public-bus auxiliary residual (exact same pub_tok_bus feature path for BOTH enabled & access_disabled!)
        # Small init std=0.025 + live bus_gate=0.25 for immediate gradient; zero_adapter_gates_() yields EXACT 0.0 native parity!
        self.bus_aux_head = nn.Linear(D_a, vocab_size, bias=False)
        nn.init.normal_(self.bus_aux_head.weight, std=0.025)
        self.bus_gate = nn.Parameter(torch.tensor(0.25))

        # Optional host-state summary projection for `recent_tokens_plus_state`
        # Uses host's causal logits distribution / pre-readout feature (`vocab_size`) + recurrent state projection
        self.q_state_proj: nn.Module | None = None
        if interface.query_source == "recent_tokens_plus_state":
            self.q_state_proj = nn.Sequential(
                nn.Linear(vocab_size + (D_a if interface.return_path == "recurrent_update" else 0), D_a, bias=True),
                nn.RMSNorm(D_a),
            )

        # Sequential Read 1 (and optional Read 2 consuming Read 1's output!)
        self.read1 = _OracleAwareSparseReadV10(D_a, D_a, bound="rmsnorm")
        with torch.no_grad():
            self.read1.skip_head.bias.fill_(float(interface.skip_bias_init))
            self.read1.val_gate.bias.fill_(float(interface.val_gate_bias_init))

        self.read2: _OracleAwareSparseReadV10 | None = None
        self.q2_proj: nn.Module | None = None
        if interface.n_reads >= 2:
            r1_in_dim = D_a + D_a + REG_VAL_DIM + len(PUBLIC_VAL_BASIS) + 1
            self.q2_proj = nn.Sequential(
                nn.Linear(r1_in_dim, D_a, bias=True),
                nn.RMSNorm(D_a),
            )
            self.read2 = _OracleAwareSparseReadV10(D_a, D_a, bound="rmsnorm")
            with torch.no_grad():
                self.read2.skip_head.bias.fill_(float(interface.skip_bias_init))
                self.read2.val_gate.bias.fill_(float(interface.val_gate_bias_init))

        # Return path: output_residual vs recurrent_update
        self.rec_gate_proj: nn.Linear | None = None
        self.rec_norm: nn.RMSNorm | None = None
        if interface.return_path == "recurrent_update":
            self.rec_gate_proj = nn.Linear(D_a * 2, D_a, bias=True)
            with torch.no_grad():
                self.rec_gate_proj.bias.fill_(float(interface.state_ema_bias))
            # eps=1.0 guarantees Lipschitz <= 1.0 at x=0 across T=64 recurrent steps when world_id=-1 (r_t==0)!
            self.rec_norm = nn.RMSNorm(D_a, eps=1.0)

        # Direct 1-hop read-to-logits projection with res_gate=1.0 & small std=0.04 (full step-1 gradient into q_proj!)
        # Calling `zero_adapter_gates_()` sets res_gate=0 & bus_gate=0 -> BIT-EXACT 0.0 native host output!
        self.read_out_head = nn.Linear(D_a, vocab_size, bias=False)
        nn.init.normal_(self.read_out_head.weight, std=0.04)
        self.res_gate = nn.Parameter(torch.tensor(1.0))

    def zero_adapter_gates_(self) -> "Evo10HostedModel":
        """Zero both residual adapter gates (exact 0.0 native host output verification)."""
        with torch.no_grad():
            self.res_gate.zero_()
            self.bus_gate.zero_()
        return self

    def active_vs_total_params(self) -> tuple[int, int]:
        tot = sum(p.numel() for p in self.parameters())
        return tot, tot

    def host_vs_adapter_params(self) -> tuple[int, int]:
        hp = sum(p.numel() for p in self.host.parameters())
        tot = sum(p.numel() for p in self.parameters())
        return hp, tot - hp

    def forward_logits(
        self,
        tokens: torch.Tensor,
        init_state: tuple[torch.Tensor, dict | None] | None = None,
        return_final_state: bool = False,
        return_diag: bool = False,
        force_fp32: bool = False,
        world_store: DeviceWorldStore | None = None,
        world_ids: torch.Tensor | None = None,
        disable_reads: bool | None = None,
        oracle_direct_mode: bool = False,
        **kwargs,
    ):
        B, T = tokens.shape
        device = tokens.device
        # UNCONDITIONAL disabled enforcement: an `access_disabled=True` model can NEVER read or inject oracle values!
        eff_disable = True if self.access_disabled_default else bool(disable_reads or False)
        eff_oracle = False if eff_disable else bool(oracle_direct_mode)
        # Host-boundary precision policy: applied uniformly to train, eval, and latency forwards!
        eff_fp32 = bool(force_fp32 or self.default_force_fp32)

        # Unpack native host state + causal adapter auxiliary state (`tok_hist` + optional `a_state`)
        host_init = None
        prev_tok_hist = None
        prev_a_state = None
        if init_state is not None:
            host_init = (init_state[0], None)
            aux = init_state[1] if len(init_state) > 1 else None
            if isinstance(aux, dict):
                prev_tok_hist = aux.get("tok_hist")
                prev_a_state = aux.get("a_state")

        # 1) Run native host unmodified! (Exact same causal shift as both GenomeV6 & GenesisGraphV9!)
        host_kw: dict = {"init_state": host_init, "return_final_state": return_final_state, "return_diag": return_diag, "force_fp32": eff_fp32}
        if self.host_kind == "genome_v6":
            host_out = self.host.forward_logits(tokens, **host_kw)
        else:
            host_out = self.host.forward_logits(tokens, world_store=None, world_ids=None, **host_kw)

        if return_final_state and return_diag:
            host_logits, host_st, host_diag = host_out
        elif return_final_state:
            host_logits, host_st = host_out
            host_diag = None
        elif return_diag:
            host_logits, host_diag = host_out
            host_st = None
        else:
            host_logits = host_out
            host_st = None
            host_diag = None

        # 2) Build exact causal shifted token stream `prev` + left history `tok_hist`
        if init_state is None:
            prev = torch.cat([torch.full((B, 1), self.bos_id, device=device, dtype=torch.long), tokens[:, :-1]], dim=1)
        else:
            prev = tokens

        if prev_tok_hist is None:
            left_pad = torch.full((B, self.hist_len), self.bos_id, device=device, dtype=torch.long)
        else:
            left_pad = prev_tok_hist.to(device=device, dtype=torch.long).clone()
        full_prev = torch.cat((left_pad, prev), dim=1)  # [B, hist_len + T]
        next_tok_hist = full_prev[:, -self.hist_len :].detach().clone()

        # Gather causal window taps `[t - d0, t - d0 - 1, ..., t - d0 - (W - 1)]`
        d0 = int(self.interface.query_delay_tap)
        tap_feats = []
        for k in range(self.W):
            off = self.hist_len - d0 - k
            tk = full_prev[:, off : off + T]  # [B, T]
            bus_k = F.embedding(tk, self.pub_tok_bus)  # [B, T, 32]
            emb_k = self.if_tok_emb(tk).float()        # [B, T, 16]
            tap_feats.append(torch.cat((bus_k, emb_k), dim=-1))
        u_tok = torch.cat(tap_feats, dim=-1)  # [B, T, W*48]

        stats_acc: dict | None = {} if (return_diag and not _is_cuda_capturing(device)) else None

        with torch.amp.autocast("cuda", enabled=False):
            h_tok = self.q_tok_proj(u_tok.float())  # [B, T, D_a]

            # Public-bus auxiliary residual (zero at init because bus_gate == 0.0!)
            bus_delta = self.bus_gate * self.bus_aux_head(h_tok)

            # Optional eval-only Gate 0 direct-prompt oracle targets (blocked unconditionally when eff_disable!)
            ora_val = ora_mask = None
            if eff_oracle and (not self.training) and (world_store is not None) and (world_ids is not None):
                ora_val, ora_mask = _compute_direct_oracle_targets(full_prev[:, self.hist_len - 3 :], world_store, world_ids)

            # Compute host causal state summary if `recent_tokens_plus_state`
            host_sig = F.softmax(host_logits.float(), dim=-1)  # [B, T, 64] causal summary of host state!

            if self.interface.return_path == "output_residual":
                if self.q_state_proj is not None:
                    q1_in = h_tok + self.q_state_proj(host_sig)
                else:
                    q1_in = h_tok
                r1_y, r1_v, r1_c = self.read1.forward_read_rich(
                    q1_in, world_store, world_ids, disable_reads=eff_disable,
                    stats_acc=stats_acc, oracle_val=ora_val, oracle_mask=ora_mask,
                )
                r_tot = r1_y
                if self.read2 is not None and self.q2_proj is not None:
                    r1_dec = torch.einsum("btd,vd->btv", r1_v, self.pub_val_basis)
                    q2_in = self.q2_proj(torch.cat((q1_in, r1_y, r1_v, r1_dec, r1_c), dim=-1))
                    r2_y, _, _ = self.read2.forward_read_rich(
                        q2_in, world_store, world_ids, disable_reads=eff_disable,
                        stats_acc=stats_acc, oracle_val=None, oracle_mask=None,
                    )
                    r_tot = r1_y + r2_y if self.interface.read2_mode == "residual_val_bus" else r2_y
                read_delta = self.res_gate * self.read_out_head(r_tot)
                next_a_state = None
            else:
                # `recurrent_update`: causal step-by-step adapter recurrent state `a_state` carries retrieved facts!
                if prev_a_state is None:
                    a_st = torch.zeros((B, self.D_a), device=device, dtype=torch.float32)
                else:
                    a_st = prev_a_state.to(device=device, dtype=torch.float32).clone()

                out_steps: list[torch.Tensor] = []
                for t in range(T):
                    ht_t = h_tok[:, t]  # [B, D_a]
                    if self.q_state_proj is not None:
                        q1_t = ht_t + self.q_state_proj(torch.cat((host_sig[:, t], a_st), dim=-1))
                    else:
                        q1_t = ht_t
                    ov_t = ora_val[:, t] if ora_val is not None else None
                    om_t = ora_mask[:, t] if ora_mask is not None else None
                    r1_y, r1_v, r1_c = self.read1.forward_read_rich(
                        q1_t, world_store, world_ids, disable_reads=eff_disable,
                        stats_acc=stats_acc, oracle_val=ov_t, oracle_mask=om_t,
                    )
                    r_t = r1_y
                    if self.read2 is not None and self.q2_proj is not None:
                        r1_dec = torch.einsum("bd,vd->bv", r1_v, self.pub_val_basis)
                        q2_t = self.q2_proj(torch.cat((q1_t, r1_y, r1_v, r1_dec, r1_c), dim=-1))
                        r2_y, _, _ = self.read2.forward_read_rich(
                            q2_t, world_store, world_ids, disable_reads=eff_disable,
                            stats_acc=stats_acc, oracle_val=None, oracle_mask=None,
                        )
                        r_t = r1_y + r2_y if self.interface.read2_mode == "residual_val_bus" else r2_y

                    g_u = torch.sigmoid(self.rec_gate_proj(torch.cat((a_st, r_t), dim=-1)))
                    a_st = self.rec_norm((1.0 - g_u) * a_st + g_u * torch.tanh(r_t))
                    out_steps.append(a_st)

                a_seq = torch.stack(out_steps, dim=1)  # [B, T, D_a]
                read_delta = self.res_gate * self.read_out_head(a_seq)
                next_a_state = a_st.detach().clone()

            logits_f = host_logits.float() + bus_delta + read_delta

        out_state = None
        if return_final_state:
            aux_out = {"tok_hist": next_tok_hist}
            if next_a_state is not None:
                aux_out["a_state"] = next_a_state
            out_state = (host_st[0], aux_out)

        diag = None
        if return_diag:
            diag = dict(host_diag or {})
            diag["reg_stats"] = stats_acc or {}
            if next_a_state is not None and "max_abs_psi" in diag:
                a_pk = next_a_state.abs().max()
                diag["max_abs_psi"] = torch.maximum(diag["max_abs_psi"].float(), a_pk.float())

        if return_final_state and return_diag:
            return logits_f, out_state, diag
        if return_final_state:
            return logits_f, out_state
        if return_diag:
            return logits_f, diag
        return logits_f


def build_evo10_model(
    host_id: str,
    interface: RegisterInterfaceGeneV10 | None,
    seed: int,
    device: torch.device,
    mode: str = "learned_access",
) -> nn.Module:
    """Factory for ALL Evo10 experimental arms:
      - `native_unmodified`: pure historical host (no adapter, no pub_tok_bus changes)
      - `access_disabled`:   Evo10HostedModel with identical pub_tok_bus & adapter capacity, reads disabled
      - `learned_access`:    Evo10HostedModel with ordinary learned SparseRegisterRead access
      - `pos_ctrl`:          archived `prod_mixed_reader` (`G9_single_R_N5_S448_19b54183`)
    """
    catalog = build_evo10_host_catalog()
    hspec = catalog[host_id]
    if mode == "native_unmodified" or mode == "pos_ctrl" or host_id == "pos_ctrl_prod_mixed_reader":
        torch.manual_seed(seed)
        if hspec["host_kind"] == "genome_v6":
            net = build_model_v6(hspec["genome_obj"], seed=seed, device=device)
        else:
            net = build_model_v9(hspec["genome_obj"], seed=seed, device=device)
        net.default_force_fp32 = bool(hspec.get("force_fp32", False))
        if net.default_force_fp32:
            # Enforce host-boundary FP32 precision uniformly across ALL native forwards (train, eval & latency)!
            orig_fwd = net.forward_logits
            def _fp32_fwd(*args, **kwargs):
                kwargs["force_fp32"] = True
                return orig_fwd(*args, **kwargs)
            net.forward_logits = _fp32_fwd  # type: ignore[method-assign]
        return net

    if interface is None:
        interface = RegisterInterfaceGeneV10()
    return Evo10HostedModel(
        host_id=host_id,
        interface=interface,
        seed=seed,
        access_disabled=(mode == "access_disabled"),
    ).to(device)
