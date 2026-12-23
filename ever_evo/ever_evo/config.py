"""Configurable policies, hardware targets, seed namespaces, researcher settings, and registries for Ever_Evo.

Introducing a new operation, host, task, research policy, or hardware target requires only
configuration / registry registration -- never forking another Evo runner.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Strict Local-Only Endpoint Validation (Exact Hostname Parsing, Zero Cloud Fallback!)
# ---------------------------------------------------------------------------
LOCAL_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})


def validate_local_endpoint_url(url: str, *, allow_remote_hosts: bool = False) -> str:
    """Strictly parse and validate that a researcher endpoint URL targets loopback only.

    Rejects non-loopback lookalikes such as `http://localhost.invalid/v1`, userinfo tricks
    (`http://localhost@evil.com/v1`), or non-HTTP(S) schemes.
    """
    raw = str(url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"Refusing researcher endpoint '{raw}': unsupported scheme '{parsed.scheme}'")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"Refusing researcher endpoint '{raw}': URL credentials/userinfo forbidden")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"Refusing researcher endpoint '{raw}': missing hostname")
    if not allow_remote_hosts and host not in LOCAL_LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing non-local researcher endpoint '{raw}' (parsed host='{host}'; "
            f"cloud fallback is strictly forbidden; set allow_remote_hosts=True only for private LAN servers)."
        )
    return raw


# ---------------------------------------------------------------------------
# Immutable Dataset Seed Namespace Allocations & Protected Holdout Guards
# ---------------------------------------------------------------------------
# Matches `scripts/evo_v10_worlds.py` (`EVO10_SPLIT_BASES`) and `evo_v8` sealed test ranges.
EVO10_KNOWN_SPLIT_BASES: dict[str, int] = {
    "train": 1_200_000,
    "smoke": 1_200_000,
    "dev": 1_230_000,
    "test": 1_260_000,
}

# Half-open `[start, end)` integer seed intervals strictly off-limits to Ever_Evo dev/smoke/disposable!
PROTECTED_SEED_RANGES: dict[str, tuple[int, int]] = {
    "evo8_final_test_sealed": (80_000, 120_000),
    "evo10_train_and_smoke": (1_200_000, 1_230_000),
    "evo10_dev_original": (1_230_000, 1_260_000),
    "evo10_test_sealed_and_transfer": (1_260_000, 2_000_000),  # Includes 1,260,000 + 180,000 = 1,440,000!
}

# Dedicated disjoint Ever_Evo namespaces `[start, end)` by `(project, purpose/split)`!
EVER_EVO_SEED_NAMESPACES: dict[str, tuple[int, int]] = {
    "ever_evo:smoke": (3_100_000, 3_600_000),
    "ever_evo:dev": (4_100_000, 5_600_000),
    "ever_evo:disposable": (6_100_000, 6_600_000),
    "ever_evo:feedback_probe": (7_100_000, 7_600_000),
    "ever_evo:legacy_smoke": (8_100_000, 8_600_000),
    "ever_evo:legacy_dev": (9_100_000, 10_600_000),
}

EVER_EVO_EVAL_PROTOCOL_VERSION = "ever_evo_eval_v2_ref_scorer"
LEGACY_QUARANTINED_PROTOCOL_VERSION = "ever_evo_eval_v1_compact"


def build_eval_protocol_contract(
    *,
    split: str,
    steps: int,
    batch_size: int,
    eval_n: int,
    arena_mix: str = "v5_reasoning",
    eval_protocol_version: str = EVER_EVO_EVAL_PROTOCOL_VERSION,
    optimizer: str = "adamw_wd0.01_clip1.0",
    precision: str = "auto",
    world_policy: str = "ever_evo_disjoint_v2",
) -> dict[str, Any]:
    """Frozen comparability contract for grouping confirmations, mining, and cross-host promotion."""
    core = {
        "eval_protocol_version": str(eval_protocol_version),
        "split": str(split),
        "arena_mix": str(arena_mix),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "eval_n": int(eval_n),
        "optimizer": str(optimizer),
        "precision": str(precision),
        "world_policy": str(world_policy),
    }
    return {**core, "protocol_fingerprint": canonical_sha256(core)}


def protocol_fingerprint_from_dict(proto: dict[str, Any] | None) -> str:
    """Always recompute comparability fingerprint directly from observed protocol fields.

    Never short-circuits on a pre-stored `protocol_fingerprint` so drifted or tampered fields
    cannot survive behind a stale cached hash!
    """
    if not isinstance(proto, dict) or not proto:
        return "unknown_protocol"
    core = {
        "eval_protocol_version": str(proto.get("eval_protocol_version", "unknown")),
        "split": str(proto.get("split", "unknown")),
        "arena_mix": str(proto.get("arena_mix", "v5_reasoning")),
        "steps": int(proto.get("steps", 0)),
        "batch_size": int(proto.get("batch_size", 0)),
        "eval_n": int(proto.get("eval_n", 0)),
        "optimizer": str(proto.get("optimizer", "adamw_wd0.01_clip1.0")),
        "precision": str(proto.get("precision", "auto")),
        "world_policy": str(proto.get("world_policy", "ever_evo_disjoint_v2")),
    }
    return canonical_sha256(core)


def verify_protocol_consistency(
    observed_proto: dict[str, Any] | None,
    planned_proto: dict[str, Any] | None,
    *,
    require_live_fields: bool = False,
    expected_seed_offset: int | None = None,
    raw_observed_proto: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Recompute observed protocol identity and verify consistency against supplied, raw, seed_offset & planned contracts."""
    obs = dict(observed_proto or {})
    raw_obs = dict(raw_observed_proto) if raw_observed_proto is not None else obs
    supplied_fp = str(raw_obs.get("protocol_fingerprint") or obs.get("protocol_fingerprint") or "").strip()
    recomputed_obs_fp = protocol_fingerprint_from_dict(obs)
    planned_fp = protocol_fingerprint_from_dict(planned_proto) if planned_proto else ""
    errors: list[str] = []

    if require_live_fields:
        # Check mandatory live fields strictly on the RAW worker result BEFORE any planned backfill!
        for req_k in ("eval_protocol_version", "split", "steps", "batch_size", "eval_n", "stream_hash"):
            if raw_obs.get(req_k) in (None, "", 0):
                errors.append(f"missing_mandatory_protocol_field:{req_k}")
        if raw_obs.get("seed_offset") is None or raw_obs.get("seed_offset") == "":
            errors.append("missing_mandatory_protocol_field:seed_offset")
    if expected_seed_offset is not None:
        raw_so = raw_obs.get("seed_offset")
        if raw_so is None or raw_so == "":
            if require_live_fields and "missing_mandatory_protocol_field:seed_offset" not in errors:
                errors.append("missing_mandatory_protocol_field:seed_offset")
        else:
            try:
                obs_off = int(raw_so)
            except (TypeError, ValueError):
                errors.append(f"invalid_seed_offset:{raw_so!r}")
            else:
                if obs_off != int(expected_seed_offset):
                    errors.append(f"seed_offset_mismatch:planned={int(expected_seed_offset)}!=observed={obs_off}")
    if supplied_fp and supplied_fp != recomputed_obs_fp:
        errors.append(f"supplied_fingerprint_mismatch:supplied={supplied_fp[:12]}!=recomputed={recomputed_obs_fp[:12]}")
    if planned_fp and recomputed_obs_fp != planned_fp:
        diffs = {
            k: {"planned": (planned_proto or {}).get(k), "observed": obs.get(k)}
            for k in ("eval_protocol_version", "split", "arena_mix", "steps", "batch_size", "eval_n", "optimizer", "precision", "world_policy")
            if (planned_proto or {}).get(k) != obs.get(k)
        }
        errors.append(f"planned_protocol_drift:planned={planned_fp[:12]}!=observed={recomputed_obs_fp[:12]}:{diffs}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "observed_fingerprint": recomputed_obs_fp,
        "planned_fingerprint": planned_fp,
    }


def _parse_unit_prob(raw: Any) -> tuple[bool, float | None]:
    if isinstance(raw, bool) or raw is None:
        return False, None
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return False, None
    if not (v == v) or abs(v) == float("inf") or v < 0.0 or v > 1.0:
        return False, None
    return True, v


def extract_hop2_cf_scores(probe: dict[str, Any] | None) -> dict[str, Any]:
    """Single validated extractor for Evo10 / Ever_Evo two-hop counterfactual probe results.

    Supports:
      - Primary stock evaluator nested schema (`evo_v10_worker.eval_second_hop_counterfactual_v10`):
            `probe["hop1_only_cf"]["both_correct_frac"]` and `probe["hop2_only_cf"]["both_correct_frac"]`
      - Explicitly identified legacy flat schema:
            `probe["hop1_cf_both_correct_frac"]` and `probe["hop2_cf_both_correct_frac"]`

    Strictly separates `missing`, `invalid`, and `conflict` from true `0.0`!
    """
    if not isinstance(probe, dict) or not probe:
        return {
            "valid": False,
            "status": "missing",
            "source": "none",
            "hop1_cf_both": None,
            "hop2_cf_both": None,
            "hop1_n_pairs": 0,
            "hop2_n_pairs": 0,
            "error": "",
        }

    h1_nested_obj = probe.get("hop1_only_cf")
    h2_nested_obj = probe.get("hop2_only_cf")
    has_nested_any = isinstance(h1_nested_obj, dict) or isinstance(h2_nested_obj, dict)
    has_flat_any = ("hop1_cf_both_correct_frac" in probe) or ("hop2_cf_both_correct_frac" in probe)

    if not has_nested_any and not has_flat_any:
        return {
            "valid": False,
            "status": "missing",
            "source": "none",
            "hop1_cf_both": None,
            "hop2_cf_both": None,
            "hop1_n_pairs": 0,
            "hop2_n_pairs": 0,
            "error": "",
        }

    nested_vals: tuple[float, float] | None = None
    h1_pairs = 0
    h2_pairs = 0
    if has_nested_any:
        if not (isinstance(h1_nested_obj, dict) and isinstance(h2_nested_obj, dict)):
            return {
                "valid": False,
                "status": "invalid",
                "source": "nested",
                "hop1_cf_both": None,
                "hop2_cf_both": None,
                "hop1_n_pairs": 0,
                "hop2_n_pairs": 0,
                "error": "incomplete_nested_hop2_cf_probe",
            }
        ok1, v1 = _parse_unit_prob(h1_nested_obj.get("both_correct_frac"))
        ok2, v2 = _parse_unit_prob(h2_nested_obj.get("both_correct_frac"))
        if not (ok1 and ok2 and v1 is not None and v2 is not None):
            return {
                "valid": False,
                "status": "invalid",
                "source": "nested",
                "hop1_cf_both": None,
                "hop2_cf_both": None,
                "hop1_n_pairs": 0,
                "hop2_n_pairs": 0,
                "error": "nonfinite_or_out_of_range_nested_hop2_cf",
            }
        nested_vals = (v1, v2)
        try:
            h1_pairs = int(h1_nested_obj.get("n_pairs", 0) or 0)
            h2_pairs = int(h2_nested_obj.get("n_pairs", 0) or 0)
        except (TypeError, ValueError):
            h1_pairs, h2_pairs = 0, 0

    flat_vals: tuple[float, float] | None = None
    if has_flat_any:
        ok1f, v1f = _parse_unit_prob(probe.get("hop1_cf_both_correct_frac"))
        ok2f, v2f = _parse_unit_prob(probe.get("hop2_cf_both_correct_frac"))
        if not (ok1f and ok2f and v1f is not None and v2f is not None):
            return {
                "valid": False,
                "status": "invalid",
                "source": "legacy_flat",
                "hop1_cf_both": None,
                "hop2_cf_both": None,
                "hop1_n_pairs": h1_pairs,
                "hop2_n_pairs": h2_pairs,
                "error": "nonfinite_or_out_of_range_legacy_flat_hop2_cf",
            }
        flat_vals = (v1f, v2f)

    if nested_vals is not None and flat_vals is not None:
        if abs(nested_vals[0] - flat_vals[0]) > 1e-6 or abs(nested_vals[1] - flat_vals[1]) > 1e-6:
            return {
                "valid": False,
                "status": "conflict",
                "source": "nested_and_legacy_flat",
                "hop1_cf_both": None,
                "hop2_cf_both": None,
                "hop1_n_pairs": h1_pairs,
                "hop2_n_pairs": h2_pairs,
                "error": f"nested_vs_flat_conflict:nested={nested_vals}!=flat={flat_vals}",
            }
        return {
            "valid": True,
            "status": "ok_nested",
            "source": "nested",
            "hop1_cf_both": round(nested_vals[0], 6),
            "hop2_cf_both": round(nested_vals[1], 6),
            "hop1_n_pairs": h1_pairs,
            "hop2_n_pairs": h2_pairs,
            "error": "",
        }

    if nested_vals is not None:
        return {
            "valid": True,
            "status": "ok_nested",
            "source": "nested",
            "hop1_cf_both": round(nested_vals[0], 6),
            "hop2_cf_both": round(nested_vals[1], 6),
            "hop1_n_pairs": h1_pairs,
            "hop2_n_pairs": h2_pairs,
            "error": "",
        }

    assert flat_vals is not None
    return {
        "valid": True,
        "status": "ok_legacy_flat",
        "source": "legacy_flat",
        "hop1_cf_both": round(flat_vals[0], 6),
        "hop2_cf_both": round(flat_vals[1], 6),
        "hop1_n_pairs": h1_pairs,
        "hop2_n_pairs": h2_pairs,
        "error": "",
    }


def _ranges_overlap(a0: int, a1: int, b0: int, b1: int) -> bool:
    return max(int(a0), int(b0)) < min(int(a1), int(b1))


def validate_derived_seeds_disjoint(
    split: str,
    seed_offset: int,
    *,
    purpose: str | None = None,
    derived_span: int = 1000,
    legacy_seed_offset: int | None = None,
) -> dict[str, Any]:
    """Verify ALL derived world, swap, hop2, and legacy seeds are strictly disjoint from EVERY protected range.

    Raises `ValueError` immediately BEFORE any dataset or world store is instantiated!
    """
    sp = str(split)
    if sp == "test":
        raise ValueError("Refusing to instantiate split='test' inside Ever_Evo discovery/dev pipeline (sealed holdout!)")
    if sp not in EVO10_KNOWN_SPLIT_BASES:
        raise ValueError(f"Unknown split '{sp}'")

    base_know = int(EVO10_KNOWN_SPLIT_BASES[sp]) + int(seed_offset)
    end_know = base_know + max(1, int(derived_span))
    eff_leg_off = int(legacy_seed_offset) if legacy_seed_offset is not None else ((8_100_000 if sp == "smoke" else 9_100_000) + int(seed_offset) - (3_100_000 - EVO10_KNOWN_SPLIT_BASES["smoke"] if sp == "smoke" else 4_100_000 - EVO10_KNOWN_SPLIT_BASES["dev"]))
    # Normalize legacy base deterministically so it never falls near historical 160k/860k/80k
    if legacy_seed_offset is None:
        leg_ns = EVER_EVO_SEED_NAMESPACES["ever_evo:legacy_smoke" if sp == "smoke" else "ever_evo:legacy_dev"]
        know_ns = EVER_EVO_SEED_NAMESPACES["ever_evo:smoke" if sp == "smoke" else "ever_evo:dev"]
        rel = base_know - know_ns[0]
        eff_leg_off = leg_ns[0] + (rel if rel >= 0 else abs(int(seed_offset)))
    end_leg = eff_leg_off + max(1, int(derived_span))

    for pname, (p0, p1) in PROTECTED_SEED_RANGES.items():
        if _ranges_overlap(base_know, end_know, p0, p1):
            raise ValueError(
                f"Seed namespace collision detected! Derived knowledge seeds [{base_know}, {end_know}) "
                f"(split='{sp}', seed_offset={seed_offset}) overlap protected allocation '{pname}' [{p0}, {p1})!"
            )
        if _ranges_overlap(eff_leg_off, end_leg, p0, p1):
            raise ValueError(
                f"Seed namespace collision detected! Derived legacy seeds [{eff_leg_off}, {end_leg}) "
                f"overlap protected allocation '{pname}' [{p0}, {p1})!"
            )

    if purpose is not None:
        ns_key = f"ever_evo:{purpose}"
        if ns_key not in EVER_EVO_SEED_NAMESPACES:
            raise ValueError(f"Unknown Ever_Evo seed namespace purpose '{purpose}'")
        ns0, ns1 = EVER_EVO_SEED_NAMESPACES[ns_key]
        if not (ns0 <= base_know and end_know <= ns1):
            raise ValueError(
                f"Derived knowledge seeds [{base_know}, {end_know}) exceed allocated namespace "
                f"'{ns_key}' [{ns0}, {ns1})!"
            )

    return {
        "split": sp,
        "seed_offset": int(seed_offset),
        "knowledge_range": [base_know, end_know],
        "legacy_range": [eff_leg_off, end_leg],
        "disjoint_from_all_protected": True,
    }


def allocate_ever_evo_seed_offset(
    split: str,
    *,
    purpose: str | None = None,
    slot_index: int = 0,
    stride: int = 1000,
) -> int:
    """Allocate a deterministic, verified-disjoint `seed_offset` for `build_knowledge_suite_v10(split=split)`.

    Ensures `EVO10_KNOWN_SPLIT_BASES[split] + seed_offset` lands strictly inside Ever_Evo's immutable
    namespace and NEVER overlaps Evo10 dev/test (`1_440_000`) or Evo8 `final_test`!
    """
    sp = str(split)
    eff_purpose = str(purpose or ("smoke" if sp == "smoke" else "dev"))
    ns_key = f"ever_evo:{eff_purpose}"
    if ns_key not in EVER_EVO_SEED_NAMESPACES:
        raise ValueError(f"Unknown Ever_Evo seed purpose '{eff_purpose}'")
    if sp not in EVO10_KNOWN_SPLIT_BASES:
        raise ValueError(f"Unsupported split '{sp}'")
    ns0, ns1 = EVER_EVO_SEED_NAMESPACES[ns_key]
    slot = max(0, int(slot_index))
    target_base = ns0 + slot * int(stride)
    if target_base + int(stride) > ns1:
        raise ValueError(
            f"Seed slot_index={slot} (stride={stride}) exhausted immutable namespace '{ns_key}' [{ns0}, {ns1})"
        )
    seed_offset = target_base - int(EVO10_KNOWN_SPLIT_BASES[sp])
    validate_derived_seeds_disjoint(sp, seed_offset, purpose=eff_purpose, derived_span=stride)
    return int(seed_offset)


# ---------------------------------------------------------------------------
# Policies & Configuration Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CampaignPolicy:
    """Configurable architectural eligibility constraints for a research campaign."""
    name: str = "ever_evo_campaign_v2"
    eval_protocol_version: str = EVER_EVO_EVAL_PROTOCOL_VERSION
    require_feedback_cycle: bool = True
    require_reachable_external_read: bool = True
    allow_learned_skipping: bool = True
    exempt_disabled_controls: bool = True
    exempt_historical_controls: bool = True
    max_nodes: int = 24
    max_state_floats: int = 4096
    max_params: int = 25_000_000
    reference_tps: float = 250_000.0
    fast_niche_tps: float = 800_000.0
    preserve_slower_discoveries: bool = True
    require_fresh_weights_for_comparison: bool = True
    max_founder_share: float = 0.50
    enable_markov_prior: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CampaignPolicy":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass(frozen=True)
class BudgetPolicy:
    """Configurable compute, exploration floor, AI trial cap, and review cadence policy.

    All `*_gpu_seconds` limits are measured in `budget_unit="worker_lane_seconds"` (the exact sum
    of per-job active GPU/worker seconds across concurrent lanes; physical GPU-seconds are also
    reported alongside lane-seconds in budget summaries and journals).
    """
    budget_unit: str = "worker_lane_seconds"
    total_search_gpu_seconds: float = 36_000.0          # 10 worker-lane-hours default rolling window
    budget_window_seconds: float = 86_400.0             # 24-hour rolling wall-clock window
    min_exploration_gpu_frac: float = 0.15              # Protect >= 15% strictly for independent exploration
    max_ai_trial_gpu_frac: float = 0.10                 # Cap AI-requested trials at <= 10% (incl. controls & retries)
    reserve_ai_review_room: bool = True                 # Protect 10% AI review room from being exhausted by search buckets
    charge_controls_and_retries: bool = True
    review_trigger_new_evals: int = 24                  # Trigger automatic review after 24 new evals (reachable within budget!)
    review_trigger_hours: float = 6.0
    review_trigger_budget_frac: float = 0.25            # Or once 25% of search budget is consumed
    max_ai_tokens_per_review: int = 384_000             # Covers multi-candidate DeepSeek tournament + critic + revision on local GPUs 0-3
    max_ai_retries: int = 2
    max_ai_revisions: int = 1
    max_trial_jobs_per_proposal: int = 12
    allow_unbounded_budget: bool = False

    @property
    def ai_trial_cap_gpu_seconds(self) -> float:
        return float(self.total_search_gpu_seconds * self.max_ai_trial_gpu_frac)

    @property
    def min_exploration_gpu_seconds(self) -> float:
        return float(self.total_search_gpu_seconds * self.min_exploration_gpu_frac)

    @property
    def non_exploration_cap_gpu_seconds(self) -> float:
        """Maximum GPU-seconds consumable by non-exploration buckets while protecting the >=15% exploration floor."""
        return float(self.total_search_gpu_seconds * max(0.0, 1.0 - self.min_exploration_gpu_frac))

    @property
    def non_ai_search_cap_gpu_seconds(self) -> float:
        """Maximum GPU-seconds consumable by non-AI buckets when `reserve_ai_review_room=True`."""
        if not self.reserve_ai_review_room:
            return float(self.total_search_gpu_seconds)
        return float(self.total_search_gpu_seconds * max(0.0, 1.0 - self.max_ai_trial_gpu_frac))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BudgetPolicy":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass(frozen=True)
class ResearcherConfig:
    """Local Neural Mechanic endpoint configuration (NEVER silently sends data to a cloud model!)."""
    mode: str = "scripted"                              # "scripted" | "live_local"
    base_url: str = "http://localhost:8001/v1"          # Local DeepSeek V4.1 Flash 1214 server on H200 host
    model_id: str | None = None                         # Discovered dynamically via GET /v1/models when None
    api_key: str = "local-none"                         # Local vLLM/SGLang dummy key; never cloud
    timeout_seconds: float = 240.0
    temperature: float = 0.2
    max_tokens: int = 8192                              # Allows reasoning tokens + complete JSON blueprint without truncation!
    prompt_version: str = "neural_mechanic_v2"
    allow_remote_hosts: bool = False                    # Strictly reject non-localhost URLs unless explicitly opted in
    enable_alien_scout: bool = False                    # Opt-in per-round Alien Mechanism Scout -> mechanism_vault (GPUs 0-3)
    scout_max_bookmarks_per_round: int = 2              # Max new alien bookmarks per round
    scout_timeout_seconds: float = 90.0                 # Non-blocking short timeout for per-round Scout calls
    tournament_candidates: int = 1                      # 1 = classic 2-pass; 3 = multi-lens CPU-verified tournament on local GPUs 0-3
    enable_postmortem_lessons: bool = False             # Opt-in post-mortem autopsy -> research_lessons after completed AI trials

    def validate_local_only(self) -> None:
        validate_local_endpoint_url(self.base_url, allow_remote_hosts=self.allow_remote_hosts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ResearcherConfig":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass(frozen=True)
class HardwareTarget:
    """Named hardware profile (allows adding new machines without forking runners)."""
    name: str = "cpu_dev"
    device_kind: str = "cpu"                            # "cpu" | "cuda"
    allowed_gpu_slots: tuple[int, ...] = ()             # e.g. (4, 5, 6, 7) on shared 8x H200
    forbidden_gpu_slots: tuple[int, ...] = (0, 1, 2, 3) # Reserved slots on 8-GPU shared host
    concurrent_jobs_per_gpu: int = 1
    retime_finalists_solo: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["allowed_gpu_slots"] = list(self.allowed_gpu_slots)
        d["forbidden_gpu_slots"] = list(self.forbidden_gpu_slots)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HardwareTarget":
        return cls(
            name=str(d.get("name", "cpu_dev")),
            device_kind=str(d.get("device_kind", "cpu")),
            allowed_gpu_slots=tuple(int(x) for x in d.get("allowed_gpu_slots", ())),
            forbidden_gpu_slots=tuple(int(x) for x in d.get("forbidden_gpu_slots", (0, 1, 2, 3))),
            concurrent_jobs_per_gpu=max(1, int(d.get("concurrent_jobs_per_gpu", 1))),
            retime_finalists_solo=bool(d.get("retime_finalists_solo", True)),
        )


@dataclass(frozen=True)
class PromotionPolicy:
    """Automated evidence policy governing blueprint lifecycle promotion."""
    min_independent_hosts_general: int = 2
    min_independent_families_general: int = 2
    min_complete_seeds: int = 2
    min_primary_delta: float = 0.015                    # >= +1.5 pp paired gain over matched control
    max_legacy_regression: float = 0.020                # <= 2.0 pp legacy drop vs matched control
    min_swap_both_if_external: float = 0.15             # Required external paired BOTH when external reads are active!
    max_unchanged_flip_rate: float = 0.35
    specialist_min_primary_delta: float = 0.025         # Single-host reproducible gain -> specialist

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PromotionPolicy":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass(frozen=True)
class EverEvoConfig:
    """Top-level immutable + operational configuration for an Ever_Evo workspace."""
    workspace_dir: str
    journal_mode: str = "offline_demo"                  # "offline_demo" | "live" (strictly separated!)
    campaign: CampaignPolicy = field(default_factory=CampaignPolicy)
    budget: BudgetPolicy = field(default_factory=BudgetPolicy)
    researcher: ResearcherConfig = field(default_factory=ResearcherConfig)
    hardware: HardwareTarget = field(default_factory=HardwareTarget)
    promotion: PromotionPolicy = field(default_factory=PromotionPolicy)
    arena_mix: str = "v5_reasoning"
    default_steps: int = 1800
    default_batch_size: int = 128
    default_seeds: tuple[int, ...] = (6101, 6102)
    lease_ttl_seconds: float = 1800.0

    def validate_mode_compatibility(self) -> None:
        if self.journal_mode not in ("offline_demo", "live"):
            raise ValueError(f"Invalid journal_mode '{self.journal_mode}'; expected 'offline_demo' or 'live'")
        if self.journal_mode == "live" and self.researcher.mode == "scripted":
            raise ValueError(
                "Refusing researcher.mode='scripted' with journal_mode='live': "
                "scripted offline doubles may NEVER write to live research journals!"
            )
        if self.researcher.mode == "live_local":
            self.researcher.validate_local_only()

    def db_path(self) -> Path:
        fname = "ever_evo_offline_demo.sqlite" if self.journal_mode == "offline_demo" else "ever_evo_live.sqlite"
        return Path(self.workspace_dir) / fname

    def config_path(self) -> Path:
        fname = "config_offline_demo.json" if self.journal_mode == "offline_demo" else "config_live.json"
        return Path(self.workspace_dir) / fname

    def journal_path(self) -> Path:
        fname = "RESEARCH_JOURNAL_OFFLINE_DEMO.md" if self.journal_mode == "offline_demo" else "RESEARCH_JOURNAL_LIVE.md"
        return Path(self.workspace_dir) / fname

    def stream_cache_dir(self) -> Path:
        dname = "stream_cache_offline_demo" if self.journal_mode == "offline_demo" else "stream_cache_live"
        return Path(self.workspace_dir) / dname

    def immutable_policy_sha256(self) -> str:
        """Hash of immutable campaign/promotion/protocol settings verified on resume."""
        return canonical_sha256({
            "journal_mode": self.journal_mode,
            "campaign": self.campaign.to_dict(),
            "promotion": self.promotion.to_dict(),
            "arena_mix": self.arena_mix,
            "default_seeds": list(self.default_seeds),
        })

    def to_dict(self) -> dict[str, Any]:
        return {
            "workspace_dir": str(self.workspace_dir),
            "journal_mode": str(self.journal_mode),
            "campaign": self.campaign.to_dict(),
            "budget": self.budget.to_dict(),
            "researcher": self.researcher.to_dict(),
            "hardware": self.hardware.to_dict(),
            "promotion": self.promotion.to_dict(),
            "arena_mix": str(self.arena_mix),
            "default_steps": int(self.default_steps),
            "default_batch_size": int(self.default_batch_size),
            "default_seeds": list(self.default_seeds),
            "lease_ttl_seconds": float(self.lease_ttl_seconds),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EverEvoConfig":
        return cls(
            workspace_dir=str(d["workspace_dir"]),
            journal_mode=str(d.get("journal_mode", "offline_demo")),
            campaign=CampaignPolicy.from_dict(d.get("campaign", {})),
            budget=BudgetPolicy.from_dict(d.get("budget", {})),
            researcher=ResearcherConfig.from_dict(d.get("researcher", {})),
            hardware=HardwareTarget.from_dict(d.get("hardware", {})),
            promotion=PromotionPolicy.from_dict(d.get("promotion", {})),
            arena_mix=str(d.get("arena_mix", "v5_reasoning")),
            default_steps=int(d.get("default_steps", 1800)),
            default_batch_size=int(d.get("default_batch_size", 128)),
            default_seeds=tuple(int(x) for x in d.get("default_seeds", (6101, 6102))),
            lease_ttl_seconds=float(d.get("lease_ttl_seconds", 1800.0)),
        )

    def save(self, path: Path | None = None) -> Path:
        out_p = Path(path) if path is not None else self.config_path()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_suffix(out_p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        tmp.replace(out_p)
        return out_p

    @classmethod
    def load(cls, path: Path) -> "EverEvoConfig":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


# Built-in hardware presets (extensible without forking runners!)
HARDWARE_PRESETS: dict[str, HardwareTarget] = {
    "cpu_dev": HardwareTarget(name="cpu_dev", device_kind="cpu", allowed_gpu_slots=(), concurrent_jobs_per_gpu=1),
    "rtx5000_dev": HardwareTarget(name="rtx5000_dev", device_kind="cuda", allowed_gpu_slots=(0,), forbidden_gpu_slots=(), concurrent_jobs_per_gpu=2),
    "h200_4gpu_shared": HardwareTarget(
        name="h200_4gpu_shared",
        device_kind="cuda",
        allowed_gpu_slots=(4, 5, 6, 7),
        forbidden_gpu_slots=(0, 1, 2, 3),
        concurrent_jobs_per_gpu=2,
        retime_finalists_solo=True,
    ),
}
