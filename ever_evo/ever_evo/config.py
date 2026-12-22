"""Configurable policies, hardware targets, researcher settings, and registries for Ever_Evo.

Introducing a new operation, host, task, research policy, or hardware target requires only
configuration / registry registration — never forking another Evo runner.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CampaignPolicy:
    """Configurable architectural eligibility constraints for a research campaign."""
    name: str = "ever_evo_campaign_v1"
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CampaignPolicy":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass(frozen=True)
class BudgetPolicy:
    """Provisional configurable compute, exploration, AI trial, and review cadence defaults."""
    total_search_gpu_seconds: float = 36_000.0          # 10 GPU-hours default window
    min_exploration_gpu_frac: float = 0.15              # Protect >= 15% for independent exploration
    max_ai_trial_gpu_frac: float = 0.10                 # Cap AI-requested trials at <= 10% (incl. controls & retries)
    charge_controls_and_retries: bool = True
    review_trigger_new_evals: int = 5000
    review_trigger_hours: float = 6.0
    max_ai_tokens_per_review: int = 8192
    max_ai_retries: int = 2
    max_trial_jobs_per_proposal: int = 12
    allow_unbounded_budget: bool = False

    @property
    def ai_trial_cap_gpu_seconds(self) -> float:
        return float(self.total_search_gpu_seconds * self.max_ai_trial_gpu_frac)

    @property
    def min_exploration_gpu_seconds(self) -> float:
        return float(self.total_search_gpu_seconds * self.min_exploration_gpu_frac)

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
    timeout_seconds: float = 60.0
    temperature: float = 0.2
    max_tokens: int = 2048
    prompt_version: str = "neural_mechanic_v1"
    allow_remote_hosts: bool = False                    # Strictly reject non-localhost URLs unless explicitly opted in

    def validate_local_only(self) -> None:
        if self.allow_remote_hosts:
            return
        url_l = str(self.base_url).strip().lower()
        allowed = (
            "http://localhost",
            "https://localhost",
            "http://127.0.0.1",
            "https://127.0.0.1",
            "http://[::1]",
            "https://[::1]",
        )
        if not any(url_l.startswith(pfx) for pfx in allowed):
            raise ValueError(
                f"Refusing non-local researcher endpoint '{self.base_url}' "
                f"(cloud fallback is strictly forbidden; set allow_remote_hosts=True only for private LAN servers)."
            )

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
    min_swap_both_if_external: float = 0.15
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

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "EverEvoConfig":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


# Built-in hardware presets (extensible without forking runners!)
HARDWARE_PRESETS: dict[str, HardwareTarget] = {
    "cpu_dev": HardwareTarget(name="cpu_dev", device_kind="cpu", allowed_gpu_slots=(), concurrent_jobs_per_gpu=1),
    "rtx5000_dev": HardwareTarget(name="rtx5000_dev", device_kind="cuda", allowed_gpu_slots=(0,), forbidden_gpu_slots=(), concurrent_jobs_per_gpu=1),
    "h200_4gpu_shared": HardwareTarget(
        name="h200_4gpu_shared",
        device_kind="cuda",
        allowed_gpu_slots=(4, 5, 6, 7),
        forbidden_gpu_slots=(0, 1, 2, 3),
        concurrent_jobs_per_gpu=1,
        retime_finalists_solo=True,
    ),
}
