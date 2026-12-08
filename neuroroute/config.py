"""Configuration, model catalog, pricing, and adaptive policy state for NeuroRoute."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RUNTIME_DIR = DATA_DIR / "runtime"
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE_DIR / ".env")

DB_PATH = RUNTIME_DIR / "neuroroute.db"
POLICY_PATH = RUNTIME_DIR / "adaptive_policy.json"
BENCHMARK_RESULTS_PATH = RUNTIME_DIR / "benchmark_results.json"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and cost profile for a computational model tier."""

    tier_id: str
    display_name: str
    model_name: str
    role: str
    input_cost_per_1m: float
    output_cost_per_1m: float
    avg_simulated_latency_ms: int
    supports_vision: bool = False


MODEL_CATALOG: Dict[str, ModelSpec] = {
    "tier0_cache": ModelSpec(
        tier_id="tier0_cache",
        display_name="Tier 0: Semantic Vector Cache",
        model_name="tfidf-cosine-cache-v1",
        role="Zero-token semantic cache hit for recurring/similar queries",
        input_cost_per_1m=0.0,
        output_cost_per_1m=0.0,
        avg_simulated_latency_ms=18,
        supports_vision=False,
    ),
    "tier1_fast": ModelSpec(
        tier_id="tier1_fast",
        display_name="Tier 1: Fast Lightweight Model",
        model_name=os.getenv("NEUROROUTE_FAST_MODEL", "gemini-3.5-flash-lite"),
        role="Low-latency inference for simple, direct, and low-risk queries",
        input_cost_per_1m=0.10,
        output_cost_per_1m=0.40,
        avg_simulated_latency_ms=140,
        supports_vision=True,
    ),
    "tier2_balanced": ModelSpec(
        tier_id="tier2_balanced",
        display_name="Tier 2: Balanced + RAG Model",
        model_name=os.getenv("NEUROROUTE_BALANCED_MODEL", "gemma-4-26b-a4b-it"),
        role="Knowledge-grounded RAG, tool integration, and moderate tasks",
        input_cost_per_1m=0.25,
        output_cost_per_1m=1.20,
        avg_simulated_latency_ms=580,
        supports_vision=False,
    ),
    "tier3_reasoning": ModelSpec(
        tier_id="tier3_reasoning",
        display_name="Tier 3: Frontier Reasoning + Verifier",
        model_name=os.getenv("NEUROROUTE_REASONING_MODEL", "gemini-4-hydrogen"),
        role="Deep multi-step reasoning, high-risk verification, and escalation fallback",
        input_cost_per_1m=1.25,
        output_cost_per_1m=10.00,
        avg_simulated_latency_ms=2150,
        supports_vision=True,
    ),
}


@dataclass
class AdaptivePolicy:
    """Self-optimizing routing thresholds adjusted from telemetry & feedback."""

    version: int = 1
    semantic_cache_threshold: float = 0.65
    tier1_max_complexity: float = 0.34
    tier2_max_complexity: float = 0.68
    min_confidence_to_stop: float = 0.72
    rag_similarity_threshold: float = 0.24
    target_escalation_rate: float = 0.18
    last_updated_reason: str = "Initial baseline calibration"

    def save(self, path: Path = POLICY_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = POLICY_PATH) -> "AdaptivePolicy":
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return cls(**data)
            except (json.JSONDecodeError, TypeError):
                pass
        policy = cls()
        policy.save(path)
        return policy


def estimate_cost_usd(tier_id: str, input_tokens: int, output_tokens: int) -> float:
    """Compute USD inference cost for a given tier and token counts."""
    spec = MODEL_CATALOG[tier_id]
    return round(
        (input_tokens / 1_000_000.0) * spec.input_cost_per_1m
        + (output_tokens / 1_000_000.0) * spec.output_cost_per_1m,
        8,
    )
