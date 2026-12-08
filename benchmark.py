"""Benchmark suite comparing a Fixed Frontier Pipeline vs NeuroRoute Adaptive Pipeline."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

from neuroroute.config import BENCHMARK_RESULTS_PATH, DATA_DIR
from neuroroute.pipeline import NeuroRouteEngine


@dataclass
class BenchmarkRow:
    id: str
    category: str
    prompt: str
    expected_tier: str
    actual_tier: str
    tier_match: bool
    cache_hit: bool
    used_rag: bool
    used_tool: str
    escalated: bool
    confidence: float
    neuroroute_tokens: int
    baseline_tokens: int
    neuroroute_latency_ms: float
    baseline_latency_ms: float
    neuroroute_cost_usd: float
    baseline_cost_usd: float
    execution_mode: str


def run_benchmark(use_live_api: bool = False, reset_before: bool = False) -> Dict[str, Any]:
    """Run all queries in data/benchmark_queries.json and save structured comparison."""
    engine = NeuroRouteEngine()
    if reset_before:
        engine.cache.clear()
        engine.telemetry.reset_all()

    queries_path = DATA_DIR / "benchmark_queries.json"
    queries: List[dict] = json.loads(queries_path.read_text(encoding="utf-8"))

    rows: List[BenchmarkRow] = []
    for q in queries:
        res = engine.run(
            prompt=q["prompt"],
            use_live_api=use_live_api,
            enable_cache=True,
        )
        rows.append(
            BenchmarkRow(
                id=q["id"],
                category=q["category"],
                prompt=q["prompt"],
                expected_tier=q["expected_tier"],
                actual_tier=res.final_tier,
                tier_match=(res.final_tier == q["expected_tier"]),
                cache_hit=res.cache_hit is not None,
                used_rag=res.assessment.needs_rag,
                used_tool=res.tool_result.tool_name if res.tool_result else "-",
                escalated=res.escalated,
                confidence=res.confidence_report.confidence_score,
                neuroroute_tokens=res.total_tokens,
                baseline_tokens=res.baseline_tokens,
                neuroroute_latency_ms=res.latency_ms,
                baseline_latency_ms=res.baseline_latency_ms,
                neuroroute_cost_usd=res.cost_usd,
                baseline_cost_usd=res.baseline_cost_usd,
                execution_mode=res.execution_mode,
            )
        )

    # Trigger a self-optimization check after the batch
    opt_result = engine.telemetry.optimize_policy()

    total_nr_tok = sum(r.neuroroute_tokens for r in rows)
    total_base_tok = sum(r.baseline_tokens for r in rows)
    total_nr_cost = sum(r.neuroroute_cost_usd for r in rows)
    total_base_cost = sum(r.baseline_cost_usd for r in rows)
    avg_nr_lat = sum(r.neuroroute_latency_ms for r in rows) / max(1, len(rows))
    avg_base_lat = sum(r.baseline_latency_ms for r in rows) / max(1, len(rows))
    routing_accuracy = sum(1 for r in rows if r.tier_match) / max(1, len(rows)) * 100.0

    summary = {
        "query_count": len(rows),
        "use_live_api": use_live_api,
        "routing_accuracy_pct": round(routing_accuracy, 1),
        "cache_hits": sum(1 for r in rows if r.cache_hit),
        "rag_invocations": sum(1 for r in rows if r.used_rag),
        "tool_invocations": sum(1 for r in rows if r.used_tool != "-"),
        "escalations": sum(1 for r in rows if r.escalated),
        "neuroroute_total_tokens": total_nr_tok,
        "baseline_total_tokens": total_base_tok,
        "token_reduction_pct": round((total_base_tok - total_nr_tok) / max(1, total_base_tok) * 100.0, 1),
        "neuroroute_avg_latency_ms": round(avg_nr_lat, 1),
        "baseline_avg_latency_ms": round(avg_base_lat, 1),
        "latency_speedup_x": round(avg_base_lat / max(1.0, avg_nr_lat), 2),
        "neuroroute_total_cost_usd": round(total_nr_cost, 6),
        "baseline_total_cost_usd": round(total_base_cost, 6),
        "cost_reduction_pct": round((total_base_cost - total_nr_cost) / max(1e-9, total_base_cost) * 100.0, 1),
        "optimizer_note": opt_result.summary,
        "rows": [asdict(r) for r in rows],
    }

    BENCHMARK_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    BENCHMARK_RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run NeuroRoute benchmark comparison.")
    parser.add_argument("--live", action="store_true", help="Call live Gemini API instead of deterministic offline mode.")
    parser.add_argument("--reset", action="store_true", help="Reset cache & telemetry DB before running.")
    args = parser.parse_args()

    result = run_benchmark(use_live_api=args.live, reset_before=args.reset)
    print(
        f"Benchmarked {result['query_count']} queries | "
        f"Routing match: {result['routing_accuracy_pct']}% | "
        f"Token reduction: {result['token_reduction_pct']}% | "
        f"Cost reduction: {result['cost_reduction_pct']}% | "
        f"Speedup: {result['latency_speedup_x']}x"
    )
