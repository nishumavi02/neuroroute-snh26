"""Automated unit and integration tests for NeuroRoute."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from benchmark import run_benchmark
from neuroroute.config import AdaptivePolicy
from neuroroute.estimator import estimate_complexity
from neuroroute.graph_planner import build_execution_graph
from neuroroute.pipeline import NeuroRouteEngine
from neuroroute.rag_cache import KnowledgeRAG, SemanticCache
from neuroroute.tools import execute_tool
from neuroroute.verifier import evaluate_confidence


def test_complexity_estimator_routes_tiers_distinctly() -> None:
    policy = AdaptivePolicy()
    rag = KnowledgeRAG()

    low = estimate_complexity("What is HTTP 404?", policy, rag)
    med = estimate_complexity(
        "According to the Kubernetes CrashLoopBackOff playbook, what causes exit code 137?",
        policy,
        rag,
    )
    high = estimate_complexity(
        "Audit this financial trading architecture for security vulnerabilities, race conditions, and compliance edge cases.",
        policy,
        rag,
    )

    assert low.selected_tier == "tier1_fast"
    assert med.needs_rag is True
    assert med.selected_tier in ("tier2_balanced", "tier3_reasoning")
    assert high.selected_tier == "tier3_reasoning"
    assert high.needs_verification is True
    assert low.complexity_score < med.complexity_score < high.complexity_score


def test_external_tools_safe_calculator_and_ast() -> None:
    calc = execute_tool("safe_calculator", "Calculate (1000 - 250) / 1000 * 100 for savings")
    assert calc.success is True
    assert "75" in calc.output_text

    ast_res = execute_tool(
        "code_ast_analyzer",
        "Analyze:\n```python\ndef add(a, b):\n    if a > 0:\n        return a + b\n    return b\n```",
    )
    assert ast_res.success is True
    assert "1 function(s)" in ast_res.output_text


def test_graph_planner_builds_dag_and_mermaid() -> None:
    policy = AdaptivePolicy()
    rag = KnowledgeRAG()
    assessment = estimate_complexity(
        "Calculate (2450 - 320) / 2450 * 100 using our FastAPI playbook",
        policy,
        rag,
    )
    plan = build_execution_graph(assessment, cache_hit=False, escalated=True)
    assert len(plan.nodes) >= 5
    assert "Auto-Escalation" in plan.path_summary
    assert "flowchart LR" in plan.mermaid_diagram


def test_semantic_cache_and_escalation_pipeline(tmp_path: Path) -> None:
    engine = NeuroRouteEngine()
    engine.cache = SemanticCache(db_path=tmp_path / "cache.db")
    engine.telemetry.db_path = tmp_path / "telemetry.db"
    engine.telemetry.policy_path = tmp_path / "policy.json"
    engine.telemetry._init_db()
    AdaptivePolicy().save(tmp_path / "policy.json")

    first = engine.run("Define latency in simple terms.", use_live_api=False, enable_cache=True)
    assert first.cache_hit is None
    assert first.total_tokens > 0

    second = engine.run("Define latency in simple words.", use_live_api=False, enable_cache=True)
    assert second.cache_hit is not None
    assert second.total_tokens == 0
    assert second.cost_saved_pct == 100.0

    unrelated = engine.run("What is the capital of France?", use_live_api=False, enable_cache=True)
    assert unrelated.cache_hit is None

    escalated = engine.run(
        "Define RAM briefly.",
        use_live_api=False,
        enable_cache=False,
        force_low_confidence_demo=True,
    )
    assert escalated.escalated is True
    assert escalated.final_tier == "tier3_reasoning"


def test_benchmark_runner_produces_measurable_savings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("neuroroute.config.DB_PATH", tmp_path / "bench.db")
    monkeypatch.setattr("neuroroute.optimizer.DB_PATH", tmp_path / "bench.db")
    monkeypatch.setattr("neuroroute.rag_cache.DB_PATH", tmp_path / "bench.db")
    summary = run_benchmark(use_live_api=False, reset_before=True)
    assert summary["query_count"] == 21
    assert summary["token_reduction_pct"] > 30.0
    assert summary["cost_reduction_pct"] > 50.0
    assert summary["latency_speedup_x"] > 1.5
