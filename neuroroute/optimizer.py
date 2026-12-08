"""SQLite Telemetry Store and Self-Optimizing Policy Engine."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from neuroroute.config import DB_PATH, POLICY_PATH, AdaptivePolicy


@dataclass
class OptimizationResult:
    """Summary of an adaptive policy update cycle."""

    changed: bool
    previous_version: int
    new_version: int
    summary: str
    policy: AdaptivePolicy


class TelemetryAndOptimizer:
    """Persists inference telemetry and tunes routing thresholds from feedback."""

    def __init__(self, db_path: Path = DB_PATH, policy_path: Path = POLICY_PATH) -> None:
        self.db_path = db_path
        self.policy_path = policy_path
        self._init_db()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inference_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    prompt TEXT NOT NULL,
                    complexity_score REAL NOT NULL,
                    complexity_label TEXT NOT NULL,
                    initial_tier TEXT NOT NULL,
                    final_tier TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    cache_hit INTEGER NOT NULL,
                    used_rag INTEGER NOT NULL,
                    used_tool TEXT,
                    used_vision INTEGER NOT NULL,
                    used_verifier INTEGER NOT NULL,
                    escalated INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    cost_usd REAL NOT NULL,
                    baseline_tokens INTEGER NOT NULL,
                    baseline_latency_ms REAL NOT NULL,
                    baseline_cost_usd REAL NOT NULL,
                    execution_mode TEXT NOT NULL,
                    graph_path TEXT NOT NULL,
                    rating INTEGER
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    version INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    policy_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log_run(self, record: Dict[str, Any]) -> int:
        """Insert a single inference run and return its row ID."""
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO inference_logs (
                    prompt, complexity_score, complexity_label, initial_tier, final_tier,
                    model_used, cache_hit, used_rag, used_tool, used_vision, used_verifier,
                    escalated, confidence, input_tokens, output_tokens, total_tokens,
                    latency_ms, cost_usd, baseline_tokens, baseline_latency_ms,
                    baseline_cost_usd, execution_mode, graph_path, rating
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["prompt"],
                    record["complexity_score"],
                    record["complexity_label"],
                    record["initial_tier"],
                    record["final_tier"],
                    record["model_used"],
                    int(record["cache_hit"]),
                    int(record["used_rag"]),
                    record.get("used_tool"),
                    int(record["used_vision"]),
                    int(record["used_verifier"]),
                    int(record["escalated"]),
                    record["confidence"],
                    record["input_tokens"],
                    record["output_tokens"],
                    record["total_tokens"],
                    record["latency_ms"],
                    record["cost_usd"],
                    record["baseline_tokens"],
                    record["baseline_latency_ms"],
                    record["baseline_cost_usd"],
                    record["execution_mode"],
                    record["graph_path"],
                    record.get("rating"),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def submit_feedback(self, log_id: int, rating: int) -> None:
        """Attach a 1-5 user/evaluator quality rating to a logged inference run."""
        bounded = max(1, min(5, int(rating)))
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("UPDATE inference_logs SET rating = ? WHERE id = ?", (bounded, log_id))
            conn.commit()

    def recent_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM inference_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def summary_stats(self) -> Dict[str, Any]:
        """Compute aggregate savings and efficiency metrics across all runs."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_runs,
                    COALESCE(SUM(cache_hit), 0) AS cache_hits,
                    COALESCE(SUM(escalated), 0) AS escalations,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(AVG(baseline_latency_ms), 0.0) AS avg_baseline_latency_ms,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(baseline_tokens), 0) AS total_baseline_tokens,
                    COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                    COALESCE(SUM(baseline_cost_usd), 0.0) AS total_baseline_cost_usd,
                    COALESCE(AVG(confidence), 0.0) AS avg_confidence,
                    AVG(rating) AS avg_rating
                FROM inference_logs
                """
            ).fetchone()
        total_runs = int(row[0])
        total_tokens = int(row[5])
        base_tokens = int(row[6])
        total_cost = float(row[7])
        base_cost = float(row[8])
        avg_lat = float(row[3])
        base_lat = float(row[4])

        token_savings_pct = ((base_tokens - total_tokens) / base_tokens * 100.0) if base_tokens else 0.0
        cost_savings_pct = ((base_cost - total_cost) / base_cost * 100.0) if base_cost else 0.0
        speedup = (base_lat / avg_lat) if avg_lat > 0 else 1.0

        return {
            "total_runs": total_runs,
            "cache_hits": int(row[1]),
            "escalations": int(row[2]),
            "escalation_rate": round((int(row[2]) / total_runs), 3) if total_runs else 0.0,
            "avg_latency_ms": round(avg_lat, 1),
            "avg_baseline_latency_ms": round(base_lat, 1),
            "speedup_x": round(speedup, 2),
            "total_tokens": total_tokens,
            "total_baseline_tokens": base_tokens,
            "token_savings_pct": round(token_savings_pct, 1),
            "total_cost_usd": round(total_cost, 6),
            "total_baseline_cost_usd": round(base_cost, 6),
            "cost_savings_pct": round(cost_savings_pct, 1),
            "avg_confidence": round(float(row[9]), 3),
            "avg_rating": round(float(row[10]), 2) if row[10] is not None else None,
        }

    def policy_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM policy_history ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def optimize_policy(self) -> OptimizationResult:
        """Self-optimize routing cutoffs based on recent escalation & rating signals."""
        policy = AdaptivePolicy.load(self.policy_path)
        prev_version = policy.version
        logs = self.recent_logs(limit=30)
        if len(logs) < 3:
            return OptimizationResult(
                changed=False,
                previous_version=prev_version,
                new_version=prev_version,
                summary="Need at least 3 logged runs before tuning policy thresholds.",
                policy=policy,
            )

        esc_rate = sum(int(r["escalated"]) for r in logs) / len(logs)
        rated = [int(r["rating"]) for r in logs if r["rating"] is not None]
        avg_rating: Optional[float] = (sum(rated) / len(rated)) if rated else None

        changes: List[str] = []

        # Rule 1: Too many escalations or low user ratings -> tighten lightweight tier boundary
        if esc_rate > policy.target_escalation_rate or (avg_rating is not None and avg_rating < 3.5):
            new_t1 = round(max(0.20, policy.tier1_max_complexity - 0.04), 3)
            new_conf = round(min(0.84, policy.min_confidence_to_stop + 0.02), 3)
            if new_t1 != policy.tier1_max_complexity or new_conf != policy.min_confidence_to_stop:
                policy.tier1_max_complexity = new_t1
                policy.min_confidence_to_stop = new_conf
                changes.append(
                    f"Tightened Tier-1 complexity cutoff to {new_t1:.2f} and confidence stop gate to {new_conf:.2f} "
                    f"(escalation rate {esc_rate:.0%})"
                )
        # Rule 2: Very low escalations & strong quality -> allow slightly more cost-saving fast routing
        elif esc_rate < 0.08 and (avg_rating is None or avg_rating >= 4.2):
            new_t1 = round(min(0.42, policy.tier1_max_complexity + 0.02), 3)
            new_cache = round(max(0.64, policy.semantic_cache_threshold - 0.01), 3)
            if new_t1 != policy.tier1_max_complexity or new_cache != policy.semantic_cache_threshold:
                policy.tier1_max_complexity = new_t1
                policy.semantic_cache_threshold = new_cache
                changes.append(
                    f"Expanded Tier-1 cutoff to {new_t1:.2f} & cache threshold to {new_cache:.2f} "
                    f"to harvest extra latency/token savings"
                )

        if not changes:
            return OptimizationResult(
                changed=False,
                previous_version=prev_version,
                new_version=prev_version,
                summary=f"Policy v{prev_version} is already optimal for current telemetry (escalation rate {esc_rate:.0%}).",
                policy=policy,
            )

        policy.version += 1
        summary = "; ".join(changes)
        policy.last_updated_reason = summary
        policy.save(self.policy_path)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO policy_history (version, summary, policy_json) VALUES (?, ?, ?)",
                (policy.version, summary, policy_path_json(policy)),
            )
            conn.commit()

        return OptimizationResult(
            changed=True,
            previous_version=prev_version,
            new_version=policy.version,
            summary=summary,
            policy=policy,
        )

    def reset_all(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM inference_logs")
            conn.execute("DELETE FROM policy_history")
            conn.commit()
        AdaptivePolicy().save(self.policy_path)


def policy_path_json(policy: AdaptivePolicy) -> str:
    from dataclasses import asdict

    return json.dumps(asdict(policy))
