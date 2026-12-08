"""Stage 4 & 5: Confidence Estimator and Escalation / Termination Engine."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from neuroroute.config import AdaptivePolicy
from neuroroute.estimator import ComplexityAssessment
from neuroroute.rag_cache import RetrievedChunk
from neuroroute.tools import ToolResult

_HEDGING_PHRASES = (
    "i am not sure",
    "i'm not sure",
    "cannot verify",
    "might be incorrect",
    "i don't have enough information",
    "uncertain",
    "approximately",
    "it is unclear",
    "unable to determine",
)


@dataclass
class ConfidenceReport:
    """Result of evaluating model output quality before termination or escalation."""

    confidence_score: float
    decision: str  # "TERMINATE" | "ESCALATE"
    reasons: List[str]


def evaluate_confidence(
    prompt: str,
    response_text: str,
    assessment: ComplexityAssessment,
    policy: AdaptivePolicy,
    rag_chunks: List[RetrievedChunk],
    tool_result: ToolResult | None,
    current_tier: str,
) -> ConfidenceReport:
    """Score output reliability and decide whether to stop or escalate."""
    lower = response_text.lower().strip()
    reasons: List[str] = []
    score = 0.78

    # 1. Response completeness check
    word_count = len(re.findall(r"\w+", response_text))
    if word_count < 6:
        score -= 0.30
        reasons.append(f"Very short response ({word_count} words)")
    elif word_count >= 25:
        score += 0.06
        reasons.append("Substantive response length")

    # 2. Hedging / uncertainty markers
    hedges = [h for h in _HEDGING_PHRASES if h in lower]
    if hedges:
        score -= min(0.32, 0.16 * len(hedges))
        reasons.append(f"Uncertainty phrasing detected ({hedges[0]})")

    # 3. Grounding bonuses (RAG + deterministic tool)
    if assessment.needs_rag:
        if rag_chunks:
            score += 0.08
            reasons.append(f"Grounded with {len(rag_chunks)} KB chunk(s)")
        else:
            score -= 0.18
            reasons.append("RAG requested but no matching KB passage found")

    if assessment.needs_tool:
        if tool_result and tool_result.success:
            score += 0.10
            reasons.append(f"Deterministic tool '{tool_result.tool_name}' succeeded")
        else:
            score -= 0.22
            reasons.append("Tool verification failed or unavailable")

    # 4. Complexity mismatch guard: if high-complexity prompt ran on Tier 1, inspect strictly
    if assessment.complexity_score >= 0.55 and current_tier == "tier1_fast":
        score -= 0.20
        reasons.append("Complex query answered on lightweight Tier 1 -> strict confidence gate")

    score = round(min(0.99, max(0.10, score)), 3)

    # Decide TERMINATE vs ESCALATE
    can_escalate = current_tier != "tier3_reasoning"
    if can_escalate and score < policy.min_confidence_to_stop:
        decision = "ESCALATE"
        reasons.append(
            f"Confidence {score:.2f} < threshold {policy.min_confidence_to_stop:.2f} -> escalating to Tier 3"
        )
    else:
        decision = "TERMINATE"
        reasons.append(f"Confidence {score:.2f} satisfies stop gate -> terminating inference")

    return ConfidenceReport(
        confidence_score=score,
        decision=decision,
        reasons=reasons,
    )
