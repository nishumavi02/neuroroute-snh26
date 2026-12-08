"""End-to-End NeuroRoute Inference Pipeline & Fixed-Model Baseline Comparison."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

from PIL import Image

from neuroroute.config import MODEL_CATALOG, AdaptivePolicy, estimate_cost_usd
from neuroroute.estimator import ComplexityAssessment, estimate_complexity
from neuroroute.graph_planner import ExecutionPlan, build_execution_graph
from neuroroute.llm_client import execute_model, verify_with_critic
from neuroroute.optimizer import TelemetryAndOptimizer
from neuroroute.rag_cache import CacheHit, KnowledgeRAG, RetrievedChunk, SemanticCache
from neuroroute.tools import ToolResult, execute_tool
from neuroroute.verifier import ConfidenceReport, evaluate_confidence


@dataclass
class StageTrace:
    """Single timed step in the six-stage NeuroRoute pipeline."""

    stage: str
    detail: str
    latency_ms: float


@dataclass
class NeuroRouteResult:
    """Complete output, execution graph, telemetry, and baseline comparison."""

    log_id: int
    prompt: str
    response_text: str
    assessment: ComplexityAssessment
    plan: ExecutionPlan
    confidence_report: ConfidenceReport
    cache_hit: Optional[CacheHit]
    rag_chunks: List[RetrievedChunk]
    tool_result: Optional[ToolResult]
    initial_tier: str
    final_tier: str
    model_used: str
    escalated: bool
    used_verifier: bool
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float
    cost_usd: float
    baseline_tokens: int
    baseline_latency_ms: float
    baseline_cost_usd: float
    token_saved_pct: float
    cost_saved_pct: float
    speedup_x: float
    execution_mode: str
    stages: List[StageTrace] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


class NeuroRouteEngine:
    """Stateful orchestrator for the 6-stage NeuroRoute pipeline."""

    def __init__(self) -> None:
        self.rag = KnowledgeRAG()
        self.cache = SemanticCache()
        self.telemetry = TelemetryAndOptimizer()

    def _estimate_fixed_baseline(
        self,
        prompt: str,
        response_text: str,
        actual_tier: str,
        actual_in_tok: int,
        actual_out_tok: int,
        actual_latency_ms: float,
    ) -> tuple[int, float, float]:
        """Estimate what a fixed 'Always Tier-3 Frontier' pipeline would spend."""
        tier3 = MODEL_CATALOG["tier3_reasoning"]
        # Fixed baseline always runs a heavy system prompt + full output without caching/routing
        base_in = max(actual_in_tok, len(prompt.split()) * 2 + 180)
        base_out = max(actual_out_tok, len(response_text.split()) * 2, 95)
        base_tokens = base_in + base_out
        base_cost = estimate_cost_usd("tier3_reasoning", base_in, base_out)
        if actual_tier == "tier3_reasoning" and actual_latency_ms > 500:
            base_latency = round(actual_latency_ms, 1)
        else:
            base_latency = float(tier3.avg_simulated_latency_ms)
        return base_tokens, base_latency, base_cost

    def run(
        self,
        prompt: str,
        image: Optional[Image.Image] = None,
        has_audio: bool = False,
        budget_mode: str = "Balanced",
        use_live_api: bool = True,
        enable_cache: bool = True,
        force_low_confidence_demo: bool = False,
    ) -> NeuroRouteResult:
        """Execute Input -> Complexity -> Graph -> Execution -> Confidence -> Escalation/Stop."""
        overall_start = time.perf_counter()
        policy = AdaptivePolicy.load(self.telemetry.policy_path)
        stages: List[StageTrace] = []
        notes: List[str] = []

        # Stage 1: Complexity Estimator
        assessment = estimate_complexity(
            prompt=prompt,
            policy=policy,
            rag=self.rag,
            has_image=image is not None,
            has_audio=has_audio,
            budget_mode=budget_mode,
        )
        stages.append(
            StageTrace(
                stage="1. Complexity Estimator",
                detail=f"Score {assessment.complexity_score:.2f} ({assessment.complexity_label}) -> {assessment.selected_tier}",
                latency_ms=assessment.estimation_latency_ms,
            )
        )

        # Tier 0: Semantic Cache check
        cache_hit: Optional[CacheHit] = None
        if enable_cache and not force_low_confidence_demo:
            cache_hit = self.cache.lookup(
                prompt=prompt,
                threshold=policy.semantic_cache_threshold,
                has_image=image is not None,
            )

        if cache_hit is not None:
            stages.append(
                StageTrace(
                    stage="2. Semantic Cache Hit",
                    detail=f"Matched prior query (cosine {cache_hit.similarity:.2f} >= {policy.semantic_cache_threshold:.2f}) -> 0 LLM tokens",
                    latency_ms=cache_hit.latency_ms,
                )
            )
            plan = build_execution_graph(assessment, cache_hit=True, escalated=False)
            confidence_report = ConfidenceReport(
                confidence_score=cache_hit.confidence,
                decision="TERMINATE",
                reasons=[f"High-confidence semantic cache hit (similarity {cache_hit.similarity:.2f})"],
            )
            total_latency = round(max(cache_hit.latency_ms + assessment.estimation_latency_ms, (time.perf_counter() - overall_start) * 1000), 1)
            base_tokens, base_latency, base_cost = self._estimate_fixed_baseline(
                prompt, cache_hit.response, "tier0_cache", 0, 0, total_latency
            )
            log_id = self.telemetry.log_run(
                {
                    "prompt": prompt,
                    "complexity_score": assessment.complexity_score,
                    "complexity_label": assessment.complexity_label,
                    "initial_tier": "tier0_cache",
                    "final_tier": "tier0_cache",
                    "model_used": MODEL_CATALOG["tier0_cache"].model_name,
                    "cache_hit": True,
                    "used_rag": False,
                    "used_tool": None,
                    "used_vision": False,
                    "used_verifier": False,
                    "escalated": False,
                    "confidence": cache_hit.confidence,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "latency_ms": total_latency,
                    "cost_usd": 0.0,
                    "baseline_tokens": base_tokens,
                    "baseline_latency_ms": base_latency,
                    "baseline_cost_usd": base_cost,
                    "execution_mode": "semantic_cache",
                    "graph_path": plan.path_summary,
                }
            )
            return NeuroRouteResult(
                log_id=log_id,
                prompt=prompt,
                response_text=cache_hit.response,
                assessment=assessment,
                plan=plan,
                confidence_report=confidence_report,
                cache_hit=cache_hit,
                rag_chunks=[],
                tool_result=None,
                initial_tier="tier0_cache",
                final_tier="tier0_cache",
                model_used=MODEL_CATALOG["tier0_cache"].model_name,
                escalated=False,
                used_verifier=False,
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
                latency_ms=total_latency,
                cost_usd=0.0,
                baseline_tokens=base_tokens,
                baseline_latency_ms=base_latency,
                baseline_cost_usd=base_cost,
                token_saved_pct=100.0,
                cost_saved_pct=100.0,
                speedup_x=round(base_latency / max(total_latency, 1.0), 1),
                execution_mode="semantic_cache",
                stages=stages,
                notes=["Served from Tier-0 Semantic Vector Cache with zero LLM tokens."],
            )

        # Stage 2: Dynamic Model/Tool Graph Generation
        plan = build_execution_graph(assessment, cache_hit=False, escalated=False)
        stages.append(
            StageTrace(
                stage="2. Model/Tool Graph Planned",
                detail=f"{len(plan.nodes)} nodes wired ({plan.path_summary})",
                latency_ms=1.5,
            )
        )

        # Stage 3a: Optional RAG Retrieval & External Tools
        rag_chunks: List[RetrievedChunk] = []
        if assessment.needs_rag:
            rag_t0 = time.perf_counter()
            rag_chunks = self.rag.retrieve(prompt, top_k=2, min_score=0.08)
            stages.append(
                StageTrace(
                    stage="3a. Vector RAG Retrieval",
                    detail=f"Retrieved {len(rag_chunks)} passage(s) from Knowledge Base",
                    latency_ms=round((time.perf_counter() - rag_t0) * 1000, 2),
                )
            )

        tool_result: Optional[ToolResult] = None
        if assessment.needs_tool and assessment.tool_name:
            tool_result = execute_tool(assessment.tool_name, prompt)
            stages.append(
                StageTrace(
                    stage=f"3b. Tool ({tool_result.tool_name})",
                    detail=tool_result.output_text,
                    latency_ms=tool_result.latency_ms,
                )
            )

        # Stage 3c: Primary Model Execution
        initial_tier = assessment.selected_tier
        llm_res = execute_model(
            prompt=prompt,
            tier_id=initial_tier,
            assessment=assessment,
            rag_chunks=rag_chunks,
            tool_result=tool_result,
            image=image,
            use_live_api=use_live_api,
        )
        if llm_res.error_note:
            notes.append(llm_res.error_note)
        stages.append(
            StageTrace(
                stage=f"3c. Primary Model ({MODEL_CATALOG[initial_tier].model_name})",
                detail=f"{llm_res.total_tokens} tokens · ${llm_res.cost_usd:.6f} ({llm_res.execution_mode})",
                latency_ms=llm_res.latency_ms,
            )
        )

        # Stage 4: Confidence Check
        draft_text = llm_res.text
        if force_low_confidence_demo and initial_tier != "tier3_reasoning":
            draft_text = "I am not sure; it is unclear without deeper verification."
            notes.append("Low-confidence simulation enabled to demonstrate automatic escalation.")

        confidence_report = evaluate_confidence(
            prompt=prompt,
            response_text=draft_text,
            assessment=assessment,
            policy=policy,
            rag_chunks=rag_chunks,
            tool_result=tool_result,
            current_tier=initial_tier,
        )
        stages.append(
            StageTrace(
                stage="4. Confidence Check",
                detail=f"Score {confidence_report.confidence_score:.2f} -> {confidence_report.decision}",
                latency_ms=1.2,
            )
        )

        # Stage 5: Escalation or Verifier Termination
        total_in = llm_res.input_tokens
        total_out = llm_res.output_tokens
        total_cost = llm_res.cost_usd
        total_model_latency = llm_res.latency_ms
        final_tier = initial_tier
        final_model = llm_res.model_name
        final_text = draft_text
        escalated = False
        used_verifier = False
        exec_mode = llm_res.execution_mode

        if confidence_report.decision == "ESCALATE":
            escalated = True
            used_verifier = True
            final_tier = "tier3_reasoning"
            esc_res = verify_with_critic(
                prompt=prompt,
                draft_answer=draft_text,
                rag_chunks=rag_chunks,
                tool_result=tool_result,
                use_live_api=use_live_api,
            )
            final_text = esc_res.text
            final_model = f"{llm_res.model_name} -> {esc_res.model_name}"
            total_in += esc_res.input_tokens
            total_out += esc_res.output_tokens
            total_cost = round(total_cost + esc_res.cost_usd, 8)
            total_model_latency += esc_res.latency_ms
            if esc_res.execution_mode == "offline_fallback" and exec_mode == "live_gemini":
                exec_mode = "mixed"
            confidence_report = evaluate_confidence(
                prompt=prompt,
                response_text=final_text,
                assessment=assessment,
                policy=policy,
                rag_chunks=rag_chunks,
                tool_result=tool_result,
                current_tier="tier3_reasoning",
            )
            plan = build_execution_graph(assessment, cache_hit=False, escalated=True)
            stages.append(
                StageTrace(
                    stage="5. Auto-Escalation -> Tier 3 Verifier",
                    detail=f"Upgraded to {MODEL_CATALOG['tier3_reasoning'].model_name}; new confidence {confidence_report.confidence_score:.2f}",
                    latency_ms=esc_res.latency_ms,
                )
            )
        elif assessment.needs_verification:
            used_verifier = True
            ver_res = verify_with_critic(
                prompt=prompt,
                draft_answer=draft_text,
                rag_chunks=rag_chunks,
                tool_result=tool_result,
                use_live_api=use_live_api,
            )
            final_text = ver_res.text
            total_in += ver_res.input_tokens
            total_out += ver_res.output_tokens
            total_cost = round(total_cost + ver_res.cost_usd, 8)
            total_model_latency += ver_res.latency_ms
            stages.append(
                StageTrace(
                    stage="5. Secondary Verifier Critic",
                    detail=f"High-risk verification completed ({ver_res.total_tokens} tokens)",
                    latency_ms=ver_res.latency_ms,
                )
            )
        else:
            stages.append(
                StageTrace(
                    stage="5. Early Termination",
                    detail="Confidence threshold satisfied — stopped without extra verification cost",
                    latency_ms=0.5,
                )
            )

        total_tokens = total_in + total_out
        # Use real elapsed time when live API ran; deterministic aggregate in fallback mode
        wall_ms = round((time.perf_counter() - overall_start) * 1000, 1)
        final_latency_ms = wall_ms if exec_mode == "live_gemini" else round(total_model_latency + assessment.estimation_latency_ms + 3.0, 1)

        # Store high-confidence text responses in Tier-0 Semantic Cache
        if enable_cache and confidence_report.confidence_score >= 0.72 and not force_low_confidence_demo:
            self.cache.store(
                prompt=prompt,
                response=final_text,
                original_tier=final_tier,
                confidence=confidence_report.confidence_score,
                has_image=image is not None,
            )

        base_tokens, base_latency, base_cost = self._estimate_fixed_baseline(
            prompt, final_text, final_tier, total_in, total_out, final_latency_ms
        )
        token_saved_pct = round(((base_tokens - total_tokens) / base_tokens) * 100.0, 1) if base_tokens else 0.0
        cost_saved_pct = round(((base_cost - total_cost) / base_cost) * 100.0, 1) if base_cost else 0.0
        speedup_x = round(base_latency / max(final_latency_ms, 1.0), 2)

        log_id = self.telemetry.log_run(
            {
                "prompt": prompt,
                "complexity_score": assessment.complexity_score,
                "complexity_label": assessment.complexity_label,
                "initial_tier": initial_tier,
                "final_tier": final_tier,
                "model_used": final_model,
                "cache_hit": False,
                "used_rag": assessment.needs_rag,
                "used_tool": assessment.tool_name,
                "used_vision": assessment.needs_vision,
                "used_verifier": used_verifier,
                "escalated": escalated,
                "confidence": confidence_report.confidence_score,
                "input_tokens": total_in,
                "output_tokens": total_out,
                "total_tokens": total_tokens,
                "latency_ms": final_latency_ms,
                "cost_usd": total_cost,
                "baseline_tokens": base_tokens,
                "baseline_latency_ms": base_latency,
                "baseline_cost_usd": base_cost,
                "execution_mode": exec_mode,
                "graph_path": plan.path_summary,
            }
        )

        return NeuroRouteResult(
            log_id=log_id,
            prompt=prompt,
            response_text=final_text,
            assessment=assessment,
            plan=plan,
            confidence_report=confidence_report,
            cache_hit=None,
            rag_chunks=rag_chunks,
            tool_result=tool_result,
            initial_tier=initial_tier,
            final_tier=final_tier,
            model_used=final_model,
            escalated=escalated,
            used_verifier=used_verifier,
            input_tokens=total_in,
            output_tokens=total_out,
            total_tokens=total_tokens,
            latency_ms=final_latency_ms,
            cost_usd=total_cost,
            baseline_tokens=base_tokens,
            baseline_latency_ms=base_latency,
            baseline_cost_usd=base_cost,
            token_saved_pct=token_saved_pct,
            cost_saved_pct=cost_saved_pct,
            speedup_x=speedup_x,
            execution_mode=exec_mode,
            stages=stages,
            notes=notes,
        )
