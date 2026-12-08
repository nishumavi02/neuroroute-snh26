"""NeuroRoute: Self-Optimizing AI Inference Architecture — Streamlit Studio (SNH'26 02SNH-AI-02)."""

from __future__ import annotations

import json
import os
import platform
from typing import Any, Dict, List, Optional

import pandas as pd
import psutil
import streamlit as st
from PIL import Image

from benchmark import run_benchmark
from neuroroute.config import BENCHMARK_RESULTS_PATH, MODEL_CATALOG, AdaptivePolicy
from neuroroute.pipeline import NeuroRouteEngine, NeuroRouteResult

st.set_page_config(
    page_title="NeuroRoute — Self-Optimizing AI Inference Studio",
    page_icon=":material/hub:",
    layout="wide",
)

SAMPLE_PROMPTS: Dict[str, str] = {
    "Easy (Tier 1)": "Define a REST API in simple terms.",
    "Repeat (Tier 0 Cache)": "Explain a REST API in simple words.",
    "Knowledge RAG (Tier 2)": "According to the Kubernetes CrashLoopBackOff playbook, what causes exit code 137 and how do you inspect logs?",
    "Math Tool (Tier 2 + Tool)": "Calculate (1850 - 290) / 1850 * 100 to find latency percentage reduction.",
    "Code AST Tool": "Analyze this Python snippet:\n```python\ndef route_score(x):\n    if x > 0.7:\n        return 'high'\n    for i in range(3):\n        x += 0.1\n    return 'low'\n```",
    "High-Risk Audit (Tier 3 + Verifier)": "Audit this security and financial risk scenario: an autonomous trading agent executes unverified LLM outputs without guardrails. Identify vulnerabilities and mitigation architecture.",
}


@st.cache_resource
def get_engine() -> NeuroRouteEngine:
    return NeuroRouteEngine()


def load_benchmark_data() -> Optional[Dict[str, Any]]:
    if BENCHMARK_RESULTS_PATH.exists():
        try:
            return json.loads(BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
    return None


def init_state() -> None:
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "prompt_input" not in st.session_state:
        st.session_state.prompt_input = SAMPLE_PROMPTS["Easy (Tier 1)"]
    if "feedback_saved_for" not in st.session_state:
        st.session_state.feedback_saved_for = None


init_state()
engine = get_engine()
policy = AdaptivePolicy.load()

# Sidebar — system status & global inference controls
with st.sidebar:
    st.markdown("### :material/tune: Control panel")
    has_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
    if has_key:
        st.success("Gemini API key detected in `.env`", icon=":material/check_circle:")
    else:
        st.warning("No API key found — offline fallback active", icon=":material/warning:")

    use_live_api = st.toggle(
        "Use live Gemini API",
        value=has_key,
        disabled=not has_key,
        key="live_api_toggle",
        help="Calls live Gemini/Gemma tiers with automatic failover to resilient offline mode if throttled.",
    )
    budget_mode = st.segmented_control(
        "Compute budget mode",
        ["Eco (Save Cost)", "Balanced", "Max Accuracy"],
        default="Balanced",
        required=True,
    )
    enable_cache = st.toggle("Enable Tier-0 semantic cache", value=True)
    force_low_conf = st.toggle(
        "Simulate low confidence (demo escalation)",
        value=False,
        help="Forces Tier-1/2 confidence below threshold to demonstrate automatic escalation to Tier-3 Verifier.",
    )

    st.divider()
    st.markdown("### :material/memory: Active adaptive policy")
    st.caption(
        f"Policy v{policy.version} · Cache ≥ {policy.semantic_cache_threshold:.2f} · "
        f"Tier-1 ≤ {policy.tier1_max_complexity:.2f} · Stop ≥ {policy.min_confidence_to_stop:.2f}"
    )
    st.caption(f"Cached entries: {engine.cache.count()}")
    if st.button("Clear semantic cache", icon=":material/mop:", key="clear_cache_btn"):
        engine.cache.clear()
        st.rerun()


# Main header & navigation
with st.container(horizontal=True, vertical_alignment="center"):
    with st.container(gap=None):
        st.title("NeuroRoute: Self-Optimizing AI Inference", icon=":material/hub:", anchor=False)
        st.caption("SNH'26 Track 1 (AI) · Challenge 02SNH-AI-02 · Input → Complexity → Graph → Execution → Confidence → Escalation/Stop")

active_view = st.segmented_control(
    "Workspace view",
    [
        "Live router playground",
        "Baseline vs NeuroRoute",
        "Self-optimizer & telemetry",
        "Architecture & specs",
    ],
    default="Live router playground",
    required=True,
    key="workspace_view",
    label_visibility="collapsed",
)


def render_result_panel(res: NeuroRouteResult) -> None:
    """Display KPIs, dynamic computational graph, answer, and confidence breakdown."""
    tier_badge = MODEL_CATALOG[res.final_tier].display_name
    esc_label = "Escalated to Verifier" if res.escalated else ("Verified" if res.used_verifier else "Early Stop")

    with st.container(horizontal=True):
        st.metric(
            "Routed tier",
            tier_badge,
            delta=f"{res.execution_mode}",
            delta_color="off",
            border=True,
        )
        st.metric(
            "End-to-end latency",
            f"{res.latency_ms:.0f} ms",
            delta=f"{res.speedup_x}x faster vs fixed baseline",
            border=True,
        )
        st.metric(
            "Tokens consumed",
            f"{res.total_tokens:,}",
            delta=f"-{res.token_saved_pct:.1f}% vs {res.baseline_tokens:,} baseline",
            border=True,
        )
        st.metric(
            "Confidence & gate",
            f"{res.confidence_report.confidence_score:.2f}",
            delta=esc_label,
            delta_color="normal" if not res.escalated else "inverse",
            border=True,
        )

    if res.notes:
        st.info(" | ".join(res.notes), icon=":material/info:")

    col_left, col_right = st.columns([1.25, 1.0], gap="medium")

    with col_left:
        with st.container(border=True):
            st.subheader("Generated response", anchor=False)
            st.markdown(res.response_text)

            if res.rag_chunks:
                with st.expander(f"Retrieved RAG context ({len(res.rag_chunks)} source chunk(s))", expanded=False):
                    for chunk in res.rag_chunks:
                        st.markdown(f"**{chunk.title}** (`{chunk.category}`, cosine `{chunk.similarity:.2f}`)")
                        st.caption(chunk.content)

            if res.tool_result:
                with st.expander(f"External tool output ({res.tool_result.tool_name})", expanded=True):
                    st.code(res.tool_result.output_text, language="text")

            st.divider()
            with st.container(horizontal=True, vertical_alignment="center"):
                st.caption("Rate answer quality to train the self-optimizer:")
                stars = st.feedback("stars", key=f"fb_{res.log_id}")
                if stars is not None and st.session_state.feedback_saved_for != res.log_id:
                    rating = stars + 1
                    engine.telemetry.submit_feedback(res.log_id, rating)
                    st.session_state.feedback_saved_for = res.log_id
                    st.success(f"Saved {rating}/5 feedback to telemetry.", icon=":material/thumb_up:")

    with col_right:
        with st.container(border=True):
            st.subheader("Dynamic computational graph", anchor=False)
            st.caption(f"Model used: `{res.model_used}` · Cost: `${res.cost_usd:.6f}` (Baseline: `${res.baseline_cost_usd:.6f}`)")
            st.mermaid_chart(
                res.plan.mermaid_diagram,
                alt=f"Dynamic computational execution graph routing via {tier_badge}",
            )

        with st.container(border=True):
            st.subheader("Stage-by-stage trace", anchor=False)
            trace_df = pd.DataFrame(
                [
                    {
                        "Stage": s.stage,
                        "Decision / Output": s.detail,
                        "Time (ms)": s.latency_ms,
                    }
                    for s in res.stages
                ]
            )
            st.dataframe(
                trace_df,
                hide_index=True,
                width="stretch",
                alt="Stage-by-stage latency and routing trace for the executed query",
            )


if active_view == "Live router playground":
    with st.container(border=True):
        st.markdown("**Try a preset scenario** (or type any prompt below):")
        preset_choice = st.pills(
            "Preset query scenarios",
            list(SAMPLE_PROMPTS.keys()),
            selection_mode="single",
            label_visibility="collapsed",
        )
        if preset_choice:
            st.session_state.prompt_input = SAMPLE_PROMPTS[preset_choice]

        prompt_text = st.text_area(
            "Enter prompt to route",
            key="prompt_input",
            height=110,
            placeholder="Ask a simple question, a RAG question, a math calculation, or a complex system audit...",
        )

        with st.container(horizontal=True, vertical_alignment="bottom"):
            uploaded_img = st.file_uploader(
                "Optional image (triggers Vision node)",
                type=["png", "jpg", "jpeg", "webp"],
            )
            run_clicked = st.button(
                "Route & execute",
                type="primary",
                icon=":material/play_arrow:",
                width="content",
                key="route_execute_btn",
            )

    if run_clicked and prompt_text.strip():
        pil_img: Optional[Image.Image] = None
        if uploaded_img is not None:
            pil_img = Image.open(uploaded_img).convert("RGB")
        with st.spinner("Running 6-stage NeuroRoute pipeline..."):
            st.session_state.last_result = engine.run(
                prompt=prompt_text.strip(),
                image=pil_img,
                budget_mode=budget_mode or "Balanced",
                use_live_api=bool(use_live_api),
                enable_cache=bool(enable_cache),
                force_low_confidence_demo=bool(force_low_conf),
            )
    elif run_clicked:
        st.warning("Please enter a prompt before running.", icon=":material/warning:")

    if st.session_state.last_result is not None:
        render_result_panel(st.session_state.last_result)


elif active_view == "Baseline vs NeuroRoute":
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                st.subheader("Fixed Frontier Pipeline vs NeuroRoute Adaptive Pipeline", anchor=False)
                st.caption("Evaluates 21 mixed queries (easy, semantic cache repeat, RAG, math tool, and high-risk complex).")
            bench_live = st.toggle("Run benchmark with live Gemini API", value=False)
            if st.button("Run 21-query benchmark", type="primary", icon=":material/speed:"):
                with st.spinner("Running 21-query benchmark suite..."):
                    run_benchmark(use_live_api=bool(bench_live and use_live_api), reset_before=False)
                st.rerun()

    bench = load_benchmark_data()
    if bench is None:
        st.info("No benchmark file yet. Click **Run 21-query benchmark** above to generate comparison charts.", icon=":material/info:")
    else:
        with st.container(horizontal=True):
            st.metric("Routing tier match", f"{bench['routing_accuracy_pct']}%", delta=f"{bench['query_count']} test queries", border=True)
            st.metric("Token reduction", f"{bench['token_reduction_pct']}%", delta=f"{bench['neuroroute_total_tokens']:,} vs {bench['baseline_total_tokens']:,}", border=True)
            st.metric("Cost reduction", f"{bench['cost_reduction_pct']}%", delta=f"${bench['neuroroute_total_cost_usd']:.5f} vs ${bench['baseline_total_cost_usd']:.5f}", border=True)
            st.metric("Average speedup", f"{bench['latency_speedup_x']}x", delta=f"{bench['neuroroute_avg_latency_ms']:.0f} ms vs {bench['baseline_avg_latency_ms']:.0f} ms", border=True)

        rows_df = pd.DataFrame(bench["rows"])
        cat_df = (
            rows_df.groupby("category", as_index=False)[
                ["neuroroute_tokens", "baseline_tokens", "neuroroute_latency_ms", "baseline_latency_ms"]
            ]
            .mean()
            .round(1)
        )

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown("**Average tokens per query by category**")
                st.echarts_chart(
                    {
                        "legend": {},
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": cat_df[["category", "neuroroute_tokens", "baseline_tokens"]]},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "Tokens"},
                        "series": [
                            {"type": "bar", "name": "NeuroRoute"},
                            {"type": "bar", "name": "Fixed Tier-3 Baseline"},
                        ],
                    },
                    alt="Bar chart comparing average tokens per query across categories, showing NeuroRoute cuts tokens sharply on easy and cached queries",
                )

        with c2:
            with st.container(border=True):
                st.markdown("**Average latency (ms) by category**")
                st.echarts_chart(
                    {
                        "legend": {},
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": cat_df[["category", "neuroroute_latency_ms", "baseline_latency_ms"]]},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "ms"},
                        "series": [
                            {"type": "bar", "name": "NeuroRoute (ms)"},
                            {"type": "bar", "name": "Fixed Tier-3 Baseline (ms)"},
                        ],
                    },
                    alt="Bar chart comparing average latency in milliseconds across categories, showing major speedups on cached and lightweight routes",
                )

        with st.container(border=True):
            st.markdown("**Per-query benchmark results**")
            st.dataframe(
                rows_df[
                    [
                        "id",
                        "category",
                        "expected_tier",
                        "actual_tier",
                        "tier_match",
                        "cache_hit",
                        "used_rag",
                        "used_tool",
                        "neuroroute_tokens",
                        "baseline_tokens",
                        "neuroroute_latency_ms",
                        "confidence",
                    ]
                ],
                hide_index=True,
                width="stretch",
                alt="Detailed 21-query benchmark comparison table",
            )


elif active_view == "Self-optimizer & telemetry":
    stats = engine.telemetry.summary_stats()
    with st.container(horizontal=True):
        st.metric("Total logged runs", f"{stats['total_runs']}", border=True)
        st.metric("Cache hits", f"{stats['cache_hits']}", border=True)
        st.metric("Auto-escalations", f"{stats['escalations']} ({stats['escalation_rate']:.0%})", border=True)
        st.metric("Cumulative token savings", f"{stats['token_savings_pct']}%", border=True)
        st.metric("Cumulative cost savings", f"{stats['cost_savings_pct']}%", border=True)

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                st.subheader("Self-optimizing policy tuner", anchor=False)
                st.caption(f"Last policy reason: {policy.last_updated_reason}")
            if st.button("Run self-optimization cycle", type="primary", icon=":material/auto_fix_high:"):
                opt = engine.telemetry.optimize_policy()
                if opt.changed:
                    st.success(f"Upgraded to Policy v{opt.new_version}: {opt.summary}", icon=":material/trending_up:")
                else:
                    st.info(opt.summary, icon=":material/info:")
                st.rerun()
            if st.button("Reset cache & telemetry", type="secondary", icon=":material/delete_sweep:"):
                engine.cache.clear()
                engine.telemetry.reset_all()
                st.session_state.last_result = None
                st.rerun()

        policy_df = pd.DataFrame(
            [
                {"Parameter": "Policy version", "Value": f"v{policy.version}"},
                {"Parameter": "Semantic cache cosine threshold", "Value": f"{policy.semantic_cache_threshold:.2f}"},
                {"Parameter": "Tier-1 max complexity cutoff", "Value": f"{policy.tier1_max_complexity:.2f}"},
                {"Parameter": "Tier-2 max complexity cutoff", "Value": f"{policy.tier2_max_complexity:.2f}"},
                {"Parameter": "Min confidence to stop early", "Value": f"{policy.min_confidence_to_stop:.2f}"},
                {"Parameter": "Target max escalation rate", "Value": f"{policy.target_escalation_rate:.0%}"},
            ]
        )
        st.dataframe(policy_df, hide_index=True, width="stretch", alt="Current self-optimizing policy thresholds")

    logs = engine.telemetry.recent_logs(limit=50)
    if logs:
        logs_df = pd.DataFrame(logs)
        with st.container(border=True):
            st.subheader("Recent inference telemetry", anchor=False)
            st.dataframe(
                logs_df[
                    [
                        "id",
                        "complexity_score",
                        "initial_tier",
                        "final_tier",
                        "model_used",
                        "cache_hit",
                        "used_rag",
                        "used_tool",
                        "escalated",
                        "confidence",
                        "total_tokens",
                        "baseline_tokens",
                        "latency_ms",
                        "execution_mode",
                        "rating",
                    ]
                ],
                hide_index=True,
                width="stretch",
                alt="Recent logged inference runs with routing tier, tokens, latency, and user ratings",
            )

    hist = engine.telemetry.policy_history(limit=15)
    if hist:
        with st.container(border=True):
            st.subheader("Policy adaptation history", anchor=False)
            st.dataframe(
                pd.DataFrame(hist)[["created_at", "version", "summary"]],
                hide_index=True,
                width="stretch",
                alt="Audit log of automatic policy threshold updates",
            )


elif active_view == "Architecture & specs":
    with st.container(border=True):
        st.subheader("Six-stage inference architecture (02SNH-AI-02)", anchor=False)
        st.mermaid_chart(
            """flowchart LR
    A["User Input (Text / Image)"] --> B["Stage 1: Complexity Estimator (<5 ms)"]
    B --> C{"Tier 0: Semantic Vector Cache"}
    C -- "Cosine >= 0.65" --> Z["Early Stop (0 Tokens, ~18 ms)"]
    C -- "Cache Miss" --> D["Stage 2: Dynamic Model/Tool Graph"]
    D --> E["Optional: Vector RAG / Safe Calculator / AST / Vision"]
    E --> F["Stage 3: Tier 1 / Tier 2 / Tier 3 Model"]
    F --> G["Stage 4: Confidence Estimator"]
    G -- "Confidence >= 0.72" --> H["Stage 5: Terminate & Cache"]
    G -- "Low Confidence" --> I["Stage 5: Auto-Escalate to Tier 3 Verifier"]
    I --> H
    H --> J["SQLite Telemetry + Self-Optimizer"]""",
            alt="Full six-stage NeuroRoute architecture diagram",
        )

    with st.container(border=True):
        st.subheader("System specifications & component inventory", anchor=False)
        mem_gb = round(psutil.virtual_memory().total / (1024**3), 1)
        specs_df = pd.DataFrame(
            [
                {
                    "Tier": spec.display_name,
                    "Model / Engine": spec.model_name,
                    "Role": spec.role,
                    "Input $/1M": f"${spec.input_cost_per_1m:.2f}",
                    "Output $/1M": f"${spec.output_cost_per_1m:.2f}",
                }
                for spec in MODEL_CATALOG.values()
            ]
        )
        st.dataframe(specs_df, hide_index=True, width="stretch", alt="NeuroRoute four-tier model and cache catalog")
        st.markdown(
            f"- **Compute / Host Environment:** `{platform.system()} {platform.release()}` · "
            f"`{psutil.cpu_count(logical=True)} logical CPU cores` · `{mem_gb} GB system RAM` · Python `3.12`\n"
            "- **Vector DB & Embeddings:** In-memory `scikit-learn` word+char TF-IDF cosine Vector Index (`data/knowledge_base.json`) + SQLite-persisted Semantic Vector Cache (`data/runtime/neuroroute.db`).\n"
            "- **External Tools:** AST-safe deterministic arithmetic evaluator (`safe_calculator`) & Python `ast` static code complexity analyzer (`code_ast_analyzer`).\n"
            "- **Self-Optimization Strategy:** Closed-loop policy tuner adjusts Tier-1 complexity cutoffs, semantic cache threshold, and confidence stop-gate from live escalation rates and 1–5 feedback."
        )
