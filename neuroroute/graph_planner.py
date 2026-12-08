"""Stage 2: Dynamic Model/Tool Computational Graph Generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import networkx as nx

from neuroroute.estimator import ComplexityAssessment


@dataclass
class ExecutionPlan:
    """Directed Acyclic Graph (DAG) describing the chosen computational pathway."""

    nodes: List[Dict[str, str]]
    edges: List[Tuple[str, str]]
    path_summary: str
    mermaid_diagram: str


def build_execution_graph(
    assessment: ComplexityAssessment,
    cache_hit: bool = False,
    escalated: bool = False,
) -> ExecutionPlan:
    """Dynamically assemble the execution DAG for the current input."""
    graph = nx.DiGraph()

    def add_node(node_id: str, label: str, kind: str, status: str = "active") -> None:
        graph.add_node(node_id, label=label, kind=kind, status=status)

    add_node("input", "User Input", "io")
    add_node(
        "estimator",
        f"Complexity Estimator ({assessment.complexity_score:.2f} · {assessment.complexity_label})",
        "router",
    )
    add_node("cache", "Tier 0: Semantic Cache", "cache", status="hit" if cache_hit else "checked")
    graph.add_edge("input", "estimator")
    graph.add_edge("estimator", "cache")

    if cache_hit:
        add_node("output", "Output (0 LLM Tokens)", "io")
        graph.add_edge("cache", "output")
    else:
        pre_model_anchor = "cache"
        enrichment_nodes: List[str] = []

        if assessment.needs_vision:
            add_node("vision", "Multimodal Vision Encoder", "modality")
            graph.add_edge(pre_model_anchor, "vision")
            enrichment_nodes.append("vision")
        if assessment.needs_rag:
            add_node("rag", "Vector RAG Retriever", "retrieval")
            graph.add_edge(pre_model_anchor, "rag")
            enrichment_nodes.append("rag")
        if assessment.needs_tool and assessment.tool_name:
            add_node("tool", f"Tool: {assessment.tool_name}", "tool")
            graph.add_edge(pre_model_anchor, "tool")
            enrichment_nodes.append("tool")

        tier_labels = {
            "tier1_fast": "Tier 1: Fast Small Model",
            "tier2_balanced": "Tier 2: Balanced Medium Model",
            "tier3_reasoning": "Tier 3: Frontier Reasoning Model",
        }
        primary_label = tier_labels.get(assessment.selected_tier, assessment.selected_tier)
        add_node("primary_model", primary_label, "model")

        if enrichment_nodes:
            for src in enrichment_nodes:
                graph.add_edge(src, "primary_model")
        else:
            graph.add_edge("cache", "primary_model")

        add_node("confidence", "Confidence Estimator", "check")
        graph.add_edge("primary_model", "confidence")

        last_node = "confidence"
        if escalated:
            add_node("escalate", "Auto-Escalation -> Tier 3 Verifier", "escalation")
            graph.add_edge("confidence", "escalate")
            last_node = "escalate"
        elif assessment.needs_verification:
            add_node("verifier", "Secondary Verifier Critic", "verifier")
            graph.add_edge("confidence", "verifier")
            last_node = "verifier"

        add_node("output", "Final Verified Output", "io")
        graph.add_edge(last_node, "output")

    nodes = [
        {
            "id": nid,
            "label": attrs["label"],
            "kind": attrs["kind"],
            "status": attrs["status"],
        }
        for nid, attrs in graph.nodes(data=True)
    ]
    edges = list(graph.edges())

    # Build readable path summary & Mermaid graph
    ordered_labels = [graph.nodes[n]["label"] for n in nx.topological_sort(graph)]
    path_summary = " → ".join(ordered_labels)

    mermaid_lines = ["flowchart LR"]
    for nid, attrs in graph.nodes(data=True):
        safe_label = attrs["label"].replace('"', "'")
        mermaid_lines.append(f'    {nid}["{safe_label}"]')
    for src, dst in edges:
        mermaid_lines.append(f"    {src} --> {dst}")

    return ExecutionPlan(
        nodes=nodes,
        edges=edges,
        path_summary=path_summary,
        mermaid_diagram="\n".join(mermaid_lines),
    )
