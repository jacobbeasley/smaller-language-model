"""Plain-English Dataset Recipes & 3-Step Prompt Chains."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from smallerlm.config.schema import DatasetRecipeConfig


RECIPE_METADATA: Dict[str, Dict[str, str]] = {
    "domain_series": {
        "title": "Domain Prompt Series (From Scratch)",
        "description": "3-step chain: Topic/Persona Expansion -> Varied Instructions -> Frontier Expert Responses.",
        "default_format": "chatml",
    },
    "docs_to_qa": {
        "title": "Documents-to-Training Data",
        "description": "Chunks .txt, .md, .csv, .pdf, or .docx files into grounded Q&A and instruction pairs.",
        "default_format": "chatml",
    },
    "dpo_pairs": {
        "title": "Preference / Alignment Pairs (DPO / KTO)",
        "description": "Generates Chosen (frontier) vs. Rejected (smaller/constrained) pairs for alignment.",
        "default_format": "dpo",
    },
    "mcp_traces": {
        "title": "Tool-Use & MCP Traces (Agent Tuning)",
        "description": "Reads enabled MCP tool JSON schemas and generates valid multi-turn tool-calling trajectories.",
        "default_format": "chatml",
    },
}


def build_prompt_chain(
    cfg: DatasetRecipeConfig,
    mcp_tools: List[Dict[str, Any]] | None = None,
) -> Dict[str, str]:
    domain = cfg.domain_description or "General helpful assistant domain"
    seeds_text = "\n".join(f"- {s}" for s in cfg.seed_examples[:10]) if cfg.seed_examples else "(none)"

    if cfg.recipe_type == "docs_to_qa":
        return {
            "step1_topics": cfg.topic_prompt or f"Identify key concepts and edge cases in each document chunk for: {domain}",
            "step2_instructions": cfg.instruction_prompt or "Write realistic user questions or tasks grounded strictly in the provided chunk.",
            "step3_responses": cfg.response_prompt or "Provide accurate, concise expert answers citing only facts from the chunk.",
        }
    if cfg.recipe_type == "dpo_pairs":
        return {
            "step1_topics": cfg.topic_prompt or f"Generate challenging alignment scenarios for: {domain}",
            "step2_instructions": cfg.instruction_prompt or "Write prompts where subtle reasoning or tone matters.",
            "step3_responses": cfg.response_prompt or "Produce a high-quality Chosen response and a flawed/terse Rejected response.",
        }
    if cfg.recipe_type == "mcp_traces":
        tools_json = json.dumps(mcp_tools or [], indent=2)
        return {
            "step1_topics": cfg.topic_prompt or f"Design user requests requiring tool use for: {domain}\nAvailable tools:\n{tools_json}",
            "step2_instructions": cfg.instruction_prompt or "Create multi-turn user queries that require invoking one or more MCP tools.",
            "step3_responses": cfg.response_prompt or "Generate valid tool_calls JSON arguments, simulated tool output, and final grounded answer.",
        }
    # Default: domain_series
    return {
        "step1_topics": cfg.topic_prompt or f"Expand '{domain}' into diverse subtopics, user personas, and difficulty levels.\nSeed examples:\n{seeds_text}",
        "step2_instructions": cfg.instruction_prompt or "For each subtopic/persona, craft a varied, natural user instruction.",
        "step3_responses": cfg.response_prompt or "Generate a clear, accurate frontier expert response following the instruction.",
    }
