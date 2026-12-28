"""Marvelous Designer MCP Server assembly and stdio logging isolation."""

from __future__ import annotations

import logging
import sys

from mcp.server.mcpserver import MCPServer

from .config import ServerConfig
from .ipc_client import BridgeClientManager
from .knowledge import Knowledge
from .tools import (
    register_authoring_tools,
    register_inspect_tools,
    register_simulation_tools,
    register_vision_tools,
)
from .tools.channel_tools import register_channel_tools
from .tools.dart_tools import register_dart_tools
from .tools.fold_tools import register_fold_tools
from .tools.knowledge_tools import register_knowledge_tools
from .tools.native_tools import register_native_tools
from .tools.panel_fold_tools import register_panel_fold_tools
from .tools.project_tools import register_project_tools
from .tools.review_tools import register_review_tool


def configure_stderr_logging(level: str = "INFO") -> None:
    """Route all Python logging strictly to stderr so stdout remains pure MCP JSON-RPC."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))


def create_server(
    config: ServerConfig | None = None,
) -> tuple[MCPServer, BridgeClientManager]:
    cfg = config or ServerConfig.from_env()
    configure_stderr_logging(cfg.log_level)

    knowledge_enabled = bool({"authoring", "knowledge"}.intersection(cfg.toolsets))
    discovery = (
        "Before planning, split the request into supports, components and operations. "
        "Use md_search_knowledge for relevant components or symptoms, then md_get_construction_guide "
        "with relevant ids (also supplied in knowledge.ids). Follow used_by to combinations, "
        "or search kind=style. Use md_plan_construction on a combination or style ID. "
        "Follow its schedule and verify manual joins. Apply compatible steps and checks, "
        "adapt examples to measurements, and search again on failed checks. "
        "When learning from references, isolate the construction principle. Draft from measured "
        "inputs, select finishes separately and design original colors and patterns. "
        "Keep study materials private and preserve required attribution for licensed assets. "
        if knowledge_enabled
        else ""
    )
    offline_only = set(cfg.toolsets) == {"knowledge"}
    mcp = MCPServer(
        name="marvelous_designer",
        instructions=(
            f"Offline construction library. {discovery}Other tools in examples require a separate enabled toolset."
            if offline_only
            else f"Marvelous Designer MCP Server. {discovery}"
            "For a custom component list use md_plan_layers. For one template or a scheduled stage, "
            "consult md_list_pattern_templates and preview md_build_pattern_template. "
            "Use md_build_garment_batch(dry_run=True) for custom 2D geometry. "
            "For new sheets preview md_place_surface_sheet. For existing editable panels, save a project, inspect it with md_inspect_native_project, measure marker-free supports with md_measure_support_sections and preview md_prepare_native_copy for placement and physical edits. "
            "Use md_plan_elastic_channel for shared seam lengths and parallel rows of elastic. "
            "For fitted torso darts, use md_fit_darts on the avatar before drafting and review after release. "
            "For repeated sectors plan with md_plan_segmented_arc and follow each stage's place_preview. "
            "Use fullness_panel for independent gathered or flared panels and md_plan_tension for temporary holds. "
            "Choose the active instance with md_list_instances. Read md_get_scene_summary before writes "
            "and pass expected_revision. Check the active save path and use md_save_project for a permanent copy. "
            "Settle supported groups in order, usually inside out. Check draft.assembly and piece_stage. "
            "Inspect views and md_check_surface_crossings before simulation and after release. "
            "Probe saved cloth with md_measure_panel_folds or md_measure_seam_folds across a join. "
            "An anchor binding alone cannot verify placement. Never globally reset fitted layers. "
            "Confirm unanchored pieces by exact name before md_simulate_drape. "
            "Review with md_review_drape or md_capture_views. Restore a checkpoint if simulation fails."
        ),
    )

    client = BridgeClientManager(cfg)
    knowledge = Knowledge.load() if knowledge_enabled else None
    if knowledge:
        register_knowledge_tools(mcp, knowledge)

    if "inspect" in cfg.toolsets:
        register_inspect_tools(mcp, client, cfg)
    if "authoring" in cfg.toolsets:
        register_channel_tools(mcp, knowledge)
        register_dart_tools(mcp, client, cfg, knowledge)
        register_authoring_tools(mcp, client, cfg, knowledge)
        register_project_tools(mcp, client, cfg)
        register_fold_tools(mcp, cfg)
        register_native_tools(mcp, client, cfg, knowledge)
        register_panel_fold_tools(mcp, cfg, knowledge)
    if "simulation" in cfg.toolsets:
        simulate = register_simulation_tools(mcp, client, cfg)
    if "vision" in cfg.toolsets:
        register_vision_tools(mcp, client, cfg)

    if {"authoring", "simulation", "vision"}.issubset(cfg.toolsets):
        register_review_tool(mcp, client, cfg, simulate, knowledge)

    return mcp, client
