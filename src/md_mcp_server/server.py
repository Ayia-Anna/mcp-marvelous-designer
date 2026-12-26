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
from .tools.knowledge_tools import register_knowledge_tools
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
            "Use md_list_instances when multiple Marvelous Designer windows are open, "
            "call md_get_status and md_get_scene_summary to obtain the active composite revision, "
            "for measured garments or home textiles consult md_list_pattern_templates and preview md_build_pattern_template, "
            "For independent gathered or flared panels consider fullness_panel. For temporary holds, local pulls and staged relaxation consult md_plan_tension. Checkpoint first and verify free edges. "
            "For continuous cloth without markers preview md_place_surface_sheet. Check native views and md_check_surface_crossings before confirming and after release. Use md_plan_layers in support order, usually inside out. Within garments consider draft.assembly and piece_stage. Inspect placement and settle each supported group before adding another. Never globally reset fitted pieces. "
            "preflight multi-pattern garments with md_build_garment_batch(dry_run=True), "
            "always pass expected_revision on mutations, bind available Avatar points or visually verify and confirm non-anchor placements by exact pattern name "
            "before calling md_simulate_drape, verify draping with md_review_drape or md_capture_views, "
            "and use md_restore_checkpoint to roll back blown-up simulations."
        ),
    )

    client = BridgeClientManager(cfg)
    knowledge = Knowledge.load() if knowledge_enabled else None
    if knowledge:
        register_knowledge_tools(mcp, knowledge)

    if "inspect" in cfg.toolsets:
        register_inspect_tools(mcp, client, cfg)
    if "authoring" in cfg.toolsets:
        register_authoring_tools(mcp, client, cfg, knowledge)
    if "simulation" in cfg.toolsets:
        simulate = register_simulation_tools(mcp, client, cfg)
    if "vision" in cfg.toolsets:
        register_vision_tools(mcp, client, cfg)

    if {"authoring", "simulation", "vision"}.issubset(cfg.toolsets):
        register_review_tool(mcp, client, cfg, simulate, knowledge)

    return mcp, client
