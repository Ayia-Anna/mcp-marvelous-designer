"""CLI entrypoint (`md-mcp-server`) for MCP stdio communication."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import DEFAULT_TOOLSETS, ServerConfig
from .server import configure_stderr_logging, create_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-mcp-server",
        description="Model Context Protocol (MCP) server for Marvelous Designer",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio"],
        default="stdio",
        help="MCP transport mode (Phase 1 implements stdio).",
    )
    parser.add_argument(
        "--state-dir",
        default=None,
        help="Override state directory containing instances/, policy.json, and runtime/ (default: ~/.md_mcp).",
    )
    parser.add_argument(
        "--policy-file",
        default=None,
        help="Override path to local security policy JSON (default: ~/.md_mcp/policy.json).",
    )
    parser.add_argument(
        "--view-max-size",
        type=int,
        default=None,
        help="Default max pixel size for 2D blueprint / 3D contact sheet PNGs (default: 1024).",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=None,
        help="Default internal IPC timeout in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--toolsets",
        default=None,
        help=f"Comma-separated toolsets (default: {','.join(DEFAULT_TOOLSETS)}). "
        "Authoring includes knowledge. Select knowledge alone for offline retrieval.",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="Logging level written strictly to stderr (DEBUG, INFO, WARNING, ERROR).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = ServerConfig.from_env()

    if args.transport:
        cfg.transport = args.transport
    if args.state_dir:
        cfg.state_dir = Path(args.state_dir).expanduser().resolve(strict=False)
        if not args.policy_file:
            cfg.policy_file = (cfg.state_dir / "policy.json").resolve(strict=False)
    if args.policy_file:
        cfg.policy_file = Path(args.policy_file).expanduser().resolve(strict=False)
    if args.view_max_size is not None:
        cfg.view_max_size = max(256, min(2048, int(args.view_max_size)))
    if args.timeout_sec is not None:
        cfg.default_timeout_sec = max(3.0, min(300.0, float(args.timeout_sec)))
    if args.toolsets:
        parsed = tuple(t.strip().lower() for t in args.toolsets.split(",") if t.strip())
        cfg.toolsets = parsed or DEFAULT_TOOLSETS
    if args.log_level:
        cfg.log_level = args.log_level.strip().upper()

    configure_stderr_logging(cfg.log_level)
    mcp, client = create_server(cfg)
    try:
        mcp.run(transport="stdio")
    finally:
        client.close_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
