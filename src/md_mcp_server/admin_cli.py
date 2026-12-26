"""Local administrative CLI (`md-mcp`) for policy setup, emergency sim stop, and plugin paths."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Reuse policy module from plugin/ when running from repo checkout, or fallback cleanly
_REPO_ROOT = Path(__file__).resolve().parents[2]
_PLUGIN_DIR = Path(__file__).resolve().parent / "_plugin"
if not _PLUGIN_DIR.is_dir():
    _PLUGIN_DIR = _REPO_ROOT / "plugin"
if _PLUGIN_DIR.is_dir() and str(_PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_DIR))

from .config import ServerConfig  # noqa: E402
from .ipc_client import BridgeClientManager  # noqa: E402


def build_admin_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-mcp",
        description="Local management utility for Marvelous Designer MCP",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-policy", help="Initialize or inspect ~/.md_mcp/policy.json")
    p_init.add_argument("--state-dir", default=None, help="Override state directory (default: ~/.md_mcp)")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing policy.json with defaults")

    p_stop = sub.add_parser("stop", help="Trigger emergency STOP_SIM beacon to abort active simulation")
    p_stop.add_argument("--instance", default=None, help="Target instance_id (default: all active instances)")
    p_stop.add_argument("--state-dir", default=None, help="Override state directory")

    p_inst = sub.add_parser("instances", help="List currently online Marvelous Designer bridge instances")
    p_inst.add_argument("--state-dir", default=None, help="Override state directory")

    sub.add_parser("plugin-path", help="Print paths to md_mcp_plugin.py and md_phase0_probe.py")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_admin_parser().parse_args(argv)
    cfg = ServerConfig.from_env()
    if getattr(args, "state_dir", None):
        cfg.state_dir = Path(args.state_dir).expanduser().resolve(strict=False)
        cfg.policy_file = (cfg.state_dir / "policy.json").resolve(strict=False)

    if args.command == "plugin-path":
        info = {
            "resident_plugin": str((_PLUGIN_DIR / "md_mcp_plugin.py").resolve(strict=False)),
            "phase0_probe": str((_PLUGIN_DIR / "md_phase0_probe.py").resolve(strict=False)),
        }
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    if args.command == "init-policy":
        from md_bridge.policy import SecurityPolicy

        target = cfg.policy_file or (cfg.state_dir / "policy.json")
        if args.force or not target.exists():
            policy = SecurityPolicy.build_default(state_dir=cfg.state_dir)
            policy.save(target)
        else:
            policy = SecurityPolicy.load_or_create(policy_path=target, state_dir=cfg.state_dir)
        for wr in policy.writable_export_roots:
            wr.mkdir(parents=True, exist_ok=True)
        print(json.dumps(policy.to_public_summary(), indent=2, ensure_ascii=False))
        return 0

    client = BridgeClientManager(cfg)
    try:
        if args.command == "instances":
            insts = [i.to_public_dict() for i in client.discover_instances(prune_dead=True)]
            print(json.dumps({"instance_count": len(insts), "instances": insts}, indent=2, ensure_ascii=False))
            return 0

        if args.command == "stop":
            insts = client.discover_instances(prune_dead=True)
            if args.instance:
                insts = [i for i in insts if i.instance_id == args.instance]
            signaled: list[str] = []
            for inst in insts:
                rdir = cfg.runtime_dir(inst.instance_id)
                rdir.mkdir(parents=True, exist_ok=True)
                (rdir / "STOP_SIM").write_text("stop\n", encoding="utf-8")
                try:
                    client.call("operation.cancel", {}, instance_id=inst.instance_id, timeout_sec=2.0)
                except Exception:
                    pass
                signaled.append(inst.instance_id)
            print(json.dumps({"signaled_instances": signaled}, indent=2, ensure_ascii=False))
            return 0
    finally:
        client.close_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
