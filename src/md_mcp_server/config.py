"""Configuration management for the external Marvelous Designer MCP Server."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TOOLSETS = ("inspect", "authoring", "simulation", "vision")


@dataclass
class ServerConfig:
    transport: str = "stdio"
    state_dir: Path = Path.home() / ".md_mcp"
    policy_file: Path | None = None
    view_max_size: int = 1024
    default_timeout_sec: float = 30.0
    toolsets: tuple[str, ...] = DEFAULT_TOOLSETS
    log_level: str = "INFO"

    def read_policy(self) -> dict:
        policy = self.policy_file or self.state_dir / "policy.json"
        return json.loads(policy.read_text(encoding="utf-8")) if policy.is_file() else {}

    def runtime_dir(self, instance_id: str) -> Path:
        if not instance_id or any(sep in instance_id for sep in ("/", "\\", "..")):
            raise ValueError("Invalid instance runtime directory.")
        override = self.read_policy().get("private_runtime_dir")
        root = (Path(override).expanduser() if override else self.state_dir / "runtime").resolve(
            strict=False
        )
        candidate = root / instance_id
        if candidate.is_symlink():
            raise ValueError("Invalid symlinked instance runtime directory.")
        path = candidate.resolve(strict=False)
        if path.parent != root:
            raise ValueError("Invalid instance runtime directory.")
        return path

    @classmethod
    def from_env(cls) -> ServerConfig:
        state_raw = os.environ.get("MD_MCP_STATE_DIR", "").strip()
        state_dir = (
            Path(state_raw).expanduser().resolve(strict=False)
            if state_raw
            else (Path.home() / ".md_mcp").resolve(strict=False)
        )
        policy_raw = os.environ.get("MD_MCP_POLICY_FILE", "").strip()
        policy_file = (
            Path(policy_raw).expanduser().resolve(strict=False)
            if policy_raw
            else (state_dir / "policy.json").resolve(strict=False)
        )
        size_raw = os.environ.get("MD_MCP_VIEW_MAX_SIZE", "1024").strip()
        try:
            view_max_size = max(256, min(2048, int(size_raw)))
        except ValueError:
            view_max_size = 1024

        timeout_raw = os.environ.get("MD_MCP_TIMEOUT_SEC", "30.0").strip()
        try:
            timeout_sec = max(3.0, min(300.0, float(timeout_raw)))
        except ValueError:
            timeout_sec = 30.0

        toolsets_raw = os.environ.get("MD_MCP_TOOLSETS", "").strip()
        if toolsets_raw:
            parsed_ts = tuple(t.strip().lower() for t in toolsets_raw.split(",") if t.strip())
            toolsets = parsed_ts or DEFAULT_TOOLSETS
        else:
            toolsets = DEFAULT_TOOLSETS

        log_level = os.environ.get("MD_MCP_LOG_LEVEL", "INFO").strip().upper() or "INFO"

        return cls(
            transport="stdio",
            state_dir=state_dir,
            policy_file=policy_file,
            view_max_size=view_max_size,
            default_timeout_sec=timeout_sec,
            toolsets=toolsets,
            log_level=log_level,
        )
