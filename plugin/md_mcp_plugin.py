"""Marvelous Designer Plug-in Manager & Python Editor entry point.

How to load inside Marvelous Designer:
- Option A (Permanent): Plugins -> Plug-in Manager -> + ADD -> select `md_mcp_plugin.py`.
- Option B (Interactive): Plugins -> Python Editor -> Open `md_mcp_plugin.py` -> Run.

Re-running this file safely tears down any previous generation's socket and
Win32 timer before starting a fresh listener instance.
"""

from __future__ import annotations

import importlib
import os
import secrets
import sys
from pathlib import Path
from typing import Any

# Ensure `plugin/` is on sys.path so `import md_bridge` works regardless of MD's CWD
_PLUGIN_DIR = Path(__file__).resolve().parent
if str(_PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_DIR))

from md_bridge.capability_probe import HostModules, probe_capabilities  # noqa: E402
from md_bridge.framing_server import NonBlockingFramingServer  # noqa: E402
from md_bridge.handlers_scene import SceneBridgeDispatcher  # noqa: E402
from md_bridge.operations import OperationManager  # noqa: E402
from md_bridge.policy import SecurityPolicy, default_state_dir  # noqa: E402
from md_bridge.timer_pump import (  # noqa: E402
    Win32MainThreadTimerPump,
    get_or_init_runtime_slot,
)

# Dependency-ordered submodules reloaded on interactive Python Editor hot-reload
# (`timer_pump` is intentionally excluded so retired Win32 trampolines & slot stay intact)
_RELOADABLE_SUBMODULES = (
    "md_bridge.errors",
    "md_bridge.policy",
    "md_bridge.capability_probe",
    "md_bridge.operations",
    "md_bridge.camera",
    "md_bridge.checkpoint_ring",
    "md_bridge.inputs",
    "md_bridge.detailing",
    "md_bridge.readback",
    "md_bridge.bindings",
    "md_bridge.project_io",
    "md_bridge.sheet_geometry",
    "md_bridge.simulation",
    "md_bridge.handlers_authoring",
    "md_bridge.spatial",
    "md_bridge.handlers_scene",
    "md_bridge.framing_server",
)


def reload_bridge_submodules() -> None:
    """Reload md_bridge code modules in dependency order after tearing down an old instance."""
    importlib.invalidate_caches()
    for mod_name in _RELOADABLE_SUBMODULES:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            importlib.reload(mod)


class MarvelousDesignerMCPBridge:
    """Lifecycle wrapper combining timer pump, framing server, and dispatcher."""

    def __init__(
        self,
        *,
        host_modules: HostModules | None = None,
        state_dir: Path | None = None,
        port: int | None = None,
        interval_ms: int = 25,
        require_gui_window: bool = True,
    ) -> None:
        slot = get_or_init_runtime_slot()
        self.instance_gen = int(slot.get("active_generation", 0)) + 1
        self.host_modules = host_modules or HostModules.load_from_host()
        self.capabilities = probe_capabilities(self.host_modules)
        self.state_dir = state_dir or default_state_dir()
        self.policy = SecurityPolicy.load_or_create(state_dir=self.state_dir)

        ver_slug = self.capabilities.host_version.replace(".", "_")
        self.instance_id = (
            f"md_{ver_slug}_pid{os.getpid()}_g{self.instance_gen}_{secrets.token_hex(3)}"
        )
        self.runtime_dir = self.policy.ensure_runtime_dir(self.instance_id)
        self.operations = OperationManager(self.instance_gen, self.runtime_dir)

        self.pump: Win32MainThreadTimerPump | None = None
        self.dispatcher = SceneBridgeDispatcher(
            instance_id=self.instance_id,
            instance_gen=self.instance_gen,
            host=self.host_modules,
            capabilities=self.capabilities,
            policy=self.policy,
            operations=self.operations,
            pump_diagnostics_fn=lambda: self.pump.diagnostics() if self.pump else None,
        )
        self.server = NonBlockingFramingServer(
            self.dispatcher,
            port=port,
            state_dir=self.state_dir,
        )
        self.interval_ms = interval_ms
        self.require_gui_window = require_gui_window

    def start(
        self, *, use_timer_pump: bool = True, manage_singleton: bool = True
    ) -> dict[str, Any]:
        slot = get_or_init_runtime_slot()
        if manage_singleton:
            prev_bridge: MarvelousDesignerMCPBridge | None = slot.get("active_bridge")
            if prev_bridge is not None and prev_bridge is not self:
                prev_bridge.stop()

        bound_port = self.server.start()
        if use_timer_pump:
            self.pump = Win32MainThreadTimerPump(
                self.server.tick,
                interval_ms=self.interval_ms,
                require_gui_window=self.require_gui_window,
            )
            try:
                self.pump.start()
            except Exception:
                self.server.stop()
                raise

        if manage_singleton:
            slot["active_bridge"] = self
        return {
            "instance_id": self.instance_id,
            "instance_gen": self.instance_gen,
            "host": self.server.host,
            "port": bound_port,
            "md_version": self.capabilities.host_version,
            "policy_file": str(self.policy.policy_file) if self.policy.policy_file else None,
        }

    def stop(self) -> dict[str, Any]:
        slot = get_or_init_runtime_slot()
        pump_res = self.pump.stop() if self.pump is not None else None
        self.server.stop()
        if slot.get("active_bridge") is self:
            slot["active_bridge"] = None
        return {
            "stopped": True,
            "instance_id": self.instance_id,
            "pump": pump_res,
        }


def start_bridge() -> dict[str, Any]:
    slot = get_or_init_runtime_slot()
    prev_bridge: MarvelousDesignerMCPBridge | None = slot.get("active_bridge")
    if prev_bridge is not None:
        prev_bridge.stop()
    # An explicit stop clears the active slot but leaves imported modules cached.
    reload_bridge_submodules()

    # Re-bind reloaded classes after interactive hot-reload
    from md_bridge.capability_probe import HostModules as _HM
    from md_bridge.capability_probe import probe_capabilities as _pc
    from md_bridge.framing_server import NonBlockingFramingServer as _FS
    from md_bridge.handlers_scene import SceneBridgeDispatcher as _SBD
    from md_bridge.operations import OperationManager as _OM
    from md_bridge.policy import SecurityPolicy as _SP
    from md_bridge.policy import default_state_dir as _dsd

    globals().update(
        {
            "HostModules": _HM,
            "probe_capabilities": _pc,
            "NonBlockingFramingServer": _FS,
            "SceneBridgeDispatcher": _SBD,
            "OperationManager": _OM,
            "SecurityPolicy": _SP,
            "default_state_dir": _dsd,
        }
    )

    bridge = MarvelousDesignerMCPBridge()
    info = bridge.start(use_timer_pump=True)
    print(
        f"[MD-MCP] Started resident bridge '{info['instance_id']}' "
        f"on {info['host']}:{info['port']} (MD {info['md_version']})"
    )
    return info


def stop_bridge() -> dict[str, Any]:
    slot = get_or_init_runtime_slot()
    prev_bridge: MarvelousDesignerMCPBridge | None = slot.get("active_bridge")
    if prev_bridge is None:
        print("[MD-MCP] No active bridge instance to stop.")
        return {"stopped": False}
    res = prev_bridge.stop()
    print(f"[MD-MCP] Stopped bridge '{res.get('instance_id')}'.")
    return res


def DoFunction() -> None:
    """Entry point invoked when clicked inside Marvelous Designer Plug-in Manager."""
    start_bridge()


if __name__ == "__main__":
    start_bridge()
