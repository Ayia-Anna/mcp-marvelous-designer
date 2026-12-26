"""Phase 0 one-shot non-resident diagnostic probe for Marvelous Designer.

Run this script once inside Marvelous Designer's Python Editor (`Plugins -> Python Editor`)
to capture live ground-truth runtime data without starting a resident socket server:
- Python version, executable, sys.path, OS thread ID vs main GUI window thread ID;
- Exact importable modules (`import_api`, `export_api`, `pattern_api`, `fabric_api`,
  `utility_api`, `ApiTypes`, `gui_api`, `rest_api`) and full `dir()` symbol lists;
- `ApiTypes.ImportExportOption` / `ExportUSDOption` / `WindControllerOptions` attributes;
- Live capability tier summary written to `~/.md_mcp/runtime/phase0_probe_latest.json`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_PLUGIN_DIR = Path(__file__).resolve().parent
if str(_PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_DIR))

from md_bridge.capability_probe import HostModules, probe_capabilities  # noqa: E402
from md_bridge.policy import SecurityPolicy  # noqa: E402
from md_bridge.timer_pump import (  # noqa: E402
    find_process_gui_thread_ids,
    get_current_os_thread_id,
)


def _inspect_object_fields(obj_cls: Any) -> dict[str, Any]:
    info: dict[str, Any] = {"instantiable": False, "attributes": []}
    try:
        inst = obj_cls()
        info["instantiable"] = True
        attrs = [a for a in dir(inst) if not a.startswith("__")]
        sample_vals: dict[str, Any] = {}
        for a in attrs[:80]:
            try:
                v = getattr(inst, a)
                if isinstance(v, (bool, int, float, str)):
                    sample_vals[a] = v
                else:
                    sample_vals[a] = type(v).__name__
            except Exception as exc:
                sample_vals[a] = f"<error: {type(exc).__name__}>"
        info["attributes"] = attrs
        info["sample_defaults"] = sample_vals
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        info["attributes"] = [a for a in dir(obj_cls) if not a.startswith("__")]
    return info


def run_phase0_probe() -> Path:
    host = HostModules.load_from_host()
    matrix = probe_capabilities(host)
    policy = SecurityPolicy.load_or_create()
    runtime_dir = policy.ensure_runtime_dir()

    script_tid = get_current_os_thread_id()
    gui_tids = find_process_gui_thread_ids(os.getpid())

    module_symbols: dict[str, list[str]] = {}
    module_docstrings: dict[str, dict[str, str]] = {}
    for name, mod in sorted(host.modules.items()):
        syms = sorted(a for a in dir(mod) if not a.startswith("__"))
        module_symbols[name] = syms
        docs: dict[str, str] = {}
        for sym in syms:
            attr = getattr(mod, sym, None)
            doc = getattr(attr, "__doc__", None)
            if isinstance(doc, str) and doc.strip():
                docs[sym] = doc.strip()
        if docs:
            module_docstrings[name] = docs

    api_types_detail: dict[str, Any] = {}
    api_types_mod = host.get("ApiTypes")
    if api_types_mod is not None:
        for cls_name in (
            "ImportExportOption",
            "ExportUSDOption",
            "WindControllerOptions",
            "ImportZPRJOption",
            "ImportDxfOption",
            "ExportDxfOption",
        ):
            cls_obj = getattr(api_types_mod, cls_name, None)
            if cls_obj is not None:
                api_types_detail[cls_name] = _inspect_object_fields(cls_obj)

    report = {
        "timestamp": time.time(),
        "pid": os.getpid(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": sys.platform,
        "thread_check": {
            "script_os_thread_id": script_tid,
            "visible_gui_window_thread_ids": gui_tids,
            "runs_on_gui_main_thread": (script_tid in gui_tids) if gui_tids else None,
        },
        "capability_matrix": matrix.to_dict(),
        "module_symbol_counts": {k: len(v) for k, v in module_symbols.items()},
        "module_symbols": module_symbols,
        "module_docstrings": module_docstrings,
        "api_types_inspection": api_types_detail,
    }

    ts_str = time.strftime("%Y%m%d_%H%M%S")
    dated_out = runtime_dir / f"phase0_probe_{ts_str}.json"
    latest_out = runtime_dir / "phase0_probe_latest.json"

    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    dated_out.write_text(serialized, encoding="utf-8")
    latest_out.write_text(serialized, encoding="utf-8")

    print(f"[MD-MCP Phase 0] Probe report saved to: {latest_out}")
    print(
        f"[MD-MCP Phase 0] MD Version={matrix.host_version} | "
        f"Modules={matrix.available_modules} | "
        f"GUI Thread Match={report['thread_check']['runs_on_gui_main_thread']}"
    )
    return latest_out


def DoFunction() -> None:
    run_phase0_probe()


if __name__ == "__main__":
    run_phase0_probe()
