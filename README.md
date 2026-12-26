# Marvelous Designer MCP

A local MCP server and Python bridge for Marvelous Designer on Windows. Tested with Marvelous Designer 2025.1.107.

## Quick Start

### 1. Sync Environment & Initialize Security Policy

```powershell
uv sync --locked --all-extras
uv run md-mcp init-policy
uv run md-mcp plugin-path
```

Review `~/.md_mcp/policy.json` to adjust `read_only_asset_roots` and `writable_export_roots`. The repository directory and `Program Files` are permanently write-protected.

### 2. Start or Hot-Reload the Resident Bridge Plugin Inside Marvelous Designer

In Marvelous Designer, open **`Plugins` → `Python Editor`** (or register via **`Plug-in Manager` → `+ ADD`**) and run:

```python
import runpy

runpy.run_path(
    r"C:\Projects\mcp-marvelous-designer\plugin\md_mcp_plugin.py",
    run_name="__main__",
)
```

> Re-running `md_mcp_plugin.py` automatically stops the previous listener, retires its Win32 timer trampoline safely, and reloads all `md_bridge.*` submodules in dependency order.

- Check active instances: `uv run md-mcp instances`
- Emergency local stop for active simulations: `uv run md-mcp stop`

---

## Client Configuration

Replace the example checkout directory and YOUR_USER with your local paths.

### Google Antigravity (`~/.gemini/config/mcp_config.json`)

```json
{
  "mcpServers": {
    "marvelous_designer": {
      "command": "C:/Projects/mcp-marvelous-designer/.venv/Scripts/md-mcp-server.exe",
      "args": ["--transport", "stdio"],
      "timeoutSeconds": 120,
      "env": {
        "MD_MCP_POLICY_FILE": "C:/Users/YOUR_USER/.md_mcp/policy.json",
        "MD_MCP_VIEW_MAX_SIZE": "1024",
        "MD_MCP_LOG_LEVEL": "INFO"
      }
    }
  }
}
```

### OpenAI Codex (`~/.codex/config.toml`)

```toml
[mcp_servers.marvelous_designer]
command = "C:/Projects/mcp-marvelous-designer/.venv/Scripts/md-mcp-server.exe"
args = ["--transport", "stdio"]
startup_timeout_sec = 20
tool_timeout_sec = 120

[mcp_servers.marvelous_designer.env]
MD_MCP_POLICY_FILE = "C:/Users/YOUR_USER/.md_mcp/policy.json"
MD_MCP_VIEW_MAX_SIZE = "1024"
MD_MCP_LOG_LEVEL = "INFO"
```

---

## Testing & Packaging

```powershell
uv run --no-sync ruff check plugin src tests
uv run --no-sync pytest -q
uv build --wheel
```

### Operational Notes & Safety Boundaries

- **Use Save As after checkpoint operations.** On MD 2025.1.107, export and restore changed the active project path in live testing. The bridge now separates temporary work files from recovery snapshots. When `working_copy_active` is true, use Save As outside the runtime directory to keep your edits. Ctrl+S may only update a temporary file. Test writes on disposable projects.
- **World Camera vs. Avatar Facing**: Standard 3D camera indices (`2, 4, 8, 6`) align to Marvelous Designer's **world scene axes** (`SCENE WORLD: FRONT/RIGHT/BACK/LEFT`); if an animated avatar walks sideways along `±X`, world `FRONT (cam=2)` shows the character's side profile.
- **Strict Optimistic Concurrency**: Every scene-modifying tool requires `expected_revision` from `md_get_scene_summary` / `md_get_status`. Concurrent conflicting writes fail safely with `STALE_TARGET`.
