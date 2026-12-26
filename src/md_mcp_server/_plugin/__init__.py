"""Resolve the bundled bridge in wheels and the same sources in editable checkouts."""

from pathlib import Path

_here = Path(__file__).resolve().parent
_src = _here.parent.parent
_source = _src.parent / "plugin"
if (
    _src.name == "src"
    and not (_here / "md_bridge").is_dir()
    and (_src.parent / "pyproject.toml").is_file()
    and (_source / "md_mcp_plugin.py").is_file()
):
    __path__.append(str(_source))
