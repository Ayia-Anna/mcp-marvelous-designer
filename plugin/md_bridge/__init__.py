"""Zero-dependency Marvelous Designer internal MCP bridge package.

Uses only Python 3.11 standard library modules plus Marvelous Designer's
embedded Python API modules when running inside the host process.
"""

from __future__ import annotations

BRIDGE_PROTOCOL_VERSION = "1.0"
__version__ = "0.2.0"

__all__ = [
    "BRIDGE_PROTOCOL_VERSION",
    "__version__",
]
