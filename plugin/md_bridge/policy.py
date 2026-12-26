"""Independent local security policy loader and path sandbox enforcement.

Because environment variables passed to an external MCP server do not enter an
already-running Marvelous Designer process, both the internal plugin and the
external server enforce the same user-private policy file (`~/.md_mcp/policy.json`).
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class PolicyViolationError(PermissionError):
    """Raised when a path or action violates the local security policy."""


def default_state_dir() -> Path:
    override = os.environ.get("MD_MCP_STATE_DIR")
    if override and override.strip():
        return Path(override.strip()).expanduser().resolve(strict=False)
    return (Path.home() / ".md_mcp").resolve(strict=False)


def default_policy_path(state_dir: Path | None = None) -> Path:
    override = os.environ.get("MD_MCP_POLICY_FILE")
    if override and override.strip():
        return Path(override.strip()).expanduser().resolve(strict=False)
    base = state_dir or default_state_dir()
    return (base / "policy.json").resolve(strict=False)


def restrict_path_to_current_user(target: Path) -> None:
    """Abort initialization when the requested permission change fails."""
    try:
        if os.name == "nt":
            username = os.environ.get("USERNAME", "").strip()
            userdomain = os.environ.get("USERDOMAIN", "").strip()
            principal = f"{userdomain}\\{username}" if userdomain and username else username
            if not principal:
                raise PolicyViolationError("Unable to identify Windows user.")
            perm = "(OI)(CI)F" if target.is_dir() else "F"
            subprocess.run(
                [
                    "icacls",
                    str(target),
                    "/inheritance:r",
                    "/grant:r",
                    f"{principal}:{perm}",
                ],
                creationflags=subprocess.CREATE_NO_WINDOW,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        else:
            mode = 0o700 if target.is_dir() else 0o600
            os.chmod(target, mode)
    except (OSError, subprocess.SubprocessError) as exc:
        raise PolicyViolationError(f"Could not set private permissions on {target}") from exc


def _is_relative_to(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _code_root(module: Path) -> Path:
    """Identify checkout, wheel or standalone plugin by layout, not ancestor depth."""
    bridge = module.resolve().parent
    plugin = bridge.parent
    container = plugin.parent
    if (
        plugin.name == "plugin"
        and (container / "pyproject.toml").is_file()
        and (container / "src" / "md_mcp_server" / "server.py").is_file()
    ):
        return container
    if plugin.name == "_plugin" and container.name == "md_mcp_server":
        return container
    return plugin if (plugin / "md_mcp_plugin.py").is_file() else bridge


def _invalid_windows_path(path: Path) -> bool:
    if os.name != "nt":
        return False
    if path.drive.startswith("\\\\"):
        return True
    # The embedded Python in MD 2025.1 predates os.path.isreserved.
    reserved = getattr(os.path, "isreserved", None)
    return any(
        ":" in part
        or part.endswith((" ", "."))
        or (reserved(part) if reserved else Path(part).is_reserved())
        for part in path.parts[1:]
    )


def _default_forbidden_roots() -> list[Path]:
    """Protected code and OS directories that must never be writable targets."""
    roots: list[Path] = [_code_root(Path(__file__))]

    if os.name == "nt":
        for env_key in ("ProgramFiles", "ProgramFiles(x86)", "SystemRoot", "WINDIR"):
            val = os.environ.get(env_key)
            if val:
                roots.append(Path(val).resolve(strict=False))
        # Also protect Program Files on all drives where MD may live (e.g. E:\Program Files)
        for drive in ("C:", "D:", "E:", "F:"):
            pf = Path(f"{drive}/Program Files")
            if pf.exists():
                roots.append(pf.resolve(strict=False))
    else:
        for sys_dir in ("/bin", "/sbin", "/usr", "/etc", "/Applications"):
            p = Path(sys_dir)
            if p.exists():
                roots.append(p.resolve(strict=False))

    deduped: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        key = os.path.normcase(str(r))
        if key not in seen:
            seen.add(key)
            deduped.append(r)
    return deduped


@dataclass
class SecurityPolicy:
    read_only_asset_roots: list[Path] = field(default_factory=list)
    writable_export_roots: list[Path] = field(default_factory=list)
    private_runtime_dir: Path = field(default_factory=lambda: default_state_dir() / "runtime")
    checkpoint_quota_mb: int = 1024
    allow_overwrite_exports: bool = False
    enable_unsafe_execute_python: bool = False
    forbidden_write_roots: list[Path] = field(default_factory=_default_forbidden_roots)
    policy_file: Path | None = None

    @classmethod
    def build_default(cls, state_dir: Path | None = None) -> SecurityPolicy:
        base = state_dir or default_state_dir()
        read_roots: list[Path] = []
        public_md_assets = Path("C:/Users/Public/Documents/MarvelousDesigner/New Assets")
        if public_md_assets.exists():
            read_roots.append(public_md_assets.resolve(strict=False))

        user_workspace = (Path.home() / "Documents" / "MarvelousDesigner_MCP").resolve(strict=False)
        write_roots = [
            (user_workspace / "Projects").resolve(strict=False),
            (user_workspace / "Exports").resolve(strict=False),
        ]
        runtime_dir = (base / "runtime").resolve(strict=False)
        return cls(
            read_only_asset_roots=read_roots,
            writable_export_roots=write_roots,
            private_runtime_dir=runtime_dir,
            checkpoint_quota_mb=1024,
            allow_overwrite_exports=False,
            enable_unsafe_execute_python=False,
            policy_file=(base / "policy.json").resolve(strict=False),
        )

    @classmethod
    def load_or_create(
        cls, policy_path: Path | None = None, state_dir: Path | None = None
    ) -> SecurityPolicy:
        target = (policy_path or default_policy_path(state_dir)).expanduser().resolve(strict=False)
        if not target.exists():
            policy = cls.build_default(state_dir=target.parent)
            policy.policy_file = target
            policy.save(target)
            return policy
        raw = json.loads(target.read_text(encoding="utf-8"))
        return cls.from_dict(raw, policy_file=target)

    @classmethod
    def from_dict(cls, data: dict[str, Any], policy_file: Path | None = None) -> SecurityPolicy:
        read_roots = [
            Path(p).expanduser().resolve(strict=False)
            for p in data.get("read_only_asset_roots", [])
            if isinstance(p, str) and p.strip()
        ]
        write_roots = [
            Path(p).expanduser().resolve(strict=False)
            for p in data.get("writable_export_roots", [])
            if isinstance(p, str) and p.strip()
        ]
        runtime_raw = data.get("private_runtime_dir")
        runtime_dir = (
            Path(runtime_raw).expanduser().resolve(strict=False)
            if isinstance(runtime_raw, str) and runtime_raw.strip()
            else ((policy_file.parent if policy_file else default_state_dir()) / "runtime").resolve(
                strict=False
            )
        )
        quota = max(64, min(16384, int(data.get("checkpoint_quota_mb", 1024))))
        return cls(
            read_only_asset_roots=read_roots,
            writable_export_roots=write_roots,
            private_runtime_dir=runtime_dir,
            checkpoint_quota_mb=quota,
            allow_overwrite_exports=data.get("allow_overwrite_exports") is True,
            enable_unsafe_execute_python=data.get("enable_unsafe_execute_python") is True,
            policy_file=policy_file,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "read_only_asset_roots": [str(p) for p in self.read_only_asset_roots],
            "writable_export_roots": [str(p) for p in self.writable_export_roots],
            "private_runtime_dir": str(self.private_runtime_dir),
            "checkpoint_quota_mb": self.checkpoint_quota_mb,
            "allow_overwrite_exports": self.allow_overwrite_exports,
            "enable_unsafe_execute_python": self.enable_unsafe_execute_python,
        }

    def to_public_summary(self) -> dict[str, Any]:
        summary = self.to_dict()
        summary["policy_file"] = str(self.policy_file) if self.policy_file else None
        return summary

    def save(self, target: Path | None = None) -> Path:
        out = (target or self.policy_file or default_policy_path()).resolve(strict=False)
        out.parent.mkdir(parents=True, exist_ok=True)
        restrict_path_to_current_user(out.parent)
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, out)
        restrict_path_to_current_user(out)
        self.policy_file = out
        return out

    def ensure_runtime_dir(self, instance_id: str | None = None) -> Path:
        self.private_runtime_dir.mkdir(parents=True, exist_ok=True)
        restrict_path_to_current_user(self.private_runtime_dir)
        if instance_id:
            inst_dir = (self.private_runtime_dir / instance_id).resolve(strict=False)
            if not _is_relative_to(inst_dir, self.private_runtime_dir):
                raise PolicyViolationError("Invalid instance_id path traversal.")
            inst_dir.mkdir(parents=True, exist_ok=True)
            return inst_dir
        return self.private_runtime_dir

    def validate_read_path(self, candidate: str | Path, must_exist: bool = True) -> Path:
        resolved = Path(candidate).expanduser().resolve(strict=False)
        allowed_roots = [
            *self.read_only_asset_roots,
            *self.writable_export_roots,
            self.private_runtime_dir.resolve(strict=False),
        ]
        if not any(_is_relative_to(resolved, root.resolve(strict=False)) for root in allowed_roots):
            raise PolicyViolationError(
                f"Read path '{resolved}' is outside authorized read_only_asset_roots / writable_export_roots."
            )
        if must_exist and not resolved.exists():
            raise FileNotFoundError(f"Input file does not exist: {resolved}")
        return resolved

    def validate_write_path(
        self,
        candidate: str | Path,
        *,
        overwrite: bool | None = None,
        allow_private_runtime: bool = False,
        companion_suffixes: tuple[str, ...] = (),
        create_parents: bool = True,
    ) -> Path:
        resolved = Path(candidate).expanduser().resolve(strict=False)
        for forbidden in self.forbidden_write_roots:
            f_res = forbidden.resolve(strict=False)
            if _is_relative_to(resolved, f_res):
                raise PolicyViolationError(
                    f"Write path '{resolved}' falls inside protected code/system root '{f_res}'."
                )

        allowed_roots = [r.resolve(strict=False) for r in self.writable_export_roots]
        if allow_private_runtime:
            allowed_roots.append(self.private_runtime_dir.resolve(strict=False))

        if not any(_is_relative_to(resolved, root) for root in allowed_roots):
            raise PolicyViolationError(
                f"Write path '{resolved}' is outside authorized writable_export_roots."
            )

        effective_overwrite = self.allow_overwrite_exports if overwrite is None else overwrite
        targets_to_check = [resolved]
        for suffix in companion_suffixes:
            targets_to_check.append(resolved.with_suffix(suffix))

        for t in targets_to_check:
            t_res = t.resolve(strict=False)
            for forbidden in self.forbidden_write_roots:
                if _is_relative_to(t_res, forbidden.resolve(strict=False)):
                    raise PolicyViolationError(
                        f"Companion path '{t_res}' falls inside protected root '{forbidden}'."
                    )
            if not any(_is_relative_to(t_res, root) for root in allowed_roots):
                raise PolicyViolationError(
                    f"Companion path '{t_res}' escapes authorized writable_export_roots."
                )
            if t_res.exists() and not effective_overwrite:
                raise PolicyViolationError(
                    f"Target file '{t_res}' already exists and overwrite is disabled."
                )

        if create_parents:
            resolved.parent.mkdir(parents=True, exist_ok=True)
        return resolved

    def project_path(self, method: str, raw: str, *, preflight: bool = False) -> Path:
        """Validate explicit external paths both before IPC and at the host boundary."""
        extensions = {
            "project.save": {".zprj"},
            "project.open": {".zprj"},
            "export.garment": {".obj", ".fbx", ".usd"},
            "texture.create": {".png"},
        }
        if not isinstance(raw, str) or not raw.isprintable() or raw.strip() != raw:
            raise PolicyViolationError("Supply a printable absolute file path.")
        path = Path(raw)
        if (
            not path.is_absolute()
            or ".." in path.parts
            or path.suffix.lower() not in extensions.get(method, ())
            or _invalid_windows_path(path)
            or path.is_symlink()
        ):
            raise PolicyViolationError(
                "Expected an absolute local path with a supported extension."
            )
        resolved = path.resolve(strict=False)
        if _is_relative_to(resolved, self.private_runtime_dir.resolve(strict=False)):
            raise PolicyViolationError("Private runtime files are unavailable for project I/O.")
        if method == "project.open":
            self.validate_read_path(resolved, must_exist=not preflight)
            if not preflight and (not resolved.is_file() or not resolved.stat().st_size):
                raise PolicyViolationError("Select a nonempty project file.")
            return resolved
        if any(
            _is_relative_to(resolved, root.resolve(strict=False))
            for root in self.read_only_asset_roots
        ):
            raise PolicyViolationError("Cannot write to read-only assets.")
        # A retry of an existing operation ID may replay a successful write. Only
        # the host checks collisions, after the operation cache lookup.
        return self.validate_write_path(
            resolved,
            overwrite=preflight,
            create_parents=not preflight,
            companion_suffixes=(".mtl",) if path.suffix.lower() == ".obj" else (),
        )
