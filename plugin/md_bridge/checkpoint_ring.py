"""Full-project (.zprj) checkpoint ring buffer with fail-closed verification.

1. Always saves full `.zprj` projects via `ExportZPrjW(path, False)` rather than
   `.zpac` so Avatar pose, garments, seams, fabrics, and scene settings survive restore.
2. Fail-closed before destructive writes: verifies quota, file creation, non-symlink
   status, and non-zero byte size; aborts the caller's write on any failure.
3. Protects at least one baseline checkpoint from ring eviction.
4. Saves an emergency `pre_restore` snapshot before `ImportZprjW(path, ImportZPRJOption)`
   and returns recorded scene counts for post-restore readback verification.
"""

from __future__ import annotations

import os
import shutil
import stat
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .capability_probe import CapabilityMatrix, HostModules
from .errors import ERR_CHECKPOINT_FAILED, BridgeMethodError
from .policy import SecurityPolicy

DEFAULT_MAX_RING_ENTRIES = 8


@dataclass
class _WorkingCopy:
    path: Path
    signature: tuple[int, int, int, int]
    original: dict[str, Any] | None


def _signature(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino


@dataclass
class CheckpointRecord:
    checkpoint_id: str
    label: str
    file_path: Path
    size_bytes: int
    created_at: float
    source_revision: str
    snapshot_counts: dict[str, int]
    protected_baseline: bool = False
    project_path_before: str | None = None
    project_path_after: str | None = None
    project_path_changed: bool = False

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "label": self.label,
            "size_bytes": self.size_bytes,
            "created_at": self.created_at,
            "source_revision": self.source_revision,
            "snapshot_counts": dict(self.snapshot_counts),
            "protected_baseline": self.protected_baseline,
            "project_path_changed": self.project_path_changed,
        }


class CheckpointRingManager:
    """Manages private per-instance full-project `.zprj` checkpoints."""

    def __init__(
        self,
        *,
        host: HostModules,
        capabilities: CapabilityMatrix,
        policy: SecurityPolicy,
        runtime_dir: Path,
        max_entries: int = DEFAULT_MAX_RING_ENTRIES,
    ) -> None:
        self.host = host
        self.capabilities = capabilities
        self.policy = policy
        self.checkpoints_dir = runtime_dir.resolve() / "checkpoints"
        self.max_entries = max(2, int(max_entries))
        self._records: list[CheckpointRecord] = []
        self._working: _WorkingCopy | None = None
        self._identity: dict[str, Any] | None = None
        self._working_epoch = 0

    def revision_identity(self, project: dict[str, Any]) -> dict[str, Any]:
        """Alias only the MD-created save target, never a user-initiated document switch."""
        current = project.get("project_path")
        if self._working:
            if current and Path(current).resolve() == self._working.path:
                project = self._working.original or project
            else:
                # Switching back to even the *same* source document must stale handles.
                self._working_epoch += 1
                self._working = None
        self._identity = {k: project.get(k) for k in ("project_path", "project_name")}
        return dict(self._identity, working_copy_epoch=self._working_epoch)

    def _retire_copy(self) -> None:
        """Called only after the host has positively activated a different path."""
        old = self._working
        self._working = None
        if old is not None:
            try:
                if not old.path.is_symlink() and _signature(old.path) == old.signature:
                    old.path.unlink()
            except OSError:
                pass

    def saved_as(self, path: Path) -> None:
        if self._working and self._working.path != path:
            self._retire_copy()
            self._working_epoch += 1

    def _track_working_copy(
        self, path: Path, *, checkpoint: bool = False, preserve_old: bool = False
    ) -> None:
        # MD 2025.1 treats both import and export as a change of active document.
        # Never give the host a path that belongs to a protected ring record.
        active = self.host.current_project_path()
        if not active or Path(active).resolve() != path or path.is_symlink():
            return
        if self._working and self._working.path == path:
            return
        signature = _signature(path)
        if not preserve_old:
            self._retire_copy()
        self._working = _WorkingCopy(path, signature, self._identity if checkpoint else None)

    def working_copy_notice(self) -> dict[str, Any]:
        notice = {}
        current = self.host.current_project_path()
        active = Path(current) if current else None
        if active and (
            (self._working and self._working.path == active)
            or active.is_relative_to(self.policy.private_runtime_dir)
        ):
            notice.update(
                working_copy_active=True,
                working_copy_path=str(active),
                save_notice="Ctrl+S writes a private working copy. Use md_save_project or Save As to a new authorized .zprj to keep edits.",
            )
        try:
            retained = {p: size for p, size in self._private_files("work_") if p != active}
        except (BridgeMethodError, OSError, RuntimeError):
            # Status reporting must not turn a successful mutation into a failure.
            notice["recovery_notice"] = "Cannot inspect retained private copies."
            return notice
        if retained:
            notice.update(
                retained_copy_count=len(retained),
                retained_copy_bytes=sum(retained.values()),
                retained_copies=[str(p) for p in sorted(retained)[:8]],
                recovery_notice="Possibly edited private copies retained and counted against quota. Review before manual cleanup.",
            )
        return notice

    @staticmethod
    def _copy_project(source: Path, destination: Path) -> None:
        with destination.open("xb") as out, source.open("rb") as inp:
            shutil.copyfileobj(inp, out, 1024 * 1024)
        if destination.stat().st_size != source.stat().st_size:
            raise OSError("Incomplete project copy.")

    def _ensure_dir(self) -> Path:
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        if (
            self.checkpoints_dir.resolve() != self.checkpoints_dir
            or self.checkpoints_dir.is_symlink()
        ):
            raise BridgeMethodError(
                ERR_CHECKPOINT_FAILED,
                "Checkpoint directory must not be a symbolic link.",
            )
        return self.checkpoints_dir

    def _private_files(self, prefix: str = ""):
        if (
            self.checkpoints_dir.resolve() != self.checkpoints_dir
            or self.checkpoints_dir.is_symlink()
        ):
            raise BridgeMethodError(ERR_CHECKPOINT_FAILED, "Invalid checkpoint directory.")
        try:
            with os.scandir(self.checkpoints_dir) as entries:
                for entry in entries:
                    name = entry.name.lower()
                    if not name.startswith(prefix) or not name.endswith(".zprj"):
                        continue
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if stat.S_ISREG(info.st_mode):
                        yield Path(entry.path), info.st_size
        except FileNotFoundError:
            return
        except OSError as exc:
            raise BridgeMethodError(
                ERR_CHECKPOINT_FAILED, "Cannot inspect checkpoint quota."
            ) from exc

    def total_bytes(self) -> int:
        # Includes active, user-saved and unregistered copies. Never evict those.
        return sum(size for _, size in self._private_files())

    def list_checkpoints(self) -> list[dict[str, Any]]:
        return [rec.to_public_dict() for rec in self._records if rec.file_path.is_file()]

    def get_record(self, checkpoint_id: str) -> CheckpointRecord:
        self._ensure_dir()
        for rec in self._records:
            if rec.checkpoint_id == checkpoint_id:
                if (
                    not rec.file_path.is_file()
                    or rec.file_path.is_symlink()
                    or rec.file_path.stat().st_size != rec.size_bytes
                ):
                    raise BridgeMethodError(
                        ERR_CHECKPOINT_FAILED,
                        f"Checkpoint file for '{checkpoint_id}' is missing or corrupted on disk.",
                    )
                return rec
        raise BridgeMethodError(
            ERR_CHECKPOINT_FAILED,
            f"Unknown checkpoint_id '{checkpoint_id}'.",
            suggestion="Check available checkpoints via md_get_status or create a new checkpoint first.",
        )

    def _reserve_slot(self, remaining_bytes: int, pinned: str | None) -> None:
        """Plan eviction only after successful export. Never evict a restore source."""
        self._records = [r for r in self._records if r.file_path.is_file()]
        used = self.total_bytes()
        victims = []
        active = self.host.current_project_path()
        active_path = Path(active).resolve() if active else None
        for rec in self._records:
            if len(self._records) - len(victims) < self.max_entries and used <= remaining_bytes:
                break
            if (
                rec.protected_baseline
                or rec.checkpoint_id == pinned
                or rec.file_path == active_path
            ):
                continue
            victims.append(rec)
            used -= rec.file_path.stat().st_size
        if len(self._records) - len(victims) >= self.max_entries or used > remaining_bytes:
            raise BridgeMethodError(
                ERR_CHECKPOINT_FAILED, "Insufficient checkpoint quota or unprotected slots."
            )
        for rec in victims:
            rec.file_path.unlink(missing_ok=True)
            self._records.remove(rec)

    def create_checkpoint(
        self,
        *,
        label: str,
        source_revision: str,
        snapshot_counts: dict[str, int],
        protected_baseline: bool = False,
        pinned: str | None = None,
    ) -> CheckpointRecord:
        if not self.host.has_func("export_api", "ExportZPrj", allow_wide=True):
            raise BridgeMethodError(
                ERR_CHECKPOINT_FAILED,
                "export_api.ExportZPrj(W) is unavailable; refusing unguarded destructive write.",
            )

        chk_dir = self._ensure_dir()
        quota_bytes = int(self.policy.checkpoint_quota_mb) * 1024 * 1024
        chk_id = f"chk_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        chk_file = chk_dir / f"{chk_id}.zprj"
        work_file = chk_dir / f"work_{uuid.uuid4().hex}.zprj"
        pre_path = self.host.current_project_path()
        if self.total_bytes() > quota_bytes:
            raise BridgeMethodError(
                ERR_CHECKPOINT_FAILED, "Checkpoint directory exceeds quota. Review retained copies."
            )

        try:
            ret = self.host.call_path_api("export_api", "ExportZPrj", str(work_file), False)
            if (
                not isinstance(ret, str)
                or not ret.strip()
                or Path(ret).resolve() != work_file
                or work_file.is_symlink()
                or not work_file.is_file()
            ):
                raise BridgeMethodError(
                    ERR_CHECKPOINT_FAILED, "Export did not return the requested private checkpoint."
                )
            size_bytes = work_file.stat().st_size
            if size_bytes <= 0:
                raise BridgeMethodError(ERR_CHECKPOINT_FAILED, "Export wrote a 0-byte checkpoint.")
            if size_bytes > quota_bytes:
                raise BridgeMethodError(ERR_CHECKPOINT_FAILED, "Checkpoint exceeds quota.")
            active = self.host.current_project_path()
            if not active or Path(active).resolve() == work_file:
                self._copy_project(work_file, chk_file)
                self._track_working_copy(work_file, checkpoint=True)
            else:
                work_file.rename(chk_file)
            # The new checkpoint and current working copy are already on disk.
            self._reserve_slot(quota_bytes, pinned)
        except Exception as exc:
            active = self.host.current_project_path()
            chk_file.unlink(missing_ok=True)
            if active and Path(active).resolve() != work_file:
                work_file.unlink(missing_ok=True)
            elif work_file.is_file():
                self._track_working_copy(work_file, checkpoint=True, preserve_old=True)
            if isinstance(exc, BridgeMethodError):
                raise
            raise BridgeMethodError(
                ERR_CHECKPOINT_FAILED, f"Checkpoint creation failed: {exc}"
            ) from exc

        post_path = self.host.current_project_path()
        has_any_baseline = any(r.protected_baseline for r in self._records)
        rec = CheckpointRecord(
            checkpoint_id=chk_id,
            label=label.strip() or "checkpoint",
            file_path=chk_file,
            size_bytes=size_bytes,
            created_at=time.time(),
            source_revision=source_revision,
            snapshot_counts=dict(snapshot_counts),
            protected_baseline=protected_baseline or (not has_any_baseline),
            project_path_before=pre_path,
            project_path_after=post_path,
            project_path_changed=(pre_path != post_path),
        )
        self._records.append(rec)
        self.capabilities.mark_call_succeeded(
            "project_checkpoint_zprj",
            f"Saved full-project checkpoint '{chk_id}' ({size_bytes} bytes).",
        )
        return rec

    def _build_import_zprj_option(self) -> Any | None:
        api_types = self.host.get("ApiTypes")
        if api_types is None:
            return None
        opt_cls = getattr(api_types, "ImportZPRJOption", None)
        if opt_cls is None:
            return None
        try:
            opt = opt_cls()
            for attr, val in (
                ("bAppend", False),
                ("bLoadAvatar", True),
                ("bLoadCustomView", True),
                ("bLoadGarment", True),
                ("bLoadSceneAndProps", True),
                ("bLoadDisplaySettings", True),
                ("bLoadRenderProperties", True),
            ):
                if hasattr(opt, attr):
                    setattr(opt, attr, val)
            return opt
        except Exception:
            return None

    def import_private_copy(self, source: Path, *, require_active: bool = False) -> bool:
        """Load a full project without ever making its source a Ctrl+S target."""
        work_file = self._ensure_dir() / f"work_{uuid.uuid4().hex}.zprj"
        quota = self.policy.checkpoint_quota_mb * 1024 * 1024
        used = self.total_bytes()
        if self._working and self._working.path.is_file():
            if _signature(self._working.path) == self._working.signature:
                used -= self._working.signature[0]
        if used + source.stat().st_size > quota:
            raise BridgeMethodError(ERR_CHECKPOINT_FAILED, "Insufficient working copy quota.")
        opt = self._build_import_zprj_option()
        fn, _ = self.host.resolve_func("import_api", "ImportZprj", prefer_wide=True)
        called = False
        ok = False
        try:
            self._copy_project(source, work_file)
            # Never retry a potentially partial project replacement.
            called = True
            ok = fn(str(work_file), opt) if opt is not None else fn(str(work_file))
            if require_active and ok is True:
                current = self.host.current_project_path()
                if not current or Path(current).resolve() != work_file:
                    raise ValueError("Active project does not match the requested working copy.")
            return ok
        finally:
            current = self.host.current_project_path()
            if not called or (current and Path(current).resolve() != work_file):
                work_file.unlink(missing_ok=True)
            elif work_file.is_file():
                self._track_working_copy(work_file, preserve_old=ok is not True)

    def restore_checkpoint(
        self,
        checkpoint_id: str,
        *,
        current_revision: str,
        current_counts: dict[str, int],
        save_escape_copy: bool = True,
    ) -> tuple[CheckpointRecord, CheckpointRecord | None]:
        target = self.get_record(checkpoint_id)
        if not self.host.has_func("import_api", "ImportZprj", allow_wide=True):
            raise BridgeMethodError(
                ERR_CHECKPOINT_FAILED,
                "import_api.ImportZprj(W) is unavailable; cannot restore checkpoint.",
            )

        escape_rec: CheckpointRecord | None = None
        if save_escape_copy:
            escape_rec = self.create_checkpoint(
                label=f"pre_restore_before_{checkpoint_id}",
                source_revision=current_revision,
                snapshot_counts=current_counts,
                protected_baseline=False,
                pinned=checkpoint_id,
            )

        target = self.get_record(checkpoint_id)
        recovery = {
            "escape_checkpoint_id": escape_rec.checkpoint_id if escape_rec else None,
            "checkpoint_id": checkpoint_id,
        }
        try:
            ok = self.import_private_copy(target.file_path)
        except Exception as exc:
            raise BridgeMethodError(
                ERR_CHECKPOINT_FAILED,
                f"ImportZprj(W) threw {type(exc).__name__} while restoring '{checkpoint_id}': {exc}",
                data=recovery,
            ) from exc

        if ok is not True:
            raise BridgeMethodError(
                ERR_CHECKPOINT_FAILED,
                f"ImportZprj(W) returned {ok!r} for checkpoint '{checkpoint_id}'.",
                data=recovery,
            )

        return target, escape_rec
