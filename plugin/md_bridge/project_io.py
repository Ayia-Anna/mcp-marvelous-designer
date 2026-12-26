"""Project and garment I/O with explicit targets and native readback."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .errors import (
    ERR_CHECKPOINT_FAILED,
    ERR_GEOMETRY_INVALID,
    ERR_PERMISSION_DENIED,
    ERR_UNSUPPORTED_CAPABILITY,
    BridgeMethodError,
)


def project_handlers(bridge):
    def operation(method, action):
        def handle(params):
            def execute(revision):
                try:
                    path = bridge.policy.project_path(method, params.get("path"))
                    result = action(bridge, path, revision)
                except OSError as exc:
                    raise BridgeMethodError(ERR_PERMISSION_DENIED, str(exc)) from exc
                return dict(
                    instance_id=bridge.instance_id,
                    operation_id=params.get("operation_id"),
                    path=str(path),
                    revision=bridge.compute_composite_revision(),
                    **result,
                )

            return bridge._run_idempotent_mutation(method, params, execute)

        return handle

    return {
        "project.save": operation("project.save", save_project),
        "project.open": operation("project.open", open_project),
        "export.garment": operation("export.garment", export_garment),
    }


def _require(bridge, module, name):
    if not bridge.host.has_func(module, name, allow_wide=True):
        raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, f"{name}(W) is unavailable.")


def save_project(bridge, path, _revision):
    _require(bridge, "export_api", "ExportZPrj")
    # ExportZPrj may also change the UI's active save target.
    bridge.write_seq += 1
    try:
        output = bridge.host.call_path_api("export_api", "ExportZPrj", str(path), False)
        if not (
            isinstance(output, str)
            and output
            and Path(output).resolve() == path
            and path.is_file()
            and not path.is_symlink()
            and path.stat().st_size > 0
        ):
            raise ValueError("Missing or mismatched project output.")
    except Exception as exc:
        raise BridgeMethodError(
            ERR_CHECKPOINT_FAILED,
            f"Could not verify Save As: {exc}",
            data=dict(requested_path=str(path), inspect_before_retry=True),
        ) from exc
    active = bridge.host.current_project_path()
    selected = bool(active and Path(active).resolve() == path)
    if selected:
        bridge.checkpoints.saved_as(path)
    return dict(size_bytes=path.stat().st_size, active_project_matches=selected)


def open_project(bridge, path, revision):
    _require(bridge, "import_api", "ImportZprj")
    _require(bridge, "utility_api", "GetProjectFilePath")
    backup = bridge.checkpoints.create_checkpoint(
        label="pre_open", source_revision=revision, snapshot_counts=bridge._snapshot_counts()
    )
    bridge.project_gen += 1
    bridge.write_seq += 1
    try:
        if bridge.checkpoints.import_private_copy(path, require_active=True) is not True:
            raise ValueError("MD did not confirm opening the project.")
        counts = bridge._snapshot_counts()
    except Exception as exc:
        raise BridgeMethodError(
            ERR_CHECKPOINT_FAILED,
            f"Could not verify project open: {exc}",
            suggestion="Inspect the current project before restoring the escape checkpoint.",
            data=dict(escape_checkpoint_id=backup.checkpoint_id, inspect_before_retry=True),
        ) from exc
    return dict(escape_checkpoint_id=backup.checkpoint_id, readback_counts=counts)


def _options(bridge, name):
    cls = getattr(bridge.host.get("ApiTypes"), name, None)
    if not callable(cls):
        raise BridgeMethodError(ERR_UNSUPPORTED_CAPABILITY, f"Missing {name}.")
    return cls()


def _publish(folder, target):
    """Publish only the requested geometry and its optional sibling material."""
    expected = {target.name}
    if target.suffix.lower() == ".obj":
        expected.add(target.with_suffix(".mtl").name)
    files = sorted(folder.iterdir())
    if not (folder / target.name).is_file() or any(
        p.name not in expected or p.is_symlink() or not p.is_file() or not p.stat().st_size
        for p in files
    ):
        raise ValueError("Unexpected or empty mesh export. No files published.")
    published = []
    try:
        for p in files:
            destination = target.parent / p.name
            # Same-volume, exclusive publication. No replacement on a collision.
            os.link(p, destination)
            published.append(destination)
    except OSError:
        for p in published:
            if p.is_file() and p.samefile(folder / p.name):
                p.unlink()
        raise
    return [{"path": str(p), "size_bytes": p.stat().st_size} for p in published]


def export_garment(bridge, path, _revision):
    fmt = path.suffix[1:].upper()
    method = "Export" + fmt
    _require(bridge, "export_api", method)
    if not bridge._collect_patterns_snapshot():
        raise BridgeMethodError(ERR_GEOMETRY_INVALID, "No garment patterns to export.")
    opt = _options(bridge, "ImportExportOption")
    opt.bExportAvatar = False
    opt.bIncludeAvatarShape = False
    opt.bIncludeHiddenObject = False
    opt.bExportGarment = True
    opt.bExportFabric = False
    opt.bThin = True
    opt.bSingleObject = True
    opt.scale = 1.0
    args = [opt]
    if fmt == "USD":
        usd = _options(bridge, "ExportUSDOption")
        usd.m_bAssignAvatar = False
        usd.m_bAssignSceneNProp = False
        usd.m_bAssignGarment = True
        args.append(usd)
    # Native formats may create additional files. Never let them overwrite
    # unrelated user assets, even if a non-default export option is enabled.
    with TemporaryDirectory(dir=path.parent) as staging:
        temp = Path(staging) / path.name
        try:
            output = bridge.host.call_path_api("export_api", method, str(temp), *args)
            if not output:
                raise ValueError("Missing host confirmation.")
            files = _publish(temp.parent, path)
        except (ValueError, RuntimeError, TypeError) as exc:
            raise BridgeMethodError(ERR_GEOMETRY_INVALID, f"{fmt} export failed: {exc}") from exc
    return dict(files=files, format=fmt, includes_avatar=False)
