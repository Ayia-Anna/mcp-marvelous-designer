"""Offline protocol tests for MD's active-export behavior and explicit file tools."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from md_bridge.capability_probe import HostModules, probe_capabilities
from md_bridge.errors import BridgeMethodError
from md_bridge.handlers_scene import SceneBridgeDispatcher
from md_bridge.operations import OperationManager
from md_bridge.policy import PolicyViolationError, SecurityPolicy, _code_root

from md_mcp_server.config import ServerConfig
from md_mcp_server.server import create_server


@pytest.fixture
def scene(tmp_path):
    state = SimpleNamespace(
        path=tmp_path / "original.zprj",
        patterns=[dict(name="front", ambiguous_name=False)],
        exported=[],
        imported=[],
    )

    def save(path, thumb):
        assert thumb is False
        state.path = Path(path)
        state.path.write_bytes(b"project")
        return path

    def load(path, options):
        assert options.bAppend is False
        state.path = Path(path)
        state.imported.append(state.path)
        return True

    def mesh(path, options, *extra):
        target = Path(path)
        state.exported.append((target, options, extra))
        target.write_bytes(b"mesh")
        if target.suffix == ".obj":
            target.with_suffix(".mtl").write_bytes(b"mat")
        return [path]

    modules = HostModules(
        modules={
            "ApiTypes": SimpleNamespace(
                ImportZPRJOption=lambda: SimpleNamespace(bAppend=True),
                ImportExportOption=SimpleNamespace,
                ExportUSDOption=SimpleNamespace,
            ),
            "utility_api": SimpleNamespace(
                GetProjectFilePathW=lambda: str(state.path),
                GetProjectNameW=lambda: state.path.stem,
            ),
            "export_api": SimpleNamespace(
                ExportZPrjW=save, ExportOBJW=mesh, ExportFBXW=mesh, ExportUSDW=mesh
            ),
            "import_api": SimpleNamespace(ImportZprjW=load),
        }
    )
    policy = SecurityPolicy(
        private_runtime_dir=tmp_path / "runtime",
        read_only_asset_roots=[tmp_path / "assets"],
        writable_export_roots=[tmp_path / "out"],
        allow_overwrite_exports=True,
    )
    bridge = SceneBridgeDispatcher(
        instance_id="offline",
        instance_gen=1,
        host=modules,
        capabilities=probe_capabilities(modules),
        policy=policy,
        operations=OperationManager(1, policy.private_runtime_dir / "offline"),
    )
    bridge._collect_patterns_snapshot = lambda: state.patterns
    return bridge, state


def test_backup_does_not_stale_revision_but_real_switch_and_edit_do(scene):
    bridge, state = scene
    source = state.path
    initial = bridge.compute_composite_revision()
    for method in ("bridge.get_status", "scene.get_summary"):
        backup = bridge.dispatch("checkpoint.create", {})
        assert state.path != source
        status = bridge.dispatch(method, {})
        assert status["project"]["project_path"] == str(state.path)
        assert status["working_copy_path"] == str(state.path)
        assert "Ctrl+S" in status["save_notice"]
        assert status["revision"] == initial == backup["revision"]
    state.patterns[0]["name"] = "back"
    assert bridge.compute_composite_revision() != initial
    state.patterns[0]["name"] = "front"
    state.path = source
    assert bridge.compute_composite_revision() != initial
    assert "working_copy_active" not in bridge.dispatch("bridge.get_status", {})


def test_retained_work_and_unknown_files_count_against_quota(scene):
    bridge, state = scene
    bridge.dispatch("checkpoint.create", {})
    previous = state.path
    previous.write_bytes(b"manual Ctrl+S edits")
    result = bridge.dispatch("checkpoint.create", {})
    assert result["retained_copies"] == [str(previous)]
    assert result["retained_copy_bytes"] == len(previous.read_bytes())
    ring = bridge.checkpoints
    assert ring.total_bytes() == sum(p.stat().st_size for p in previous.parent.glob("*.zprj"))
    bridge.policy.checkpoint_quota_mb = 1
    (previous.parent / "unknown.zprj").write_bytes(b"x" * 1048576)
    active = state.path
    with pytest.raises(BridgeMethodError, match="quota"):
        bridge.dispatch("checkpoint.create", {})
    assert active == state.path
    assert previous.read_bytes() == b"manual Ctrl+S edits"


def test_directory_io_failure_allows_status_but_blocks_checkpoint(scene, monkeypatch):
    bridge, _ = scene
    bridge.dispatch("checkpoint.create", {})

    scan = os.scandir

    def inaccessible(path):
        if path == bridge.checkpoints.checkpoints_dir:
            raise PermissionError("inaccessible")
        return scan(path)

    monkeypatch.setattr(os, "scandir", inaccessible)
    status = bridge.dispatch("bridge.get_status", {})
    assert status["working_copy_active"] and "recovery_notice" in status
    with pytest.raises(BridgeMethodError) as err:
        bridge.dispatch("checkpoint.create", {})
    assert err.value.error_type == "CHECKPOINT_FAILED"


def test_explicit_save_as_is_revision_guarded_exclusive_and_replayable(scene, tmp_path):
    bridge, state = scene
    backup = bridge.dispatch("checkpoint.create", {})
    old = state.path
    path = tmp_path / "out" / "新版本.zprj"
    params = dict(path=str(path), expected_revision=backup["revision"], operation_id="save")
    with pytest.raises(BridgeMethodError):
        bridge.dispatch("project.save", dict(path=str(path), expected_revision="stale"))
    assert not path.exists()
    result = bridge.dispatch("project.save", params)
    assert result["active_project_matches"]
    assert result["revision"] != backup["revision"]
    assert state.path == path and path.read_bytes() == b"project"
    assert not old.exists()
    assert bridge.dispatch("project.save", params)["replayed_from_operation_cache"]
    with pytest.raises(BridgeMethodError, match="already exists"):
        bridge.dispatch("project.save", dict(path=str(path), expected_revision=result["revision"]))


@pytest.mark.parametrize("outcome", ["loaded", "rejected", "ignored"])
def test_open_makes_private_copy_and_preserves_escape(scene, tmp_path, outcome):
    bridge, state = scene
    source = tmp_path / "assets" / "file.zprj"
    source.parent.mkdir()
    source.write_bytes(b"unmodified")
    params = dict(path=str(source), expected_revision=bridge.compute_composite_revision())
    if outcome == "loaded":
        result = bridge.dispatch("project.open", params)
        assert result["revision"] != params["expected_revision"]
        assert state.imported == [state.path]
        assert state.path != source and state.path.read_bytes() == b"unmodified"
        assert result["working_copy_active"]
        state.path.write_bytes(b"private Ctrl+S")
    else:
        bridge.host.get("import_api").ImportZprjW = lambda *_: outcome == "ignored"
        with pytest.raises(BridgeMethodError) as error:
            bridge.dispatch("project.open", params)
        result = error.value.extra_data
        assert result["inspect_before_retry"]
    assert source.read_bytes() == b"unmodified"
    assert bridge.checkpoints.get_record(result["escape_checkpoint_id"]).file_path.is_file()


@pytest.mark.parametrize("extension", ["obj", "fbx", "usd"])
def test_export_scopes_native_options_and_stages_sidecars(scene, tmp_path, extension):
    bridge, state = scene
    path = tmp_path / "out" / f"model.{extension}"
    rev = bridge.compute_composite_revision()
    result = bridge.dispatch("export.garment", dict(path=str(path), expected_revision=rev))
    assert result["revision"] == rev
    target, opt, extra = state.exported[0]
    assert not opt.bExportAvatar and not opt.bIncludeAvatarShape and opt.bExportGarment
    assert target != path and not target.parent.exists()
    assert path.read_bytes() == b"mesh"
    if extension == "obj":
        assert path.with_suffix(".mtl").read_bytes() == b"mat"
    if extension == "usd":
        assert extra[0].m_bAssignGarment and not extra[0].m_bAssignAvatar


def test_export_refuses_material_collision_and_unrequested_outputs(scene, tmp_path):
    bridge, state = scene
    path = tmp_path / "out" / "mesh.obj"
    path.parent.mkdir()
    mtl = path.with_suffix(".mtl")
    mtl.write_bytes(b"mine")
    params = dict(path=str(path), expected_revision=bridge.compute_composite_revision())
    with pytest.raises(BridgeMethodError, match="already exists"):
        bridge.dispatch("export.garment", params)
    assert not state.exported and mtl.read_bytes() == b"mine"

    def extra(path, *_):
        Path(path).write_bytes(b"mesh")
        Path(path).with_suffix(".png").write_bytes(b"unrequested")
        return [path]

    bridge.host.get("export_api").ExportOBJW = extra
    params["path"] = str(path.with_name("else.obj"))
    with pytest.raises(BridgeMethodError, match="Unexpected"):
        bridge.dispatch("export.garment", params)
    assert list(path.parent.iterdir()) == [mtl]


def test_project_paths_enforce_local_roots_and_extensions(scene, tmp_path):
    bridge, _ = scene
    policy = bridge.policy
    policy.writable_export_roots.append(tmp_path)
    for path in (
        "file.zprj",
        tmp_path / "assets" / "read_only.zprj",
        policy.private_runtime_dir / "private.zprj",
        tmp_path / "out" / "bad.exe",
        tmp_path / "out" / ".." / "escape.zprj",
        tmp_path.parent / "outside.zprj",
    ):
        with pytest.raises(PolicyViolationError):
            policy.project_path("project.save", str(path))
    with pytest.raises(PolicyViolationError):
        policy.project_path("project.open", str(policy.private_runtime_dir / "private.zprj"))


def test_protected_roots_follow_layout_without_protecting_install_parent(tmp_path):
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "md_mcp_plugin.py").touch()
    module = plugin / "md_bridge" / "policy.py"
    assert _code_root(module) == plugin
    (tmp_path / "pyproject.toml").touch()
    server = tmp_path / "src" / "md_mcp_server" / "server.py"
    server.parent.mkdir(parents=True)
    server.touch()
    assert _code_root(module) == tmp_path
    wheel = tmp_path / "site-packages" / "md_mcp_server"
    assert _code_root(wheel / "_plugin" / "md_bridge" / "policy.py") == wheel


@pytest.mark.asyncio
async def test_server_denies_untrusted_paths_before_ipc_and_preserves_operation_id(scene, tmp_path):
    bridge, _ = scene
    (tmp_path / "policy.json").write_text(json.dumps(bridge.policy.to_dict()), encoding="utf-8")
    mcp, client = create_server(ServerConfig(state_dir=tmp_path, toolsets=("authoring",)))
    client.call = Mock(return_value={"revision": "v2"})
    try:
        params = dict(expected_revision="v1", operation_id="explicit")
        denied = await mcp.call_tool(
            "md_open_project", dict(params, path=str(tmp_path / "outside.zprj"))
        )
        assert denied.is_error and not client.call.called
        path = tmp_path / "out" / "new" / "save.zprj"
        result = await mcp.call_tool("md_save_project", dict(params, path=str(path)))
        assert not result.is_error and not path.parent.exists()
        assert client.call.call_args.args == ("project.save", dict(params, path=str(path)))
        assert client.call.call_args.kwargs["is_mutating"]
    finally:
        client.close_all()
