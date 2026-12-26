"""Exercise server + actual bridge import scheduling with an in-memory host."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from md_bridge.errors import BridgeMethodError
from md_bridge.handlers_authoring import AuthoringHandlersMixin
from md_bridge.operations import OperationManager
from md_bridge.spatial import SpatialMixin, _manifest_files

from md_mcp_server.config import ServerConfig
from md_mcp_server.server import create_server
from md_mcp_server.tools.spatial_tools import sample


class Host(SpatialMixin, AuthoringHandlersMixin):
    def __init__(self, root):
        self.names = []
        self.writes = []
        self.operations = OperationManager(1, root)
        self.host = dict(
            import_api=SimpleNamespace(ImportOBJW=self.load),
            ApiTypes=SimpleNamespace(ImportExportOption=SimpleNamespace),
            pattern_api=SimpleNamespace(
                SetPatternPieceName=self.names.__setitem__,
                GetPatternPieceName=self.names.__getitem__,
            ),
        )
        self.checkpoints = SimpleNamespace(
            create_checkpoint=self.checkpoint, working_copy_notice=lambda: {}
        )
        self.backups = []
        self.write_seq = 0
        self.fail_at = None
        self.legacy = False
        self.cancel = False
        self.change = False

    def checkpoint(self, **kwargs):
        self.backups.append(self.names[:])
        return SimpleNamespace(checkpoint_id="prior")

    def _rollback_after_failure(self, backup):
        self.names[:] = self.backups[-1]
        return dict(checkpoint_id=backup.checkpoint_id, rollback_status="restored_to_prior")

    def _get_pattern_count(self, api):
        return len(self.names)

    def _collect_patterns_snapshot(self):
        return [
            dict(name=n, line_count=4, area_mm2=150, line_lengths_mm=[30, 100, 30, 100])
            for n in self.names
        ]

    def _collect_avatars_snapshot(self):
        return [1]

    def _snapshot_counts(self, **kwargs):
        return dict(avatar_count=1)

    def compute_composite_revision(self):
        return f"v{self.write_seq}:{len(self.names)}"

    def load(self, path, opt):
        assert opt.bTrace2DPatternsUVMap and Path(path).read_text().startswith("o Sheet\n")
        self.names.append("Pattern")
        if len(self.names) == self.fail_at:
            raise ValueError("native failure after append")
        return False

    def call(self, method, params, **options):
        if method == "scene.get_summary":
            info = dict(
                patterns=self._collect_patterns_snapshot(),
                revision=self.compute_composite_revision(),
            )
            if not self.legacy:
                info["sheet_transport"] = "obj_manifest_v1"
            return info
        if method == "operation.status":
            if self.cancel and self.names:
                self.operations.request_cancel()
            if self.change and self.names:
                self.names.append("UnrelatedEdit")
            self.operations.tick_active_job()
            return copy.deepcopy(self.operations.get_status(params["operation_id"]))
        assert options["is_mutating"]
        self.writes.append(params)
        if self.legacy:
            assert method == "garment.sheet"
            return self._sheet_import(params)
        assert method == "garment.sheet_batch"
        return self._sheet_batch_import(params)


@pytest.fixture
def bridge(tmp_path):
    cfg = ServerConfig(state_dir=tmp_path)
    root = cfg.runtime_dir("rig")
    root.mkdir(parents=True)
    mcp, client = create_server(cfg)
    host = Host(root)
    client.call = host.call
    client.resolve_instance = lambda _id: SimpleNamespace(instance_id="rig")
    try:
        yield host, mcp
    finally:
        client.close_all()
        assert not list(root.iterdir())


def panel():
    return dict(
        form="pleated_arc",
        center_mm=[0, 720, 0],
        radius_mm=80,
        sweep_deg=74,
        fall_mm=30,
        pleats=dict(kind="plain", count=1, relief_mm=0),
    )


async def preview(mcp, **args):
    result = await mcp.call_tool("md_place_surface_sheet", args)
    assert not result.is_error, result.content
    d = result.structured_content
    return dict(
        args, dry_run=False, preview_id=d["preview_id"], expected_revision=d["observed_revision"]
    )


async def test_multi_stage_single_checkpoint_per_group(bridge):
    host, mcp = bridge
    out = await mcp.call_tool(
        "md_plan_segmented_arc", dict(panel=panel(), count=4, support=panel())
    )
    assert not out.is_error
    for i, stage in enumerate(out.structured_content["stages"]):
        args = await preview(mcp, **stage["place_preview"]["arguments"])
        assert len(host.backups) == i
        result = await mcp.call_tool("md_place_surface_sheet", args)
        assert not result.is_error, result.content
        assert len(host.backups) == len(host.writes) == i + 1
        assert "rows" not in host.writes[-1] and len(json.dumps(host.writes[-1])) < 2048
        assert [s["name"] for s in result.structured_content["sheets"]] == stage["names"]
        assert host.names[-4:] == stage["names"]
        replay = host._sheet_batch_import(dict(host.writes[-1], transfer_id="b" * 32))
        assert replay["status"] == "succeeded" and len(host.names) == 4 * (i + 1)


@pytest.mark.parametrize("problem", ["cancel", "failure", "change"])
async def test_job_failures(bridge, problem):
    host, mcp = bridge
    args = await preview(mcp, spec=panel(), segment_count=3)
    host.cancel = problem == "cancel"
    host.change = problem == "change"
    if problem == "failure":
        host.fail_at = 2
    result = await mcp.call_tool("md_place_surface_sheet", args)
    assert result.is_error
    details = json.loads(result.content[0].text)["details"]
    assert details["checkpoint_id"] == "prior"
    if host.change:
        assert json.loads(result.content[0].text)["error_type"] == "STALE_TARGET"
        assert details["rollback_status"] == "skipped_scene_changed"
        assert host.names[-1] == "UnrelatedEdit"
    else:
        assert details["rollback_status"] == "restored_to_prior"
        assert not host.names


@pytest.mark.parametrize("legacy", [True, False])
async def test_single_sheet_and_stale_input(bridge, legacy):
    host, mcp = bridge
    host.legacy = legacy
    args = await preview(mcp, spec=panel())
    altered = dict(args, spec=dict(panel(), radius_mm=93))
    assert (await mcp.call_tool("md_place_surface_sheet", altered)).is_error
    assert not host.writes
    result = await mcp.call_tool("md_place_surface_sheet", args)
    assert not result.is_error, result.content
    assert result.structured_content["pattern_name"] == "Sheet"
    assert not result.structured_content["host_return"]
    assert (await mcp.call_tool("md_place_surface_sheet", args)).is_error
    assert len(host.writes) == len(host.backups) == 1
    if legacy:
        assert "rows" in host.writes[0]
        assert (
            await mcp.call_tool("md_place_surface_sheet", dict(spec=panel(), segment_count=3))
        ).is_error
        assert len(host.writes) == 1


def test_reject_untrusted_staging(tmp_path):
    key = "a" * 32
    folder = tmp_path / ("sheets_" + key)
    folder.mkdir()
    path = folder / "0.obj"
    blob = b"o Sheet\nv 0 0 0\nvt 0 0\nmtllib foreign\nf 1 2 3\n"
    path.write_bytes(blob)
    entry = dict(name="Panel", sha256=hashlib.sha256(blob).hexdigest(), size=len(blob))
    for ident, fields in [
        ("..", entry),
        (key, entry),
        (key, dict(entry, path="../test")),
        (key, dict(entry, sha256="0" * 64)),
    ]:
        with pytest.raises(ValueError):
            _manifest_files(tmp_path, ident, [fields], tmp_path)
    assert not (tmp_path / "0.obj").exists()


def test_legacy_failure_rollback_and_method_validation(bridge):
    host, _ = bridge
    host.legacy = True
    host.fail_at = 1
    rows = [[[0, 0, 0, 0, 0], [100, 0, 0, 100, 0]], [[0, 20, 0, 0, 20], [100, 20, 0, 100, 20]]]
    with pytest.raises(BridgeMethodError) as exc:
        host._sheet_import(
            dict(rows=rows, name="A", expected_revision=host.compute_composite_revision())
        )
    assert exc.value.extra_data["rollback_status"] == "restored_to_prior"
    assert not host.names


def test_capture_disconnect_retry(bridge):
    host, _ = bridge
    root = host.operations.runtime_dir
    config = SimpleNamespace(runtime_dir=lambda _: root, default_timeout_sec=30)
    rev = host.compute_composite_revision()

    def export(path, options):
        Path(path).write_text("v 1 2 3\n")
        return True

    host.host["export_api"] = SimpleNamespace(ExportOBJW=export)

    def dropped(method, params, **opts):
        assert method == "surface.capture" and not opts["is_mutating"]
        host._surface_capture(params)
        (root / ("surface_" + params["capture_id"]) / "surface.obj").write_text("v 8 9 9\n")
        second = host._surface_capture(params)
        assert second["capture_id"] != params["capture_id"]
        return second

    assert sample(SimpleNamespace(call=dropped), config, "rig", rev, "avatar") == [(1, 2, 3)]


def test_capture_cleanup_does_not_follow_unrequested_id(tmp_path):
    key = "c" * 32
    existing = tmp_path / ("surface_" + key)
    existing.mkdir()
    config = SimpleNamespace(runtime_dir=lambda _: tmp_path, default_timeout_sec=30)
    client = SimpleNamespace(call=lambda *a, **kw: {"capture_id": key})
    with pytest.raises(ValueError, match="Invalid capture ID"):
        sample(client, config, "rig", "v1", "avatar")
    assert existing.is_dir()
