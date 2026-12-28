"""Phase 2 Layer 2 integration tests: checkpoints, revision races, batch rollback, 3D arrangement, and simulation."""

from __future__ import annotations

import copy
import json
import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from mcp.types import ImageContent
from md_bridge.capability_probe import HostModules, probe_capabilities
from md_bridge.errors import BridgeMethodError
from md_bridge.handlers_scene import SceneBridgeDispatcher
from md_bridge.operations import OperationManager
from md_bridge.policy import SecurityPolicy
from md_mcp_plugin import MarvelousDesignerMCPBridge

from md_mcp_server.config import ServerConfig
from md_mcp_server.server import create_server


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "timeout"),
    [
        ({"mesh_type": "quad"}, 600),
        ({"particle_distance_mm": 5}, 600),
        ({"width_shrinkage_pct": 100}, 12),
    ],
)
async def test_pattern_update_timeout_for_remeshing(tmp_path, change, timeout):
    mcp, client = create_server(ServerConfig(state_dir=tmp_path, default_timeout_sec=12))
    client.call = Mock(return_value={"revision": "B"})
    try:
        result = await mcp.call_tool(
            "md_set_pattern_properties",
            {
                "expected_revision": "A",
                "updates": [
                    {"pattern_name": "Band", "freeze": False},
                    {"pattern_name": "Panel", **change},
                ],
            },
        )
        assert not result.is_error
        assert client.call.call_args.kwargs["timeout_sec"] == timeout
    finally:
        client.close_all()


class StatefulMD2025Host:
    """Stateful in-memory Marvelous Designer 2025.1 simulator for Phase 2 mutation tests."""

    def __init__(self) -> None:
        self.avatars: list[str] = ["TestAvatar"]
        self.arrangement_points: list[dict[str, Any]] = [
            {"index": 0, "name": "Torso_Front"},
            {"index": 1, "name": "Torso_Back"},
        ]
        self.fabrics: list[dict[str, Any]] = [
            {"name": "(Default for Simulation)", "material_type": 0}
        ]
        self.patterns: list[dict[str, Any]] = []
        self.seamlines: list[dict[str, Any]] = []
        self.wind = SimpleNamespace(
            windType=0,
            strength=0.0,
            decay=0.0,
            frequency=0.0,
            turbulence=0.0,
            x=0.0,
            y=0.0,
            z=1.0,
        )
        self.sim_steps_executed: int = 0
        self.fail_export_zprj: bool = False
        self.fail_seam_at_call: int | None = None
        self.fail_sim_after_steps: int | None = None
        self._seam_calls: int = 0

    def snapshot_dict(self) -> dict[str, Any]:
        return {
            "avatars": copy.deepcopy(self.avatars),
            "fabrics": copy.deepcopy(self.fabrics),
            "patterns": copy.deepcopy(self.patterns),
            "seamlines": copy.deepcopy(self.seamlines),
        }

    def restore_dict(self, data: dict[str, Any]) -> None:
        self.avatars = copy.deepcopy(data["avatars"])
        self.fabrics = copy.deepcopy(data["fabrics"])
        self.patterns = copy.deepcopy(data["patterns"])
        self.seamlines = copy.deepcopy(data["seamlines"])

    def to_host_modules(self, project_dir: Path) -> HostModules:
        host = self

        def export_zprj_w(path: str, _create_thumb: bool) -> str:
            if host.fail_export_zprj:
                Path(path).write_bytes(b"")
                return path
            Path(path).write_text(json.dumps(host.snapshot_dict()), encoding="utf-8")
            return path

        def import_zprj_w(path: str, _opt: Any = None) -> bool:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            host.restore_dict(raw)
            return True

        def create_pattern(pts: list[tuple[float, float, int]]) -> int:
            corners = [i for i, p in enumerate(pts) if p[2] == 0]
            lengths: list[float] = []
            for k, c_start in enumerate(corners):
                c_end = corners[(k + 1) % len(corners)]
                p1, p2 = pts[c_start], pts[c_end]
                lengths.append(round(math.hypot(p2[0] - p1[0], p2[1] - p1[1]), 4))
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            w = max(xs) - min(xs)
            h = max(ys) - min(ys)
            idx = len(host.patterns)
            host.patterns.append(
                {
                    "name": f"Pattern_{idx}",
                    "points": [{"x": p[0], "y": p[1], "type": p[2]} for p in pts],
                    "line_lengths": lengths,
                    "area": round(w * h, 2),
                    "bbox": {"Width": str(round(w, 2)), "Height": str(round(h, 2))},
                    "pd": 20.0,
                    "layer": 0,
                    "freeze": False,
                    "strengthen": False,
                    "solidify": False,
                    "mesh_type": "Triangle",
                    "fabric_index": 0,
                    "arrangement": None,
                    "seams": [],
                    "internals": [],
                }
            )
            return idx

        def delete_pattern(idx: int) -> None:
            host.patterns.pop(idx)

        def add_seamline(
            pat_a: int, line_a: int, pat_b: int, line_b: int, dir_a: bool, dir_b: bool
        ) -> bool:
            host._seam_calls += 1
            if host.fail_seam_at_call is not None and host._seam_calls == host.fail_seam_at_call:
                return False
            s_name = f"Seam_{len(host.seamlines)}"
            host.seamlines.append(
                {
                    "name": s_name,
                    "pat_a": pat_a,
                    "line_a": line_a,
                    "pat_b": pat_b,
                    "line_b": line_b,
                    "dir_a": dir_a,
                    "dir_b": dir_b,
                }
            )
            host.patterns[pat_a]["seams"].append(s_name)
            if pat_b != pat_a:
                host.patterns[pat_b]["seams"].append(s_name)
            return True

        def get_line_length(pat_idx: int, line_idx: int) -> float:
            if 0 <= pat_idx < len(host.patterns):
                lens = host.patterns[pat_idx]["line_lengths"]
                if 0 <= line_idx < len(lens):
                    return lens[line_idx]
            return -1.0

        def set_arrangement(pat_idx: int, arr_idx: int) -> None:
            host.patterns[pat_idx]["arrangement"] = {
                "ArrangementIndex": arr_idx,
                "ArrangementName": host.arrangement_points[arr_idx]["name"],
            }

        def set_arr_pos(pat_idx: int, px: int, py: int, off: int) -> None:
            arr = host.patterns[pat_idx]["arrangement"] or {}
            arr["offset"] = [px, py, off]
            host.patterns[pat_idx]["arrangement"] = arr

        def set_arr_ori(pat_idx: int, ori: int) -> None:
            arr = host.patterns[pat_idx]["arrangement"] or {}
            arr["orientation"] = ori
            host.patterns[pat_idx]["arrangement"] = arr

        def simulate(steps: int) -> bool:
            if (
                host.fail_sim_after_steps is not None
                and host.sim_steps_executed >= host.fail_sim_after_steps
            ):
                return False
            time.sleep(0.015)
            host.sim_steps_executed += int(steps)
            return True

        def new_project() -> None:
            host.patterns.clear()
            host.seamlines.clear()
            host.avatars.clear()
            host.fabrics = [{"name": "(Default for Simulation)", "material_type": 0}]

        pattern_api = SimpleNamespace(
            GetPatternCount=lambda: len(host.patterns),
            GetPatternPieceName=lambda i: host.patterns[i]["name"],
            SetPatternPieceName=lambda i, nm: host.patterns[i].__setitem__("name", nm),
            GetPatternPieceArea=lambda i: host.patterns[i]["area"],
            GetParticleDistanceOfPattern=lambda i: host.patterns[i]["pd"],
            SetParticleDistanceOfPattern=lambda i, pd: host.patterns[i].__setitem__(
                "pd", float(pd)
            ),
            GetPatternLayer=lambda i: host.patterns[i]["layer"],
            SetPatternLayer=lambda i, lyr: host.patterns[i].__setitem__("layer", int(lyr)),
            SetPatternFreeze=lambda i, v: host.patterns[i].__setitem__("freeze", bool(v)),
            SetPatternStrengthen=lambda i, v: host.patterns[i].__setitem__("strengthen", bool(v)),
            IsPatternPieceSolidify=lambda i: host.patterns[i]["solidify"],
            SetPatternPieceSolidify=lambda i, v: host.patterns[i].__setitem__("solidify", bool(v)),
            SetMeshTypeW=lambda i, mt: host.patterns[i].__setitem__("mesh_type", mt),
            GetBoundingBoxOfPattern=lambda: [
                {"PatternCount": str(len(host.patterns))},
                *[{"PatternIndex": str(idx), **p["bbox"]} for idx, p in enumerate(host.patterns)],
            ],
            GetLineLength=get_line_length,
            CreatePatternWithPoints=create_pattern,
            CreateInternalShapeWithPoints=lambda i, pts, closed: (
                host.patterns[i]["internals"].append((pts, closed)) or 0
            ),
            DeletePatternPiece=delete_pattern,
            AddSeamlinePairGroup=add_seamline,
            GetSeamlinePairGroupCount=lambda: len(host.seamlines),
            GetSeamlinePairGroupNameW=lambda idx: host.seamlines[idx]["name"],
            GetSeamlinePairGroupListInPattern=lambda i: list(host.patterns[i]["seams"]),
            GetArrangementList=lambda: list(host.arrangement_points),
            GetArrangementOfPattern=lambda i: host.patterns[i]["arrangement"],
            SetArrangement=set_arrangement,
            SetArrangementPosition=set_arr_pos,
            SetArrangementOrientation=set_arr_ori,
        )

        def add_fabric_w(path: str) -> int:
            idx = len(host.fabrics)
            host.fabrics.append({"name": Path(path).stem, "material_type": 0})
            return idx

        def assign_fabric(fab_idx: int, pat_idx: int, _opt: int) -> bool:
            if not (0 <= fab_idx < len(host.fabrics)):
                return False
            host.patterns[pat_idx]["fabric_index"] = fab_idx
            return True

        fabric_api = SimpleNamespace(
            GetFabricCount=lambda _cur=True: len(host.fabrics),
            GetFabricNameW=lambda i: host.fabrics[i]["name"],
            GetFabricIndexForPattern=lambda i: host.patterns[i]["fabric_index"],
            GetMaterialType=lambda i, _face=0: host.fabrics[i]["material_type"],
            GetBaseTextureMapImageFilePathW=lambda _i: "NONE",
            GetNormalMapImageFilePathW=lambda _i: "NONE",
            GetRoughnessMapImageFilePathW=lambda _i: "NONE",
            AddFabricW=add_fabric_w,
            AssignFabricToPattern=assign_fabric,
        )

        export_api = SimpleNamespace(
            GetAvatarCount=lambda: len(host.avatars),
            GetAvatarNameListW=lambda: list(host.avatars),
            GetAvatarGenderList=lambda: ["Female" for _ in host.avatars],
            ExportZPrjW=export_zprj_w,
        )

        import_api = SimpleNamespace(
            ImportZprjW=import_zprj_w,
        )

        def set_wind(_idx: int, opt: Any) -> bool:
            host.wind = copy.deepcopy(opt)
            return True

        utility_api = SimpleNamespace(
            GetMajorVersion=lambda: 2025,
            GetMinorVersion=lambda: 1,
            GetPatchVersion=lambda: 107,
            GetProjectNameW=lambda: "TestScene",
            GetProjectFilePathW=lambda: str(project_dir / "TestScene.zprj"),
            CheckZPRJForUnsavedChanges=lambda: False,
            NewProject=new_project,
            ResetClothArrangement=lambda: None,
            ReDrape3DArrangement=lambda _opt: None,
            GetWindControllerSettings=lambda _idx=0: copy.deepcopy(host.wind),
            SetWindControllerSettings=set_wind,
            Simulate=simulate,
            SetSimulationQuality=lambda *_args: None,
            SetSimulationLayerBasedCollisionDetection=lambda _b: None,
            Refresh3DWindow=lambda: None,
        )

        api_types = SimpleNamespace(
            ImportZPRJOption=lambda: SimpleNamespace(
                bAppend=False,
                bLoadAvatar=True,
                bLoadGarment=True,
                bLoadSceneAndProps=True,
                bLoadDisplaySettings=True,
                bLoadRenderProperties=True,
            ),
            ImportExportOption=lambda: SimpleNamespace(),
            WindControllerOptions=lambda: copy.deepcopy(host.wind),
        )

        return HostModules(
            modules={
                "pattern_api": pattern_api,
                "fabric_api": fabric_api,
                "export_api": export_api,
                "import_api": import_api,
                "utility_api": utility_api,
                "ApiTypes": api_types,
            }
        )


@pytest.fixture
def phase2_env(tmp_path: Path):
    state_dir = tmp_path / "md_state"
    asset_dir = tmp_path / "assets"
    export_dir = tmp_path / "exports"
    (asset_dir / "Fabric").mkdir(parents=True)
    export_dir.mkdir(parents=True)
    ((asset_dir / "Fabric") / "(Default for Simulation).zfab").write_text("zfab", encoding="utf-8")

    policy = SecurityPolicy(
        read_only_asset_roots=[asset_dir],
        writable_export_roots=[export_dir],
        private_runtime_dir=state_dir / "runtime",
    )
    policy.save(state_dir / "policy.json")

    host = StatefulMD2025Host()
    bridge = MarvelousDesignerMCPBridge(
        host_modules=host.to_host_modules(tmp_path),
        state_dir=state_dir,
        port=0,
        require_gui_window=False,
    )
    stop_evt = threading.Event()
    bridge.start(use_timer_pump=False)

    def _pump() -> None:
        while not stop_evt.is_set():
            bridge.server.tick()
            time.sleep(0.005)

    t = threading.Thread(target=_pump, daemon=True)
    t.start()

    cfg = ServerConfig(
        state_dir=state_dir,
        policy_file=state_dir / "policy.json",
        default_timeout_sec=5.0,
    )
    try:
        yield {"host": host, "bridge": bridge, "config": cfg}
    finally:
        stop_evt.set()
        t.join(timeout=2.0)
        bridge.stop()


@pytest.mark.asyncio
async def test_garment_batch_dry_run_build_concurrency_and_checkpoint_rollback(
    phase2_env: dict[str, Any],
) -> None:
    cfg: ServerConfig = phase2_env["config"]
    host: StatefulMD2025Host = phase2_env["host"]
    mcp1, client1 = create_server(cfg)
    mcp2, client2 = create_server(cfg)

    rect_pts = [
        {"x": 0.0, "y": 0.0, "type": 0},
        {"x": 260.0, "y": 0.0, "type": 0},
        {"x": 260.0, "y": 380.0, "type": 0},
        {"x": 0.0, "y": 380.0, "type": 0},
    ]

    try:
        s0 = (await mcp1.call_tool("md_get_scene_summary", {})).structured_content
        rev0 = s0["revision"]
        assert s0["pattern_count"] == 0

        # 1. Dry-run preflight with 2D preview image causes ZERO mutations in host
        dry = await mcp1.call_tool(
            "md_build_garment_batch",
            {
                "garment_name": "Vest_TwoPanel",
                "dry_run": True,
                "include_preview_on_dry_run": True,
                "fabrics": [{"ref": "sim_fab", "builtin_name": "(Default for Simulation).zfab"}],
                "patterns": [
                    {
                        "ref": "front",
                        "name": "Front_Panel",
                        "points": rect_pts,
                        "offset_2d_mm": [-320, 0],
                        "fabric_ref": "sim_fab",
                    },
                    {
                        "ref": "back",
                        "name": "Back_Panel",
                        "points": rect_pts,
                        "offset_2d_mm": [60, 0],
                        "fabric_ref": "sim_fab",
                    },
                ],
                "seams": [
                    {
                        "pattern_a": "front",
                        "edge_a": 1,
                        "pattern_b": "back",
                        "edge_b": 3,
                        "pairing": "start_to_end",
                    },
                    {
                        "pattern_a": "front",
                        "edge_a": 3,
                        "pattern_b": "back",
                        "edge_b": 1,
                        "pairing": "start_to_end",
                    },
                ],
            },
        )
        assert not dry.is_error
        assert any(isinstance(c, ImageContent) for c in dry.content)
        assert len(host.patterns) == 0

        # 2. Live commit builds both patterns, loads fabric, and stitches both seams
        commit = await mcp1.call_tool(
            "md_build_garment_batch",
            {
                "garment_name": "Vest_TwoPanel",
                "expected_revision": rev0,
                "dry_run": False,
                "fabrics": [{"ref": "sim_fab", "builtin_name": "(Default for Simulation).zfab"}],
                "patterns": [
                    {
                        "ref": "front",
                        "name": "Front_Panel",
                        "points": rect_pts,
                        "offset_2d_mm": [-320, 0],
                        "fabric_ref": "sim_fab",
                    },
                    {
                        "ref": "back",
                        "name": "Back_Panel",
                        "points": rect_pts,
                        "offset_2d_mm": [60, 0],
                        "fabric_ref": "sim_fab",
                    },
                ],
                "seams": [
                    {
                        "pattern_a": "front",
                        "edge_a": 1,
                        "pattern_b": "back",
                        "edge_b": 3,
                        "pairing": "start_to_end",
                    },
                    {
                        "pattern_a": "front",
                        "edge_a": 3,
                        "pattern_b": "back",
                        "edge_b": 1,
                        "pairing": "start_to_end",
                    },
                ],
            },
        )
        assert not commit.is_error, commit.content
        rev1 = commit.structured_content["revision"]
        assert rev1 != rev0
        assert len(host.patterns) == 2
        assert len(host.seamlines) == 2

        # 3. Dual-client optimistic concurrency race: both clients submit against rev1!
        win1 = await mcp1.call_tool(
            "md_set_pattern_properties",
            {
                "expected_revision": rev1,
                "operation_id": "op_prop_winner",
                "updates": [{"pattern_name": "Front_Panel", "particle_distance_mm": 12.0}],
            },
        )
        assert not win1.is_error
        rev2 = win1.structured_content["revision"]

        stale2 = await mcp2.call_tool(
            "md_set_pattern_properties",
            {
                "expected_revision": rev1,  # Stale!
                "updates": [{"pattern_name": "Back_Panel", "particle_distance_mm": 10.0}],
            },
        )
        assert stale2.is_error is True
        assert json.loads(stale2.content[0].text)["error_type"] == "STALE_TARGET"

        # 4. Idempotent replay of exact same operation_id returns cached result, whereas different params conflict
        replay = await mcp1.call_tool(
            "md_set_pattern_properties",
            {
                "expected_revision": rev1,
                "operation_id": "op_prop_winner",
                "updates": [{"pattern_name": "Front_Panel", "particle_distance_mm": 12.0}],
            },
        )
        assert not replay.is_error
        assert replay.structured_content["replayed_from_operation_cache"] is True
        assert replay.structured_content["revision"] == rev2

        conflict = await mcp1.call_tool(
            "md_set_pattern_properties",
            {
                "expected_revision": rev2,
                "operation_id": "op_prop_winner",
                "updates": [{"pattern_name": "Front_Panel", "particle_distance_mm": 8.0}],
            },
        )
        assert conflict.is_error is True
        assert json.loads(conflict.content[0].text)["error_type"] == "OPERATION_ID_CONFLICT"

        # 5. Mid-batch seam failure triggers automatic checkpoint rollback so no orphan patterns remain!
        host.fail_seam_at_call = host._seam_calls + 1
        failed_batch = await mcp1.call_tool(
            "md_build_garment_batch",
            {
                "garment_name": "Broken_Outer",
                "expected_revision": rev2,
                "patterns": [
                    {"ref": "o1", "name": "Outer_L", "points": rect_pts, "offset_2d_mm": [-700, 0]},
                    {"ref": "o2", "name": "Outer_R", "points": rect_pts, "offset_2d_mm": [400, 0]},
                ],
                "seams": [
                    {
                        "pattern_a": "o1",
                        "edge_a": 1,
                        "pattern_b": "o2",
                        "edge_b": 3,
                        "pairing": "start_to_end",
                    },
                ],
            },
        )
        host.fail_seam_at_call = None
        assert failed_batch.is_error is True
        err_payload = json.loads(failed_batch.content[0].text)
        assert err_payload["details"]["rollback_status"].startswith("restored_to_chk_")
        # Scene must have rolled back cleanly to exactly the 2 original patterns (`Front_Panel`, `Back_Panel`)!
        assert [p["name"] for p in host.patterns] == ["Front_Panel", "Back_Panel"]

        # 6. Fail-closed checkpoint gate: if ExportZPrjW fails (0 bytes), destructive delete is blocked untouched!
        rev_after_rb = (await mcp1.call_tool("md_get_scene_summary", {})).structured_content[
            "revision"
        ]
        host.fail_export_zprj = True
        blocked_del = await mcp1.call_tool(
            "md_delete_patterns",
            {"pattern_names": ["Front_Panel"], "expected_revision": rev_after_rb},
        )
        host.fail_export_zprj = False
        assert blocked_del.is_error is True
        assert json.loads(blocked_del.content[0].text)["error_type"] == "CHECKPOINT_FAILED"
        assert len(host.patterns) == 2

        # 7. Descending-index deletion + manual checkpoint restore roundtrip
        chk = (
            await mcp1.call_tool("md_create_checkpoint", {"label": "before_delete"})
        ).structured_content
        chk_id = chk["checkpoint"]["checkpoint_id"]
        del_ok = await mcp1.call_tool(
            "md_delete_patterns",
            {"pattern_names": ["Front_Panel", "Back_Panel"], "expected_revision": rev_after_rb},
        )
        assert not del_ok.is_error
        assert len(host.patterns) == 0

        restored = await mcp1.call_tool(
            "md_restore_checkpoint",
            {"checkpoint_id": chk_id, "expected_revision": del_ok.structured_content["revision"]},
        )
        assert not restored.is_error
        assert [p["name"] for p in host.patterns] == ["Front_Panel", "Back_Panel"]
        assert len(host.seamlines) == 2
    finally:
        client1.close_all()
        client2.close_all()


@pytest.mark.asyncio
async def test_arrangement_gate_staged_simulation_cancellation_and_wind(
    phase2_env: dict[str, Any],
) -> None:
    cfg: ServerConfig = phase2_env["config"]
    host: StatefulMD2025Host = phase2_env["host"]
    mcp, client = create_server(cfg)

    rect_pts = [
        {"x": 0.0, "y": 0.0, "type": 0},
        {"x": 240.0, "y": 0.0, "type": 0},
        {"x": 240.0, "y": 360.0, "type": 0},
        {"x": 0.0, "y": 360.0, "type": 0},
    ]

    try:
        rev0 = (await mcp.call_tool("md_get_scene_summary", {})).structured_content["revision"]
        created = await mcp.call_tool(
            "md_create_pattern",
            {"name": "Front_Piece", "points": rect_pts, "expected_revision": rev0},
        )
        assert not created.is_error
        rev1 = created.structured_content["revision"]

        # 1. Simulating without 3D arrangement when Avatar has arrangement points must trigger ARRANGEMENT_REQUIRED
        unarranged_sim = await mcp.call_tool(
            "md_simulate_drape",
            {"expected_revision": rev1, "steps": 40, "chunk_size": 20},
        )
        assert unarranged_sim.is_error is True
        assert json.loads(unarranged_sim.content[0].text)["error_type"] == "ARRANGEMENT_REQUIRED"

        # 2. Bind pattern to Torso_Front arrangement point & configure wind
        arr_res = await mcp.call_tool(
            "md_set_pattern_arrangement",
            {
                "expected_revision": rev1,
                "assignments": [
                    {
                        "pattern_name": "Front_Piece",
                        "arrangement_name": "Torso_Front",
                        "position_offset": [0, 10, 25],
                        "orientation": 1,
                    }
                ],
            },
        )
        assert not arr_res.is_error
        rev2 = arr_res.structured_content["revision"]

        wind_res = await mcp.call_tool(
            "md_configure_wind",
            {
                "expected_revision": rev2,
                "strength": 150.0,
                "decay": 0.2,
                "direction": [0.0, 0.0, 1.0],
            },
        )
        assert not wind_res.is_error
        assert wind_res.structured_content["wind_settings"]["strength"] == pytest.approx(150.0)
        rev3 = wind_res.structured_content["revision"]

        # 3. Two-stage progressive simulation (20mm x 30 steps -> 8mm x 30 steps, chunk_size=15)
        sim_ok = await mcp.call_tool(
            "md_simulate_drape",
            {
                "expected_revision": rev3,
                "chunk_size": 15,
                "stages": [
                    {"particle_distance_mm": 20.0, "steps": 30},
                    {"particle_distance_mm": 8.0, "steps": 30},
                ],
            },
        )
        assert not sim_ok.is_error, sim_ok.content
        assert sim_ok.structured_content["completed_steps"] == 60
        assert sim_ok.structured_content["stages_completed"] == 2
        assert host.patterns[0]["pd"] == pytest.approx(8.0)
        rev4 = sim_ok.structured_content["revision"]

        # 4. Async simulation + mid-flight IPC cancellation
        async_sim = await mcp.call_tool(
            "md_simulate_drape",
            {
                "expected_revision": rev4,
                "steps": 300,
                "chunk_size": 10,
                "async_run": True,
                "operation_id": "op_long_sim",
            },
        )
        assert not async_sim.is_error
        assert async_sim.structured_content["status"] == "running"
        time.sleep(0.04)

        cancel_res = await mcp.call_tool("md_cancel_operation", {"operation_id": "op_long_sim"})
        assert not cancel_res.is_error
        assert cancel_res.structured_content["cancelled"] is True

        # Wait briefly for next tick to finalize cancellation
        time.sleep(0.05)
        st_after = (
            await mcp.call_tool("md_get_operation_status", {"operation_id": "op_long_sim"})
        ).structured_content
        assert st_after["status"] == "cancelled"
        assert st_after["completed_steps"] < 300

        # 5. Solver failure (`Simulate` returns False) must fail cleanly without inflating completed_steps
        rev5 = (await mcp.call_tool("md_get_scene_summary", {})).structured_content["revision"]
        host.fail_sim_after_steps = host.sim_steps_executed + 10
        fail_sim = await mcp.call_tool(
            "md_simulate_drape",
            {"expected_revision": rev5, "steps": 40, "chunk_size": 10},
        )
        host.fail_sim_after_steps = None
        assert fail_sim.is_error is True
        fail_err = json.loads(fail_sim.content[0].text)
        assert fail_err["error_type"] == "SIMULATION_FAILED"
        assert fail_err["details"]["completed_steps"] == 10
    finally:
        client.close_all()


SQUARE = [(0, 0, 0), (20, 0, 0), (20, 20, 0), (0, 20, 0)]


@pytest.fixture
def offline_phase2(tmp_path):
    host = StatefulMD2025Host()
    modules = host.to_host_modules(tmp_path)
    dispatcher = SceneBridgeDispatcher(
        instance_id="offline",
        instance_gen=1,
        host=modules,
        capabilities=probe_capabilities(modules),
        policy=SecurityPolicy(private_runtime_dir=tmp_path),
        operations=OperationManager(1, tmp_path),
    )
    return host, dispatcher


def _checkpoint(ring):
    return ring.create_checkpoint(label="test", source_revision="v1", snapshot_counts={})


@pytest.mark.parametrize("slots", [2, 3])
def test_restore_reserves_baseline_target_and_escape(offline_phase2, slots):
    _, d = offline_phase2
    ring = d.checkpoints
    ring.max_entries = slots
    baseline, target = _checkpoint(ring), _checkpoint(ring)
    if slots == 2:
        with pytest.raises(BridgeMethodError):
            ring.restore_checkpoint(target.checkpoint_id, current_revision="v2", current_counts={})
    else:
        disposable = _checkpoint(ring)
        _, escape = ring.restore_checkpoint(
            target.checkpoint_id, current_revision="v2", current_counts={}
        )
        assert escape.file_path.exists() and not disposable.file_path.exists()
    assert baseline.file_path.exists() and target.file_path.exists()
    assert len(ring.list_checkpoints()) == slots


@pytest.mark.parametrize("failure", ["oversized", "false", "empty"])
def test_invalid_export_preserves_ring(offline_phase2, failure):
    _, d = offline_phase2
    ring = d.checkpoints
    ring.max_entries = 2
    d.policy.checkpoint_quota_mb = 1
    saved = [] if failure == "oversized" else [_checkpoint(ring), _checkpoint(ring)]

    def export(path, thumb):
        Path(path).write_bytes(
            {"oversized": b"x" * 1048577, "empty": b"", "false": b"data"}[failure]
        )
        return False if failure == "false" else path

    d.host.get("export_api").ExportZPrjW = export
    with pytest.raises(BridgeMethodError):
        _checkpoint(ring)
    assert len(ring.list_checkpoints()) == len(saved)
    assert all(item.file_path.exists() for item in saved)


@pytest.mark.parametrize("revision", [None, "stale"])
def test_restore_requires_current_revision(offline_phase2, revision):
    _, d = offline_phase2
    target = _checkpoint(d.checkpoints)
    with pytest.raises(BridgeMethodError):
        d.dispatch(
            "checkpoint.restore",
            dict(
                operation_id="restore",
                expected_revision=revision,
                checkpoint_id=target.checkpoint_id,
            ),
        )
    assert len(d.checkpoints.list_checkpoints()) == 1


def _broken_native(*args):
    raise RuntimeError("native failure")


@pytest.mark.parametrize("noop_import", [True, False])
def test_rollback_partial_first_pattern_and_replay(offline_phase2, noop_import):
    host, d = offline_phase2
    d.host.get("pattern_api").SetPatternPieceName = _broken_native
    if noop_import:
        d.host.get("import_api").ImportZprjW = lambda *args: True
    params = dict(
        operation_id="partial",
        expected_revision=d.compute_composite_revision(),
        patterns=[dict(name="test", ref="test", points=SQUARE)],
    )
    for _ in range(2):
        with pytest.raises(BridgeMethodError) as error:
            d.dispatch("garment.build_batch", params)
        assert error.value.extra_data["rollback_status"].startswith(
            "rollback_failed" if noop_import else "restored_to_"
        )
        assert len(host.patterns) == int(noop_import)
    assert len(d.checkpoints.list_checkpoints()) == 1


def _simulation(d, stages):
    d.host.get("pattern_api").CreatePatternWithPoints(SQUARE)
    return dict(
        operation_id="sim",
        expected_revision=d.compute_composite_revision(),
        allow_unarranged_flat_sim=True,
        chunk_size=1,
        stages=stages,
    )


@pytest.mark.parametrize(
    "invalid",
    [
        dict(steps=True),
        dict(steps=1, quality=4),
        dict(steps=1, particle_distance_mm=0),
        dict(steps=1, layer_collision="false"),
        dict(steps=500),
    ],
)
def test_validate_all_stages_before_checkpoint(offline_phase2, invalid):
    host, d = offline_phase2
    with pytest.raises(BridgeMethodError):
        d.dispatch("sim.drape", _simulation(d, [dict(steps=1), invalid]))
    assert not d.checkpoints.list_checkpoints() and host.sim_steps_executed == 0


def test_quality_and_active_retry(offline_phase2):
    host, d = offline_phase2
    seen = []
    d.host.get("utility_api").SetSimulationQuality = lambda q, m: seen.append((q, m))
    params = _simulation(d, [dict(steps=1, quality=q) for q in range(4)])
    d.dispatch("sim.drape", params)
    d.dispatch("sim.drape", params)
    for _ in range(4):
        d.operations.tick_active_job()
    assert d.operations.get_status("sim")["status"] == "succeeded"
    assert seen == [(0, 0), (1, 0), (2, 0), (3, 1)]
    assert host.sim_steps_executed == 4 and len(d.checkpoints.list_checkpoints()) == 1


@pytest.mark.parametrize("switch", [True, False])
def test_failed_job_keeps_recovery_info(offline_phase2, switch):
    host, d = offline_phase2
    util = d.host.get("utility_api")
    if not switch:
        util.Simulate = _broken_native
    d.dispatch("sim.drape", _simulation(d, [dict(steps=3)]))
    if switch:
        d.operations.tick_active_job()
        util.GetProjectFilePathW = lambda: "changed.zprj"
    d.operations.tick_active_job()
    status = d.operations.get_status("sim")
    assert status["status"] == "failed"
    assert status["result"]["checkpoint_id"]
    assert d.write_seq == 1 and host.sim_steps_executed == int(switch)


@pytest.mark.parametrize(
    "bad",
    [
        {"freeze": "false"},
        {"layer": True},
        {"layre": 1},
        {"pos_2d_mm": [0]},
        {"mesh_type": "bad"},
        {"particle_distance_mm": 201},
        {"edge_elastic": [{"edge": -1, "enabled": False}]},
        {"edge_elastic": [{"edge": 4, "enabled": False}]},
        {"edge_elastic": [{"edge": 0, "enabled": True, "ratio_pct": 10.7, "strength": 10}]},
        {"edge_elastic": [{"edge": 0, "enabled": False, "ratio_pct": 60}]},
        {"edge_elastic": [{"edge": 0, "enabled": False}] * 2},
        {"edge_elastic": [{"edge": 0, "enabled": True, "ratio_pct": 50, "strength": math.nan}]},
        {"width_shrinkage_pct": False},
        {"height_shrinkage_pct": 151},
        {},
    ],
)
def test_invalid_second_update_writes_nothing(offline_phase2, bad):
    host, d = offline_phase2
    for _ in range(2):
        d.host.get("pattern_api").CreatePatternWithPoints(SQUARE)
    before = host.snapshot_dict()
    with pytest.raises(BridgeMethodError):
        d.dispatch(
            "pattern.set_properties",
            dict(
                operation_id="update",
                expected_revision=d.compute_composite_revision(),
                updates=[dict(pattern_index=0, new_name="renamed"), dict(pattern_index=1, **bad)],
            ),
        )
    assert host.snapshot_dict() == before and d.write_seq == 0


def test_edge_elastic_exact_dispatch_and_release(offline_phase2):
    _, d = offline_phase2
    api = d.host.get("pattern_api")
    api.CreatePatternWithPoints(SQUARE)
    log = []
    api.SetPatternPieceElastic = lambda *a: log.append(("enable", *a))
    api.SetPatternPieceElasticStrength = lambda *a: log.append(("strength", *a))
    api.SetPatternPieceElasticStrengthRatio = lambda *a: log.append(("ratio", *a))
    api.SetWidthShrinkagePercentage = lambda *a: log.append(("width", *a))
    api.GetShrinkagePercentage = lambda i: {"Width": "90"}

    def apply(op, **change):
        return d.dispatch(
            "pattern.set_properties",
            dict(
                operation_id=op,
                expected_revision=d.compute_composite_revision(),
                updates=[dict(pattern_index=0, **change)],
            ),
        )

    apply("pull", edge_elastic=[dict(edge=1, enabled=True, ratio_pct=65, strength=10)])
    apply("release", edge_elastic=[dict(edge=1, enabled=False)])
    apply("scale", width_shrinkage_pct=90)
    assert log == [
        ("enable", 0, 1, True),
        ("strength", 0, 1, 10.0),
        ("ratio", 0, 1, 65),
        ("enable", 0, 1, False),
        ("width", 0, 90.0),
    ]
    assert d.dispatch("scene.get_summary", {})["patterns"][0]["shrinkage"] == {"Width": "90"}


def test_single_create_recovers_by_default(offline_phase2):
    host, d = offline_phase2
    d.host.get("pattern_api").SetPatternPieceName = _broken_native
    with pytest.raises(BridgeMethodError) as err:
        d.dispatch(
            "pattern.create",
            dict(
                operation_id="one",
                expected_revision=d.compute_composite_revision(),
                name="A",
                points=SQUARE,
            ),
        )
    assert err.value.extra_data["rollback_status"].startswith("restored_to_")
    assert not host.patterns


@pytest.mark.parametrize("second_edge", [0, 99])
def test_invalid_later_seam_does_not_sew_first(offline_phase2, second_edge):
    host, d = offline_phase2
    p = d.host.get("pattern_api")
    for name in ("A", "B"):
        p.SetPatternPieceName(p.CreatePatternWithPoints(SQUARE), name)
    seams = [
        dict(pattern_a=a, pattern_b=b, edge_a=edge, edge_b=0, direction_a=True, direction_b=False)
        for a, b, edge in [("A", "B", 0), ("B", "A", second_edge)]
    ]
    with pytest.raises(BridgeMethodError):
        d.dispatch(
            "seamline.add",
            dict(operation_id="sew", expected_revision=d.compute_composite_revision(), seams=seams),
        )
    assert host._seam_calls == 0


@pytest.mark.parametrize("response", [False, None, TypeError])
def test_import_failure_keeps_escape_and_never_retries(offline_phase2, response):
    _, d = offline_phase2
    target = _checkpoint(d.checkpoints)
    calls = []

    def failed_import(*args):
        calls.append(args)
        if response is TypeError:
            raise TypeError("native failure")
        return response

    d.host.get("import_api").ImportZprjW = failed_import
    with pytest.raises(BridgeMethodError) as err:
        d.checkpoints.restore_checkpoint(
            target.checkpoint_id, current_revision="v2", current_counts={}
        )
    assert len(calls) == 1
    assert d.checkpoints.get_record(err.value.extra_data["escape_checkpoint_id"]).file_path.exists()


def test_failed_simulation_preserves_recovery_on_readback_failure(offline_phase2):
    host, d = offline_phase2
    d.host.get("utility_api").SetSimulationQuality = lambda q, m: False
    d.dispatch("sim.drape", _simulation(d, [dict(steps=1, quality=1)]))
    d.compute_composite_revision = _broken_native
    d.operations.tick_active_job()
    status = d.operations.get_status("sim")
    assert host.sim_steps_executed == 0 and status["status"] == "failed"
    assert status["result"]["checkpoint_id"] and status["result"]["revision"] is None
    assert "finalize_error" in status["error"]


def test_unbound_md_2025_placeholder_does_not_bypass_arrangement_gate(offline_phase2):
    host, d = offline_phase2
    params = _simulation(d, [dict(steps=1)])
    host.patterns[0]["arrangement"] = {
        "ArrangementName": "Arrangement Point",
        "ArrangementOffsetZ": "50",
        "ArrangementOrientation": "180",
    }
    params.update(expected_revision=d.compute_composite_revision(), allow_unarranged_flat_sim=False)
    with pytest.raises(BridgeMethodError) as err:
        d.dispatch("sim.drape", params)
    assert err.value.error_type == "ARRANGEMENT_REQUIRED"
    assert not d.checkpoints.list_checkpoints()


def test_md_2025_active_save_does_not_corrupt_restore_source(offline_phase2):
    _, d = offline_phase2
    exporter = d.host.get("export_api")
    importer = d.host.get("import_api")
    export, restore = exporter.ExportZPrjW, importer.ImportZprjW
    active = ["test.zprj"]

    def export_active(path, thumb):
        active[0] = path
        return export(path, thumb)

    def import_active(path, opt):
        active[0] = path
        return restore(path, opt)

    exporter.ExportZPrjW = export_active
    importer.ImportZprjW = import_active
    d.host.get("utility_api").GetProjectFilePathW = lambda: active[0]
    result = d.dispatch("checkpoint.create", dict(operation_id="save"))
    assert result["working_copy_active"]
    ring = d.checkpoints
    baseline = ring.get_record(result["checkpoint"]["checkpoint_id"])
    original = baseline.file_path.read_bytes()
    old = Path(active[0])
    old.write_bytes(b"manual edits")
    assert baseline.file_path.read_bytes() == original
    ring.restore_checkpoint(baseline.checkpoint_id, current_revision="v2", current_counts={})
    assert old.read_bytes() == b"manual edits"
    work = Path(active[0])
    assert work != baseline.file_path and work.read_bytes() == original
    _checkpoint(ring)
    assert not work.exists()
    assert baseline.file_path.read_bytes() == original


@pytest.mark.parametrize("path", ["NULL", "E:/test/NULL.zprj"])
def test_md_2025_new_project_placeholder(offline_phase2, path):
    _, dispatcher = offline_phase2
    utility = dispatcher.host.get("utility_api")
    utility.GetProjectFilePathW = lambda: path
    utility.GetProjectNameW = lambda: "NULL"
    project = dispatcher.dispatch("scene.get_summary", {})["project"]
    assert project["project_path"] == (None if path == "NULL" else path)
    assert project["project_name"] == ("Untitled" if path == "NULL" else "NULL")
    assert dispatcher.host.current_project_path() == project["project_path"]


def test_fabric_count_is_not_an_index_bound(offline_phase2):
    host, d = offline_phase2
    host.fabrics.extend(
        [{"name": "Denim", "material_type": 0}, {"name": "Jersey", "material_type": 0}]
    )
    for index in [1, 2]:
        d.host.get("pattern_api").CreatePatternWithPoints(SQUARE)
        host.patterns[-1]["fabric_index"] = index
    d.host.get("fabric_api").GetFabricCount = lambda current: 2
    s = d.dispatch("scene.get_summary", {})
    assert [(f["index"], f["name"]) for f in s["fabrics"]] == [(1, "Denim"), (2, "Jersey")]
    result = d.dispatch("fabric.list", {"fabric_index": 2})
    assert result["scene_fabrics"][0]["assigned_patterns"] == [host.patterns[1]["name"]]
    assert result["revision"] == s["revision"]
    assert d._snapshot_counts()["fabric_count"] == 2


@pytest.mark.parametrize("mode", [0, 1])
def test_gpu_mode_readback_detects_cpu_fallback(offline_phase2, mode):
    host, d = offline_phase2
    d.host.get("utility_api").GetSimulationQuality = lambda: (0, mode)
    d.dispatch("sim.drape", _simulation(d, [dict(steps=1, quality=3)]))
    d.operations.tick_active_job()
    status = d.operations.get_status("sim")
    assert status["status"] == ("succeeded" if mode else "failed")
    assert status["result"]["stage_readbacks"][0]["host_mode"] == mode
    assert host.sim_steps_executed == mode


@pytest.mark.asyncio
async def test_template_mcp_catalog_preview_and_guarded_build(phase2_env):
    host = phase2_env["host"]
    mcp, client = create_server(phase2_env["config"])
    try:
        fields = (
            await mcp.call_tool("md_list_pattern_templates", {"template": "fitted_sheet"})
        ).structured_content
        assert fields["templates"]["fitted_sheet"]["fields"]["depth"]["source"] == "parameters"
        args = dict(
            template="fitted_sheet",
            parameters=dict(width=160, length=200, depth=24, tuck=9),
            unit="cm",
            prefix="Bedding",
        )
        preview = await mcp.call_tool("md_build_pattern_template", dict(args, include_dsl=True))
        assert preview.content[0].type == "image" and not host.patterns
        data = preview.structured_content
        assert data["draft"]["metrics_mm"]["corner_notch"] == 330
        assert data["preflight"]["seam_count"] == 4
        assert data["dsl"]["patterns"][0]["name"] == "Bedding_Fitted"
        for invalid in [
            dict(dry_run=False),
            dict(dry_run=False, expected_revision="old"),
            dict(parameters={"width": True}),
        ]:
            failed = await mcp.call_tool("md_build_pattern_template", args | invalid)
            assert failed.is_error and not host.patterns
        commit = dict(
            args,
            dry_run=False,
            expected_revision=data["observed_revision"],
            operation_id="template_case",
        )
        built = await mcp.call_tool("md_build_pattern_template", commit)
        assert built.structured_content["checkpoint_id"]
        assert len(host.patterns) == 1 and len(host.seamlines) == 4
        replay = await mcp.call_tool("md_build_pattern_template", commit)
        assert (
            replay.structured_content["checkpoint_id"] == built.structured_content["checkpoint_id"]
        )
        collision = await mcp.call_tool("md_build_pattern_template", args)
        assert collision.is_error and len(host.patterns) == 1
    finally:
        client.close_all()


@pytest.mark.asyncio
async def test_offline_template_draft_and_rollback(phase2_env, tmp_path):
    offline, c = create_server(ServerConfig(state_dir=tmp_path / "offline"))
    try:
        r = await offline.call_tool(
            "md_build_pattern_template", dict(template="top", include_preview_on_dry_run=False)
        )
        assert not r.is_error and r.structured_content["observed_revision"] is None
        assert r.structured_content["draft"]["defaulted_body"]
    finally:
        c.close_all()
    server, c = create_server(phase2_env["config"])
    try:
        host = phase2_env["host"]
        host.fail_seam_at_call = 2
        rev = (await server.call_tool("md_get_scene_summary", {})).structured_content["revision"]
        r = await server.call_tool(
            "md_build_pattern_template",
            dict(template="cushion", dry_run=False, expected_revision=rev),
        )
        assert r.is_error and "restored_to_chk_" in r.content[0].text
        assert not host.patterns and not host.seamlines
    finally:
        c.close_all()


@pytest.mark.asyncio
async def test_other_users_custom_arrangement_points_are_not_inferred(phase2_env):
    host = phase2_env["host"]
    host.arrangement_points = [dict(index=0, name="CustomChest"), dict(index=1, name="CustomBack")]
    server, c = create_server(phase2_env["config"])
    try:
        params = {
            "template": "bodice",
            "arrangement_points": {"Front": "CustomChest", "Back": "CustomBack"},
            "include_preview_on_dry_run": False,
        }
        preview = await server.call_tool("md_build_pattern_template", params)
        assert (
            not host.patterns
            and preview.structured_content["draft"]["measurement_source"] == "example"
        )
        result = await server.call_tool(
            "md_build_pattern_template",
            dict(
                params,
                dry_run=False,
                expected_revision=preview.structured_content["observed_revision"],
            ),
        )
        assert not result.is_error
        assert [p["arrangement"]["ArrangementName"] for p in host.patterns] == [
            "CustomChest",
            "CustomBack",
        ]
    finally:
        c.close_all()


@pytest.mark.asyncio
async def test_template_fabric_presets_resolve_by_role(phase2_env):
    config = phase2_env["config"]
    assets = Path(config.read_policy()["read_only_asset_roots"][0])
    (assets / "Fabric" / "Other.zfab").write_text("test", encoding="utf-8")
    mcp, c = create_server(config)
    args = dict(template="bodice", include_dsl=True, include_preview_on_dry_run=False)
    try:
        for bad in [
            {"Front": "Other.zfab"},
            {"*": "../Other.zfab"},
            {"*": "Other.zfab", "Unknown": "Other.zfab"},
        ]:
            r = await mcp.call_tool("md_build_pattern_template", dict(**args, fabric_presets=bad))
            assert r.is_error
        presets = {"*": "Other.zfab", "Back": "(Default for Simulation).zfab"}
        preview = await mcp.call_tool(
            "md_build_pattern_template", dict(**args, fabric_presets=presets)
        )
        assert len(preview.structured_content["dsl"]["fabrics"]) == 2
        r = await mcp.call_tool(
            "md_build_pattern_template",
            dict(
                **args,
                fabric_presets=presets,
                dry_run=False,
                expected_revision=preview.structured_content["observed_revision"],
            ),
        )
        assert not r.is_error
        assert [p["fabric_index"] for p in phase2_env["host"].patterns] == [1, 2]
    finally:
        c.close_all()


@pytest.mark.asyncio
async def test_layer_and_fabric_preview_without_writes(phase2_env):
    config = phase2_env["config"]
    assets = Path(config.read_policy()["read_only_asset_roots"][0])
    (assets / "Fabric" / "V2_Woven_Denim_1.zfab").write_text("test", encoding="utf-8")
    server, c = create_server(config)
    try:
        for name, count, params in [
            ("top", 6, {}),
            ("top", 8, {"fall_depth": 40}),
            ("bodice+trousers", 6, {"bodice.dart_intake": 12}),
        ]:
            args = dict(
                template=name,
                parameters=params,
                dry_run=True,
                auto_layers=True,
                fabric_presets={
                    "*": "(Default for Simulation).zfab",
                    "Back": "V2_Woven_Denim_1.zfab",
                },
                auto_arrange=False,
                arrangement_points={"Back": "myBack"},
            )
            result = await server.call_tool(
                "md_build_pattern_template", dict(**args, include_dsl=True)
            )
            assert not result.is_error
            data = result.structured_content
            assert data["preflight"]["pattern_count"] == count
            assert data["draft"]["requested_arrangements"] == {"Back": "myBack"}
            for p in data["dsl"]["patterns"]:
                assert p.get("layer", 0) == int(
                    any(p["ref"] in group for group in data["draft"]["outer_groups"])
                )
        assert not phase2_env["host"].patterns
    finally:
        c.close_all()


@pytest.mark.parametrize("scenario", ["generate", "empty", "existing", "unsupported"])
async def test_native_import_points(phase2_env, scenario):
    cfg, host = phase2_env["config"], phase2_env["host"]
    path = Path(cfg.read_policy()["read_only_asset_roots"][0]) / "fixture.obj"
    path.write_text("# mock")
    if scenario != "existing":
        host.avatars.clear()
    modules = phase2_env["bridge"].host_modules
    calls = []

    def load_avatar(name, opt):
        calls.append(name)
        assert (
            opt.bAdd and opt.ImportObjectType == 0 and opt.bAddArrangementPoints and opt.scale == 10
        )
        host.avatars.append("new")
        if scenario == "empty":
            host.arrangement_points.clear()
        return True

    if scenario != "unsupported":
        modules.get("ApiTypes").ImportExportOption = lambda: SimpleNamespace(
            bAdd=False, ImportObjectType=0, bAddArrangementPoints=False, scale=1.0
        )
    modules.get("import_api").ImportOBJW = load_avatar
    m, c = create_server(cfg)
    try:
        rev = (await m.call_tool("md_get_scene_summary", {})).structured_content["revision"]
        r = await m.call_tool(
            "md_import_avatar_with_points",
            dict(obj_path=str(path), scale=10, expected_revision=rev),
        )
        assert bool(r.is_error) == (scenario != "generate"), r.content
        assert len(calls) == int(scenario in ("generate", "empty"))
        if scenario == "empty":
            assert "checkpoint_id" in r.content[0].text
    finally:
        c.close_all()


async def test_inner_first(phase2_env):
    m, c = create_server(phase2_env["config"])
    try:

        async def build(stage):
            rev = (await m.call_tool("md_get_scene_summary", {})).structured_content["revision"]
            return await m.call_tool(
                "md_build_pattern_template",
                dict(
                    template="bodice+skirt", wear_stage=stage, expected_revision=rev, dry_run=False
                ),
            )

        assert (await build(None)).is_error
        assert (await build("skirt")).is_error
        first = await build("bodice")
        assert not first.is_error, first.content
        assert len(phase2_env["host"].patterns) == 2
        assert not (await build("skirt")).is_error
        assert len(phase2_env["host"].patterns) == 4
    finally:
        c.close_all()


@pytest.mark.parametrize("empty", [False, True])
def test_partial_or_no_anchors_do_not_start_simulation(offline_phase2, empty):
    host, d = offline_phase2
    params = _simulation(d, [dict(steps=1)])
    if empty:
        host.arrangement_points.clear()
    else:
        host.patterns[0]["arrangement"] = {"ArrangementName": host.arrangement_points[0]["name"]}
        host.patterns.append(dict(host.patterns[0], name="Unplaced", arrangement=None))
    params.update(expected_revision=d.compute_composite_revision(), allow_unarranged_flat_sim=False)
    with pytest.raises(BridgeMethodError) as err:
        d.dispatch("sim.drape", params)
    assert err.value.error_type == "ARRANGEMENT_REQUIRED"
    assert not d.checkpoints.list_checkpoints()


@pytest.mark.parametrize(
    "case", ["supported", "mixed", "partial", "duplicate", "unknown", "invalid", "flat"]
)
def test_per_piece_confirmation(offline_phase2, case):
    host, d = offline_phase2
    params = _simulation(d, [dict(steps=1)])
    name = host.patterns[0]["name"]
    if case == "mixed":
        host.patterns.append(
            dict(
                host.patterns[0],
                name="Bound",
                arrangement={"ArrangementName": host.arrangement_points[0]["name"]},
            )
        )
    else:
        host.arrangement_points.clear()
    if case in ("partial", "duplicate"):
        host.patterns.append(dict(host.patterns[0], name=name if case == "duplicate" else "Other"))
    params.update(
        expected_revision=d.compute_composite_revision(),
        allow_unarranged_flat_sim=case == "flat",
        confirmed_placements={
            "unknown" if case == "unknown" else name: "invalid" if case == "invalid" else "attached"
        },
    )
    if case in ("supported", "mixed"):
        d.dispatch("sim.drape", params)
        assert d.operations.get_status("sim")["status"] in ("running", "succeeded")
    else:
        with pytest.raises(BridgeMethodError) as err:
            d.dispatch("sim.drape", params)
        assert err.value.error_type == "ARRANGEMENT_REQUIRED"
        assert not d.checkpoints.list_checkpoints()


def test_buttons_discovery_only(offline_phase2, monkeypatch):
    _, d = offline_phase2

    def fail():
        pytest.fail("Do not unfasten buttons when probing status.")

    monkeypatch.setattr(d.host.get("utility_api"), "UnfastenAllButtons", fail, raising=False)
    symbols = d.dispatch("bridge.get_status", {})["button_api_symbols"]
    assert symbols["UnfastenAllButtons"] and not symbols["FastenButtons"]


@pytest.mark.parametrize("case", ["false_applied", "true_applied", "no_append", "double", "moved"])
async def test_wrap_capture_preview_and_checked_import(phase2_env, case):
    modules = phase2_env["bridge"].host_modules
    cfg = phase2_env["config"]
    calls = []
    exports = []

    def export(path, opt):
        assert opt.bExportAvatar and not opt.bExportGarment
        exports.append(Path(path))
        x = 15 if case == "moved" and len(exports) > 1 else 0
        Path(path).write_text(
            "".join(f"v {x + 60 * math.cos(i)} 1200 {60 * math.sin(i)}\n" for i in range(20))
        )
        return [path]

    def load(path, opt):
        assert opt.bAdd and opt.ImportObjectType == 2 and opt.bTrace2DPatternsUVMap
        calls.append(Path(path))
        assert "vt " in Path(path).read_text()
        for _ in range({"no_append": 0, "double": 2}.get(case, 1)):
            modules.get("pattern_api").CreatePatternWithPoints(SQUARE)
        return case != "false_applied"

    modules.get("ApiTypes").ImportExportOption = SimpleNamespace
    modules.get("export_api").ExportOBJW = export
    modules.get("import_api").ImportOBJW = load
    m, c = create_server(cfg)
    try:
        args = dict(spec=dict(form="arc", section_y_mm=1200), name="Wrap")
        pre = await m.call_tool("md_place_surface_sheet", args)
        assert not pre.is_error, pre.content
        assert not calls
        data = pre.structured_content
        res = await m.call_tool(
            "md_place_surface_sheet",
            dict(
                **args,
                dry_run=False,
                preview_id=data["preview_id"],
                expected_revision=data["observed_revision"],
            ),
        )
        assert res.is_error == (case in ("no_append", "double", "moved")), res.content
        assert len(calls) == int(case != "moved")
        assert not any(p.exists() for p in calls + exports)
        if not res.is_error:
            assert res.structured_content["host_return"] == (case == "true_applied")
            assert phase2_env["host"].patterns[-1]["name"] == "Wrap"
        elif case != "moved":
            assert "checkpoint_id" in res.content[0].text
    finally:
        c.close_all()


async def test_mesh_review_no_scene_change(phase2_env):
    cfg = phase2_env["config"]
    modules = phase2_env["bridge"].host_modules
    modules.get("pattern_api").CreatePatternWithPoints(SQUARE)
    modules.get("ApiTypes").ImportExportOption = SimpleNamespace

    def export(path, opt):
        points = (
            [(2, 2, -1), (2, 2, 1), (4, 2, 0)]
            if opt.bExportAvatar
            else [(0, 0, 0), (10, 0, 0), (0, 10, 0)]
        )
        Path(path).write_text("".join(f"v {x} {y} {z}\n" for x, y, z in points) + "f 1 2 3\n")
        return [path]

    modules.get("export_api").ExportOBJW = export
    m, c = create_server(cfg)
    try:
        rev = (await m.call_tool("md_get_scene_summary", {})).structured_content["revision"]
        result = await m.call_tool("md_check_surface_crossings", dict(expected_revision=rev))
        assert not result.is_error, result.content
        data = result.structured_content
        assert (
            data["avatar_crossings"]["triangle_pairs"] == 1
            and data["cloth_crossings"]["triangle_pairs"] == 0
        )
        assert data["cloth_crossings"]["component_pairs"] == []
        assert "component_pairs" not in data["avatar_crossings"]
        assert data["revision"] == rev and data["visual_review_required"]
        assert (
            await m.call_tool("md_check_surface_crossings", dict(expected_revision="old"))
        ).is_error
    finally:
        c.close_all()


@pytest.mark.asyncio
async def test_assign_library_preset_only_to_selected_pieces(phase2_env):
    cfg, host = phase2_env["config"], phase2_env["host"]
    server, client = create_server(cfg)
    try:
        args = dict(template="bodice", include_preview_on_dry_run=False)
        preview = await server.call_tool("md_build_pattern_template", args)
        result = await server.call_tool(
            "md_build_pattern_template",
            dict(
                **args,
                dry_run=False,
                expected_revision=preview.structured_content["observed_revision"],
            ),
        )
        assert not result.is_error
        key = host.patterns[0]["name"]
        args = dict(
            preset="(Default for Simulation).zfab",
            patterns=[key],
            expected_revision=result.structured_content["revision"],
            operation_id="fabric1",
        )
        for params in (
            dict(patterns=[key, key]),
            dict(patterns=["unknown"]),
            dict(preset="../a.zfab"),
            dict(expected_revision="stale"),
        ):
            r = await server.call_tool(
                "md_assign_fabric_preset", args | params | {"operation_id": None}
            )
            assert r.is_error
        assert len(host.fabrics) == 1
        for _ in range(2):
            r = await server.call_tool("md_assign_fabric_preset", args)
            assert not r.is_error, r.content
            assert r.structured_content["checkpoint_id"]
            assert r.structured_content["fabric_index"] == 1
        assert len(host.fabrics) == 2
        assert [p["fabric_index"] for p in host.patterns] == [1, 0]
    finally:
        client.close_all()


def _make_pair(d):
    api = d.host.get("pattern_api")
    for name in ("A", "B"):
        api.SetPatternPieceName(api.CreatePatternWithPoints(SQUARE), name)
    return api


@pytest.mark.parametrize("failure", [False, True])
def test_dense_sewing_defers_fine_mesh_and_keeps_rollback(offline_phase2, failure):
    host, d = offline_phase2
    api = d.host.get("pattern_api")
    setter = api.SetParticleDistanceOfPattern
    calls = []

    def set_distance(i, pd):
        calls.append((i, pd, len(host.seamlines)))
        if failure and i == 1:
            return False
        return setter(i, pd)

    api.SetParticleDistanceOfPattern = set_distance
    parts = [dict(name=f"P{i}", points=SQUARE) for i in range(13)]
    parts[0]["particle_distance_mm"] = 5
    parts[1]["particle_distance_mm"] = 8
    seams = [
        dict(
            pattern_a=f"P{i}",
            edge_a=1,
            pattern_b=f"P{i + 1}",
            edge_b=3,
            direction_a=True,
            direction_b=False,
        )
        for i in range(12)
    ]
    payload = dict(patterns=parts, seams=seams, expected_revision=d.compute_composite_revision())
    if failure:
        with pytest.raises(BridgeMethodError):
            d.dispatch("garment.build_batch", payload)
        assert not host.patterns and not host.seamlines
    else:
        d.dispatch("garment.build_batch", payload)
        assert [p["pd"] for p in host.patterns] == [5, 8] + [20] * 11
    assert calls == [(0, 5, 12), (1, 8, 12)]


def test_internal_sewing_cannot_skip_checkpoint_or_use_contour_batch(offline_phase2):
    from md_mcp_server.cad import compile_garment_batch
    from md_mcp_server.cad.garment_dsl import GarmentDSLCompileError

    host, d = offline_phase2
    _make_pair(d)
    args = dict(
        expected_revision=d.compute_composite_revision(),
        create_checkpoint=False,
        seams=[
            dict(
                pattern_a="A",
                pattern_b="B",
                internal_a=0,
                edge_a=0,
                edge_b=0,
                direction_a=True,
                direction_b=False,
            )
        ],
    )
    with pytest.raises(BridgeMethodError, match="requires a checkpoint"):
        d.dispatch("seamline.segments", args)
    with pytest.raises(BridgeMethodError, match="seamline.segments"):
        d.dispatch("garment.build_batch", args)
    assert not host.seamlines
    points = [dict(x=x, y=y, type=k) for x, y, k in SQUARE]
    with pytest.raises(GarmentDSLCompileError, match="md_add_seamlines"):
        compile_garment_batch(
            dict(patterns=[dict(name=k, points=points) for k in ("A", "B")], seams=args["seams"])
        )


@pytest.mark.parametrize(
    "position", [[1, 2], "123", [True, 0, 1], [0, 0.5, 1], [1, 2, 2**31], [1, 2, float("nan")]]
)
def test_bad_arrangement_never_writes_first(offline_phase2, position):
    host, d = offline_phase2
    _make_pair(d)
    rev = d.compute_composite_revision()
    with pytest.raises(BridgeMethodError, match="position_offset"):
        d.dispatch(
            "arrangement.set",
            dict(
                expected_revision=rev,
                assignments=[
                    dict(pattern_name="A", arrangement_index=0),
                    dict(pattern_name="B", arrangement_index=1, position_offset=position),
                ],
            ),
        )
    assert not any(p["arrangement"] for p in host.patterns)
    assert rev == d.compute_composite_revision()


def test_unavailable_or_ambiguous_binding_rejected_before_write(offline_phase2):
    host, d = offline_phase2
    api = _make_pair(d)
    rev = d.compute_composite_revision()
    first = dict(pattern_name="A", arrangement_index=0)
    second = dict(pattern_name="B", arrangement_name="Torso_Back")
    host.arrangement_points.append(dict(index=2, Name="Torso_Back"))
    with pytest.raises(BridgeMethodError, match="ambiguous"):
        d.dispatch("arrangement.set", dict(expected_revision=rev, assignments=[first, second]))
    api.SetArrangementPosition = None
    with pytest.raises(BridgeMethodError, match="SetArrangementPosition"):
        d.dispatch(
            "arrangement.set",
            dict(
                expected_revision=rev, assignments=[first, dict(second, position_offset=[0, 1, 2])]
            ),
        )
    assert not any(p["arrangement"] for p in host.patterns)


@pytest.mark.parametrize("discard", [False, True])
def test_arrangement_readback_separate_from_3d_placement(offline_phase2, discard):
    host, d = offline_phase2
    api = _make_pair(d)
    if discard:
        api.SetArrangementPosition = lambda *args: host.patterns[0]["arrangement"].update(
            offset=[0, 0, 0]
        )
    out = d.dispatch(
        "arrangement.set",
        dict(
            expected_revision=d.compute_composite_revision(),
            assignments=[
                dict(pattern_name="A", arrangement_name="Torso_Front", position_offset=[0, 10, -5])
            ],
        ),
    )
    assert not out["placement_3d_verified"] and out["may_require_reset"]
    item = out["assigned_patterns"][0]
    assert item["binding_readback_matches"] is True
    assert item["offset_readback_matches"] is not discard


def test_seam_add_rolls_back_partial_native_failure(offline_phase2):
    host, d = offline_phase2
    _make_pair(d)
    host.fail_seam_at_call = 2
    seams = [
        dict(pattern_a="A", pattern_b="B", edge_a=i, edge_b=i, direction_a=True, direction_b=False)
        for i in range(2)
    ]
    rev = d.compute_composite_revision()
    with pytest.raises(BridgeMethodError) as failed:
        d.dispatch("seamline.add", dict(expected_revision=rev, seams=seams))
    details = failed.value.extra_data
    assert details["rollback_status"] == "restored_to_" + details["checkpoint_id"]
    assert host._seam_calls == 2 and not host.seamlines and len(host.patterns) == 2
    assert details["current_revision"] == d.compute_composite_revision() != rev


def test_failed_fabric_readback_restores_original_preset_and_assignments(offline_phase2, tmp_path):
    host, d = offline_phase2
    _make_pair(d)
    asset = tmp_path / "library" / "cloth.zfab"
    asset.parent.mkdir()
    asset.touch()
    d.policy.read_only_asset_roots.append(asset.parent)
    api = d.host.get("fabric_api")
    assign = api.AssignFabricToPattern
    api.AssignFabricToPattern = lambda idx, pat, opt: True if pat == 1 else assign(idx, pat, opt)
    with pytest.raises(BridgeMethodError) as failed:
        d.dispatch(
            "fabric.assign",
            dict(
                expected_revision=d.compute_composite_revision(),
                resolved_path=str(asset),
                patterns=["A", "B"],
            ),
        )
    assert "readback mismatch" in str(failed.value)
    assert failed.value.extra_data["rollback_status"].startswith("restored_to_")
    assert len(host.fabrics) == 1 and [p["fabric_index"] for p in host.patterns] == [0, 0]


def test_explicit_stop_does_not_prevent_next_hot_reload(monkeypatch):
    import md_mcp_plugin as plugin

    events = []
    slot = {}

    def stop():
        events.append("stop")
        slot["active_bridge"] = None
        return dict(instance_id="old")

    def start(**kwargs):
        events.append("start")
        return dict(instance_id="new", host="localhost", port=0, md_version="test")

    slot["active_bridge"] = SimpleNamespace(stop=stop)
    monkeypatch.setattr(plugin, "get_or_init_runtime_slot", lambda: slot)
    monkeypatch.setattr(plugin, "reload_bridge_submodules", lambda: events.append("reload"))
    monkeypatch.setattr(plugin, "MarvelousDesignerMCPBridge", lambda: SimpleNamespace(start=start))
    plugin.stop_bridge()
    plugin.start_bridge()
    assert events == ["stop", "reload", "start"]
    assert "md_bridge.timer_pump" not in plugin._RELOADABLE_SUBMODULES


def test_placement_uses_one_point_snapshot_and_fresh_values_per_request(offline_phase2):
    host, d = offline_phase2
    api = _make_pair(d)
    calls = []

    def points():
        calls.append(1)
        return [dict(ArrangementIndex="0", Name=host.arrangement_points[0]["name"]), "Torso_Back"]

    api.GetArrangementList = points
    for label in ["Torso_Front", "Updated"]:
        host.arrangement_points[0]["name"] = label
        data = d.dispatch(
            "arrangement.set",
            dict(
                expected_revision=d.compute_composite_revision(),
                assignments=[
                    dict(pattern_name="A", arrangement_name=label),
                    dict(pattern_name="B", arrangement_name="Torso_Back"),
                ],
            ),
        )
        assert all(item["binding_readback_matches"] for item in data["assigned_patterns"])
    assert len(calls) == 2


def test_pattern_creation_rejects_bad_offset_before_checkpoint(offline_phase2):
    host, d = offline_phase2
    rev = d.compute_composite_revision()
    request = dict(
        name="Test",
        points=SQUARE,
        expected_revision=rev,
        arrangement=dict(arrangement_index=0, position_offset=[1]),
    )
    with pytest.raises(BridgeMethodError, match="position_offset"):
        d.dispatch("pattern.create", request)
    assert not host.patterns and not d.checkpoints.list_checkpoints()
    request["arrangement"]["position_offset"] = [0, 0, 10]
    result = d.dispatch("pattern.create", request)["created_pattern"]
    assert result["offset_readback_matches"] and not result["placement_3d_verified"]


def test_only_sheet_imports_consume_write_slots(offline_phase2):
    _, d = offline_phase2
    assert not d.is_mutating("surface.capture")
    assert d.is_mutating("garment.sheet") and d.is_mutating("garment.sheet_batch")
    with pytest.raises(BridgeMethodError, match="Stale revision"):
        d.dispatch(
            "surface.capture", dict(source="avatar", capture_id="0" * 32, expected_revision="old")
        )


def test_failed_seam_restore_preserves_both_errors(offline_phase2):
    host, d = offline_phase2
    _make_pair(d)
    host.fail_seam_at_call = 1
    d.host.get("import_api").ImportZprjW = lambda *_args: False
    seam = dict(
        pattern_a="A", pattern_b="B", edge_a=0, edge_b=0, direction_a=True, direction_b=False
    )
    with pytest.raises(BridgeMethodError, match="rejected by host") as failed:
        d.dispatch(
            "seamline.add", dict(expected_revision=d.compute_composite_revision(), seams=[seam])
        )
    info = failed.value.extra_data
    assert info["rollback_status"].startswith("rollback_failed:") and info["inspect_before_retry"]
    assert d.checkpoints.get_record(info["checkpoint_id"]).file_path.is_file()


def _detail_packet():
    def line(x):
        return {
            "PointList": [{"PointType": "Straight", "Position": {"x": x, "y": y}} for y in (0, 50)]
        }

    return {
        "PatternList": [
            dict(
                Name=name,
                ID=name,
                InternalLineList=[
                    dict(ShapeType=1, IsClosed=False, ID=name + "0", LineList=[line(20), line(30)])
                ],
            )
            for name in ["A", "B"]
        ],
        "SeamLinePairGroupList": [],
    }


@pytest.mark.parametrize("mistarget", [False, True])
def test_internal_seam_uses_real_shape_segment_and_checks_new_group(offline_phase2, mistarget):
    host, d = offline_phase2
    api = _make_pair(d)
    packet = _detail_packet()
    d._export_pattern_json_temp = lambda: packet
    calls = []

    def stitch(*args):
        calls.append(args)
        host.seamlines.append({"name": "test"})
        packet["SeamLinePairGroupList"].append(
            dict(
                PairList=[
                    dict(First=dict(ShapeID="A0"), Second=dict(ShapeID="B" if mistarget else "B0"))
                ]
            )
        )
        return True

    api.AddSeamlinePairGroup = stitch
    args = dict(
        expected_revision=d.compute_composite_revision(),
        seams=[
            dict(
                pattern_a="A",
                pattern_b="B",
                internal_a=0,
                edge_a=1,
                internal_b=0,
                edge_b=0,
                direction_a=True,
                direction_b=True,
            )
        ],
    )
    if mistarget:
        with pytest.raises(BridgeMethodError, match="Internal sewing") as failed:
            d.dispatch("seamline.segments", args)
        assert failed.value.extra_data["rollback_status"].startswith("restored_to_")
        assert not host.seamlines
    else:
        created = d.dispatch("seamline.segments", args)["created_seams"]
        assert created[0]["internal_a"] == 0 and created[0]["arc_length_a_mm"] == 50
    assert calls == [(0, 0, 1, 1, 0, 0, True, True)]


def test_unreadable_line_and_invalid_index_fail_before_sewing(offline_phase2):
    _, d = offline_phase2
    _make_pair(d)
    d._export_pattern_json_temp = _detail_packet
    for k in (False, -1, 1):
        args = dict(
            expected_revision=d.compute_composite_revision(),
            seams=[
                dict(
                    pattern_a="A",
                    pattern_b="B",
                    internal_a=k,
                    edge_a=0,
                    edge_b=0,
                    direction_a=True,
                    direction_b=True,
                )
            ],
        )
        with pytest.raises(BridgeMethodError, match="open internal shape"):
            d.dispatch("seamline.segments", args)
    assert not d.checkpoints.list_checkpoints()


def test_fabric_texture_targets_shared_fabric_and_validates_assignment(offline_phase2, tmp_path):
    from PIL import Image

    _, d = offline_phase2
    _make_pair(d)
    api = d.host.get("fabric_api")
    files = {}
    api.SetBaseTextureMapImageGivenFilePathW = lambda path, idx: files.update({idx: path})
    api.GetBaseTextureMapImageFilePathW = lambda idx: files.get(idx, "NONE")
    path = tmp_path / "fabric.png"
    d.policy.read_only_asset_roots.append(tmp_path)

    def apply():
        return d.dispatch(
            "fabric.texture",
            dict(fabric_index=0, path=str(path), expected_revision=d.compute_composite_revision()),
        )

    path.write_bytes(b"x" * 100)
    with pytest.raises(BridgeMethodError, match="PNG"):
        apply()
    assert not files and not d.checkpoints.list_checkpoints()
    Image.new("RGB", (4, 4), "red").save(path)
    result = apply()
    assert result["affected_patterns"] == ["A", "B"] and files[0] == str(path)
    api.GetBaseTextureMapImageFilePathW = lambda idx: "unrelated.png"
    with pytest.raises(BridgeMethodError, match="not confirmed") as failed:
        apply()
    assert failed.value.extra_data["rollback_status"].startswith("restored_to_")
