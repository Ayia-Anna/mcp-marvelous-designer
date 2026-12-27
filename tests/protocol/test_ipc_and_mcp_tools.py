"""Layer 2 protocol & MCP integration tests using real NonBlockingFramingServer + Mock MD Host."""

from __future__ import annotations

import base64
import io
import json
import socket
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.types import ImageContent, TextContent
from md_bridge.capability_probe import HostModules
from md_mcp_plugin import MarvelousDesignerMCPBridge
from PIL import Image, ImageDraw

from md_mcp_server.config import ServerConfig
from md_mcp_server.ipc_client import BridgeClientManager
from md_mcp_server.protocol import BridgeRPCError
from md_mcp_server.server import create_server


class FakeMDHost:
    """In-memory fake of Marvelous Designer 2025.1 embedded Python modules."""

    def __init__(self, asset_root: Path) -> None:
        self.asset_root = asset_root
        self.current_camera: int = 2
        self.saved_viewpoint: dict[str, Any] = {"cam": "user_custom_perspective"}
        self.restored_viewpoints: list[Any] = []
        self.patterns: list[dict[str, Any]] = [
            {
                "name": "Front_Bodice",
                "area": 98800.0,
                "pd": 15.0,
                "layer": 0,
                "fabric_index": 0,
                "bbox": {"width": 260.0, "height": 380.0},
                "points": [
                    {"x": -320.0, "y": 0.0, "type": 0},
                    {"x": -60.0, "y": 0.0, "type": 0},
                    {"x": -60.0, "y": 380.0, "type": 0},
                    {"x": -320.0, "y": 380.0, "type": 0},
                ],
                "line_lengths": [260.0, 380.0, 260.0, 380.0],
                "seams": ["SideSeam_R", "SideSeam_L"],
                "arrangement": {"point": "Torso_Front", "offset": [0, 0, 20]},
            },
            {
                "name": "Back_Bodice",
                "area": 98800.0,
                "pd": 15.0,
                "layer": 0,
                "fabric_index": 0,
                "bbox": {"width": 260.0, "height": 380.0},
                "points": [
                    {"x": 60.0, "y": 0.0, "type": 0},
                    {"x": 320.0, "y": 0.0, "type": 0},
                    {"x": 320.0, "y": 380.0, "type": 0},
                    {"x": 60.0, "y": 380.0, "type": 0},
                ],
                "line_lengths": [260.0, 380.0, 260.0, 380.0],
                "seams": ["SideSeam_R", "SideSeam_L"],
                "arrangement": {"point": "Torso_Back", "offset": [0, 0, -20]},
            },
        ]

    def to_host_modules(self) -> HostModules:
        host = self

        def export_thumbnail_3d_w(path: str) -> str:
            # Render distinct synthetic pixel content per camera index (2, 4, 8, 6)
            colors = {
                2: (50, 120, 210),
                4: (60, 180, 110),
                8: (200, 110, 60),
                6: (165, 80, 195),
            }
            im = Image.new("RGB", (256, 256), colors.get(host.current_camera, (90, 90, 90)))
            d = ImageDraw.Draw(im)
            d.text((20, 110), f"CAM={host.current_camera}", fill=(255, 255, 255))
            im.save(path, format="PNG")
            return path

        def export_pattern_json(path: str) -> bool:
            payload = {
                "PatternList": [
                    {"Name": p["name"], "PointList": p["points"]} for p in host.patterns
                ]
            }
            Path(path).write_text(json.dumps(payload), encoding="utf-8")
            return True

        def get_line_length(pat_idx: int, line_idx: int) -> float:
            if 0 <= pat_idx < len(host.patterns):
                lens = host.patterns[pat_idx]["line_lengths"]
                if 0 <= line_idx < len(lens):
                    return lens[line_idx]
            return -1.0

        pattern_api = SimpleNamespace(
            GetPatternCount=lambda: len(host.patterns),
            GetPatternPieceName=lambda i: host.patterns[i]["name"],
            GetPatternPieceArea=lambda i: host.patterns[i]["area"],
            GetParticleDistanceOfPattern=lambda i: host.patterns[i]["pd"],
            GetPatternLayer=lambda i: host.patterns[i]["layer"],
            GetBoundingBoxOfPattern=lambda i=None: (
                [p["bbox"] for p in host.patterns] if i is None else host.patterns[i]["bbox"]
            ),
            GetLineLength=get_line_length,
            GetPatternInformationW=lambda i: json.dumps(
                {"name": host.patterns[i]["name"], "points": host.patterns[i]["points"]}
            ),
            GetPatternInputInformationW=lambda i: json.dumps(
                {"points": host.patterns[i]["points"]}
            ),
            ExportPatternJSON=export_pattern_json,
            ImportPatternJSON=lambda _p: True,
            CreatePatternWithPoints=lambda _pts: len(host.patterns),
            SetParticleDistanceOfPattern=lambda _i, _pd: None,
            AddSeamlinePairGroup=lambda *_args: True,
            GetSeamlinePairGroupCount=lambda: 2,
            GetSeamlinePairGroupNameW=lambda idx: ["SideSeam_R", "SideSeam_L"][idx],
            GetSeamlinePairGroupListInPattern=lambda i: host.patterns[i]["seams"],
            GetArrangementList=lambda: [
                {"index": 0, "name": "Torso_Front"},
                {"index": 1, "name": "Torso_Back"},
            ],
            GetArrangementOfPatternW=lambda nm: next(
                (p["arrangement"] for p in host.patterns if p["name"] == nm), None
            ),
            SetArrangement=lambda _p, _a: None,
        )

        fabric_api = SimpleNamespace(
            GetFabricCount=lambda: 1,
            GetFabricNameW=lambda _i: "Cotton_Heavy_Jersey",
            GetFabricIndexForPattern=lambda i: host.patterns[i]["fabric_index"],
            GetMaterialType=lambda _i: "Fabric_Matte",
            GetBaseTextureMapImageFilePathW=lambda _i: str(host.asset_root / "cotton_albedo.png"),
            GetNormalMapImageFilePathW=lambda _i: str(host.asset_root / "cotton_normal.png"),
            GetRoughnessMapImageFilePathW=lambda _i: "",
            AddFabricW=lambda _p: 1,
            SetBaseTextureMapImageGivenFilePathW=lambda _i, _p: None,
        )

        export_api = SimpleNamespace(
            GetAvatarCount=lambda: 1,
            GetAvatarNameListW=lambda: ["FV2.1_Mia"],
            GetAvatarGenderList=lambda: ["Female"],
            ExportZPrjW=lambda p, _thumb: p,
            ExportThumbnail3DW=export_thumbnail_3d_w,
            ExportOBJW=lambda p, _opt: [p],
            ExportFBXW=lambda p, _opt: [p],
            ExportUSDW=lambda p, _opt, _uopt: [p],
        )

        import_api = SimpleNamespace(
            ImportZprjW=lambda _p: True,
        )

        def set_cam(idx: int) -> None:
            host.current_camera = idx

        def set_vp(vp: Any) -> None:
            host.restored_viewpoints.append(vp)

        utility_api = SimpleNamespace(
            GetMajorVersion=lambda: 2025,
            GetMinorVersion=lambda: 1,
            GetPatchVersion=lambda: 107,
            GetProjectNameW=lambda: "Vest_LookDev",
            GetProjectFilePathW=lambda: "E:/MD_Workspace/Projects/Vest_LookDev.zprj",
            CheckZPRJForUnsavedChanges=lambda: False,
            SetCamViewPoint=set_cam,
            GetViewPoint=lambda: host.saved_viewpoint,
            SetViewPoint=set_vp,
            Refresh3DWindow=lambda: None,
            Simulate=lambda _steps: True,
            ResetClothArrangement=lambda: None,
        )

        return HostModules(
            modules={
                "pattern_api": pattern_api,
                "fabric_api": fabric_api,
                "export_api": export_api,
                "import_api": import_api,
                "utility_api": utility_api,
            },
            import_errors={"gui_api": "ModuleNotFoundError: No module named 'gui_api'"},
        )


class _BackgroundTickDriver:
    """Drives `bridge.server.tick()` periodically in tests without needing an MD GUI window."""

    def __init__(
        self, bridge: MarvelousDesignerMCPBridge, *, manage_singleton: bool = True
    ) -> None:
        self.bridge = bridge
        self.manage_singleton = manage_singleton
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self.bridge.start(use_timer_pump=False, manage_singleton=self.manage_singleton)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.bridge.server.tick()
            time.sleep(0.005)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.bridge.stop()


@pytest.fixture
def mock_md_env(tmp_path: Path):
    state_dir = tmp_path / "md_state"
    asset_dir = tmp_path / "readonly_assets"
    export_dir = tmp_path / "writable_exports"
    asset_dir.mkdir(parents=True)
    export_dir.mkdir(parents=True)
    (asset_dir / "Silk_Charmeuse.zfab").write_text("zfab", encoding="utf-8")
    (asset_dir / "Denim_14oz.zfab").write_text("zfab", encoding="utf-8")

    from md_bridge.policy import SecurityPolicy

    policy = SecurityPolicy(
        read_only_asset_roots=[asset_dir],
        writable_export_roots=[export_dir],
        private_runtime_dir=state_dir / "runtime",
    )
    policy.save(state_dir / "policy.json")

    fake_host = FakeMDHost(asset_dir)
    bridge = MarvelousDesignerMCPBridge(
        host_modules=fake_host.to_host_modules(),
        state_dir=state_dir,
        port=0,  # ephemeral loopback port
        require_gui_window=False,
    )
    driver = _BackgroundTickDriver(bridge)
    driver.start()

    cfg = ServerConfig(
        state_dir=state_dir,
        policy_file=state_dir / "policy.json",
        view_max_size=768,
        default_timeout_sec=5.0,
    )
    try:
        yield {
            "state_dir": state_dir,
            "fake_host": fake_host,
            "bridge": bridge,
            "config": cfg,
        }
    finally:
        driver.stop()


def test_raw_framing_auth_sticky_and_split_frames(mock_md_env: dict[str, Any]) -> None:
    bridge: MarvelousDesignerMCPBridge = mock_md_env["bridge"]
    port = bridge.server.bound_port

    # 1. Calling business method before bridge.hello must fail with AUTH_REQUIRED
    with socket.create_connection(("127.0.0.1", port), timeout=3.0) as s_unauth:
        bad_req = json.dumps(
            {"jsonrpc": "2.0", "id": "1", "method": "bridge.ping", "params": {}}
        ).encode()
        s_unauth.sendall(struct.pack(">I", len(bad_req)) + bad_req)
        hdr = s_unauth.recv(4)
        length = struct.unpack(">I", hdr)[0]
        resp = json.loads(s_unauth.recv(length).decode())
        assert resp["error"]["data"]["error_type"] == "AUTH_REQUIRED"

    # 2. Sticky + split half-frames after valid authentication
    with socket.create_connection(("127.0.0.1", port), timeout=3.0) as s_ok:
        hello = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": "h1",
                "method": "bridge.hello",
                "params": {
                    "protocol_version": "1.0",
                    "instance_id": bridge.instance_id,
                    "auth_token": bridge.server.auth_token,
                },
            }
        ).encode()
        ping1 = json.dumps(
            {"jsonrpc": "2.0", "id": "p1", "method": "bridge.ping", "params": {}}
        ).encode()
        ping2 = json.dumps(
            {"jsonrpc": "2.0", "id": "p2", "method": "bridge.ping", "params": {}}
        ).encode()

        f_hello = struct.pack(">I", len(hello)) + hello
        f_p1 = struct.pack(">I", len(ping1)) + ping1
        f_p2 = struct.pack(">I", len(ping2)) + ping2

        # Trickle half of hello first, wait 30ms, then send rest of hello + sticky p1 + p2 together!
        combined = f_hello + f_p1 + f_p2
        s_ok.sendall(combined[:15])
        time.sleep(0.03)
        s_ok.sendall(combined[15:])

        received_ids: list[str] = []
        for _ in range(3):
            hdr = s_ok.recv(4)
            rlen = struct.unpack(">I", hdr)[0]
            body = bytearray()
            while len(body) < rlen:
                body.extend(s_ok.recv(rlen - len(body)))
            msg = json.loads(body.decode())
            received_ids.append(msg["id"])
        assert received_ids == ["h1", "p1", "p2"]


def test_multi_instance_requires_explicit_target_and_never_leaks_tokens(
    mock_md_env: dict[str, Any],
) -> None:
    state_dir: Path = mock_md_env["state_dir"]
    fake_host: FakeMDHost = mock_md_env["fake_host"]
    cfg: ServerConfig = mock_md_env["config"]

    bridge2 = MarvelousDesignerMCPBridge(
        host_modules=fake_host.to_host_modules(),
        state_dir=state_dir,
        port=0,
        require_gui_window=False,
    )
    driver2 = _BackgroundTickDriver(bridge2, manage_singleton=False)
    driver2.start()

    client = BridgeClientManager(cfg)
    try:
        insts = client.discover_instances()
        assert len(insts) == 2
        for inst in insts:
            pub = inst.to_public_dict()
            assert "auth_token" not in pub
            assert bridge2.server.auth_token not in json.dumps(pub)

        with pytest.raises(BridgeRPCError) as exc_info:
            client.call("scene.get_summary", {})
        assert exc_info.value.error_type == "INSTANCE_REQUIRED"

        # Explicit target succeeds cleanly
        res = client.call("scene.get_summary", {}, instance_id=bridge2.instance_id)
        assert res["instance_id"] == bridge2.instance_id
        assert res["pattern_count"] == 2
    finally:
        client.close_all()
        driver2.stop()


@pytest.mark.asyncio
async def test_mcp_server_phase1_tools_and_vision_closed_loop(mock_md_env: dict[str, Any]) -> None:
    cfg: ServerConfig = mock_md_env["config"]
    fake_host: FakeMDHost = mock_md_env["fake_host"]
    mcp, client = create_server(cfg)

    try:
        tools = await mcp.list_tools()
        tool_names = {t.name for t in tools}
        expected = {
            "md_list_instances",
            "md_get_status",
            "md_get_operation_status",
            "md_cancel_operation",
            "md_get_scene_summary",
            "md_inspect_pattern",
            "md_list_seamlines",
            "md_list_fabrics",
            "md_list_arrangement_points",
            "md_capture_views",
        }
        assert expected.issubset(tool_names)
        assert "md_execute_python" not in tool_names

        # 1. Status & scene summary
        status_res = await mcp.call_tool("md_get_status", {})
        assert status_res.is_error is False
        status_meta = status_res.structured_content
        assert status_meta["ok"] is True
        assert status_meta["plugin_online"] is True
        assert status_meta["capability_matrix"]["host_version"] == "2025.1.107"

        summary_res = await mcp.call_tool("md_get_scene_summary", {})
        assert summary_res.is_error is False
        summary = summary_res.structured_content
        assert summary["pattern_count"] == 2
        assert summary["avatar_count"] == 1
        assert summary["revision"].startswith("g")

        # 2. Pattern inspection & duplicate name ambiguity protection
        pat_res = await mcp.call_tool("md_inspect_pattern", {"pattern_name": "Front_Bodice"})
        assert pat_res.is_error is False
        pat_detail = pat_res.structured_content
        assert len(pat_detail["edges"]) == 4
        assert pat_detail["edges"][1]["arc_length_mm"] == pytest.approx(380.0)

        # Inject duplicate pattern name and verify AMBIGUOUS_PATTERN_NAME via isError=True
        fake_host.patterns.append(dict(fake_host.patterns[0]))
        ambig_res = await mcp.call_tool("md_inspect_pattern", {"pattern_name": "Front_Bodice"})
        assert ambig_res.is_error is True
        err_json = json.loads(ambig_res.content[0].text)
        assert err_json["error_type"] == "AMBIGUOUS_PATTERN_NAME"
        fake_host.patterns.pop()

        # 3. Fabrics (including read-only preset scan) & 3D arrangement points
        fabs_res = await mcp.call_tool(
            "md_list_fabrics",
            {"include_builtin_presets": True, "preset_query": "denim"},
        )
        assert fabs_res.is_error is False
        fabs = fabs_res.structured_content
        assert fabs["scene_fabric_count"] == 1
        assert fabs["preset_count"] == 1
        assert fabs["available_presets"][0]["filename"] == "Denim_14oz.zfab"

        arr_res = await mcp.call_tool("md_list_arrangement_points", {})
        assert arr_res.is_error is False
        arr = arr_res.structured_content
        assert arr["arrangement_point_count"] == 2

        # 4. Multi-modal view capture: 2D annotated blueprint + 3D 2x2 quad contact sheet + camera restore!
        cap_res = await mcp.call_tool(
            "md_capture_views",
            {"include_2d_blueprint": True, "include_3d_contact_sheet": True},
        )
        assert cap_res.is_error is False
        contents = cap_res.content
        meta = cap_res.structured_content

        img_blocks = [c for c in contents if isinstance(c, ImageContent)]
        txt_blocks = [c for c in contents if isinstance(c, TextContent)]
        assert len(img_blocks) == 2
        assert len(txt_blocks) == 1
        assert meta["blueprint_2d"]["provenance"] == "host_readback"
        assert meta["contact_sheet_3d"]["view_count"] == 4
        assert meta["contact_sheet_3d"]["all_views_distinct"] is True
        assert meta["camera_temporarily_switched_and_restored"] is True
        assert fake_host.restored_viewpoints[-1] == fake_host.saved_viewpoint

        # Decode both returned PNGs to verify valid PNG images matching max_size=768
        for blk in img_blocks:
            raw_png = base64.b64decode(blk.data)
            with Image.open(io.BytesIO(raw_png)) as im:
                assert im.width <= 768
                assert im.height <= 768
    finally:
        client.close_all()


@pytest.mark.asyncio
async def test_offline_status_reports_plugin_offline_gracefully(tmp_path: Path) -> None:
    empty_state = tmp_path / "empty_md_state"
    cfg = ServerConfig(state_dir=empty_state)
    mcp, client = create_server(cfg)
    try:
        status_res = await mcp.call_tool("md_get_status", {})
        assert status_res.is_error is False
        status = status_res.structured_content
        assert status["ok"] is True
        assert status["server_online"] is True
        assert status["plugin_online"] is False
        assert status["instance_count"] == 0
    finally:
        client.close_all()


@pytest.mark.parametrize("arity", [5, 6])
async def test_standard_views_use_per_angle_api_and_private_folders(mock_md_env, arity):
    bridge = mock_md_env["bridge"]
    host = mock_md_env["fake_host"]
    calls = []

    def export(*args):
        if len(args) != arity:
            raise TypeError("wrong overload")
        idx, folder, colorway, width, height, *fit = args
        calls.append((idx, colorway, width, height, fit))
        path = Path(folder) / "frame.png"
        Image.new("RGB", (16, 16), (idx, 0, 0)).save(path)
        return str(path)

    bridge.host_modules.get("export_api").ExportStdViewImage = export
    mcp, client = create_server(mock_md_env["config"])
    try:
        result = await mcp.call_tool(
            "md_capture_views",
            {
                "include_2d_blueprint": False,
                "views_3d": ["left", "front"],
                "max_size": 256,
            },
        )
        assert not result.is_error, result.content
        assert calls == [(i, 0, 1024, 1024, [True] if arity == 6 else []) for i in (6, 2, 6)]
        assert result.structured_content["refreshed_view"] == "left"
        meta = result.structured_content["contact_sheet_3d"]
        assert meta["views"] == ["front", "left"]
        assert meta["all_views_distinct"] and meta["width"] == 256
        assert not host.restored_viewpoints
        assert not list(bridge.runtime_dir.glob("capture_*"))
    finally:
        client.close_all()


@pytest.mark.parametrize(
    "failure", ["missing_restore", "restore_false", "outside", "bad_png", "duplicate"]
)
async def test_capture_failure_is_reported_and_cleaned(mock_md_env, tmp_path, failure):
    bridge = mock_md_env["bridge"]
    utility = bridge.host_modules.get("utility_api")
    export = bridge.host_modules.get("export_api")
    outside = tmp_path / "keep.png"
    Image.new("RGB", (16, 16)).save(outside)
    before = outside.read_bytes()
    views = ["front"]
    switched = []
    utility.SetCamViewPoint = switched.append
    if failure == "missing_restore":
        utility.SetViewPoint = None
    elif failure == "restore_false":
        utility.SetViewPoint = lambda vp: False
    elif failure == "outside":
        export.ExportThumbnail3DW = lambda path: str(outside)
    elif failure == "bad_png":
        export.ExportThumbnail3DW = lambda path: Path(path).write_bytes(b"broken")
    else:
        views *= 2
    mcp, client = create_server(mock_md_env["config"])
    try:
        result = await mcp.call_tool(
            "md_capture_views",
            {
                "views_3d": views,
                "include_2d_blueprint": False,
            },
        )
        assert result.is_error
        if failure in ("missing_restore", "duplicate"):
            assert not switched
        if failure == "restore_false":
            assert "restoration failed" in result.content[0].text
        assert outside.read_bytes() == before
        assert not list(bridge.runtime_dir.glob("capture_*"))
    finally:
        client.close_all()


async def test_targeted_cancel_does_not_signal_another_job(mock_md_env):
    bridge = mock_md_env["bridge"]
    mcp, client = create_server(mock_md_env["config"])
    try:
        result = await mcp.call_tool("md_cancel_operation", {"operation_id": "unknown_job"})
        assert not result.is_error
        assert not result.structured_content["stop_beacon_written"]
        assert not bridge.operations.stop_beacon_path.exists()
    finally:
        client.close_all()


def test_scene_filter_and_single_fabric_snapshot(mock_md_env):
    bridge = mock_md_env["bridge"]
    patterns = mock_md_env["fake_host"].patterns
    patterns[0]["seams"] = [1]
    dispatch = bridge.dispatcher.dispatch
    filtered = dispatch("seamline.list", {"pattern_index": 0})
    assert filtered["total_seamline_groups"] == 2
    assert filtered["seamline_groups"] == [{"name": "SideSeam_L", "index": 1}]
    calls = []
    bridge.host_modules.get("fabric_api").GetFabricCount = lambda: calls.append(1) or 2
    fabrics = dispatch("fabric.list", {"fabric_index": 0})
    assert calls == [1]
    assert len(fabrics["scene_fabrics"]) == 1
    assert fabrics["scene_fabric_count"] == 2
    assert fabrics["revision"] == dispatch("scene.get_summary", {})["revision"]


def test_missing_pattern_count_is_not_an_empty_scene(mock_md_env):
    bridge = mock_md_env["bridge"]
    bridge.host_modules.get("pattern_api").GetPatternCount = None
    client = BridgeClientManager(mock_md_env["config"])
    try:
        status = client.call("bridge.get_status")
        assert status["revision"] is None and "pattern count" in status["revision_error"]
        with pytest.raises(BridgeRPCError, match="pattern count"):
            client.call("scene.get_summary")
    finally:
        client.close_all()


@pytest.mark.parametrize("bad_token", ["wrong", "非ASCII"])
def test_invalid_auth_returns_structured_error(mock_md_env, bad_token):
    bridge = mock_md_env["bridge"]
    with socket.create_connection(("127.0.0.1", bridge.server.bound_port), timeout=2) as sock:
        data = json.dumps(
            {
                "id": 1,
                "jsonrpc": "2.0",
                "method": "bridge.hello",
                "params": {
                    "instance_id": bridge.instance_id,
                    "auth_token": bad_token,
                    "protocol_version": "1.0",
                },
            }
        ).encode()
        sock.sendall(struct.pack(">I", len(data)) + data)
        with sock.makefile("rb") as f:
            (length,) = struct.unpack(">I", f.read(4))
            assert json.loads(f.read(length))["error"]["data"]["error_type"] == "AUTH_REQUIRED"


def test_discovery_ignores_mismatched_record_before_cleanup(tmp_path):
    registry = tmp_path / "instances"
    registry.mkdir()
    keep = tmp_path / "keep.token"
    keep.write_text("keep", encoding="utf-8")
    (registry / "wrong.json").write_text(json.dumps({"instance_id": "../keep", "pid": -1}))
    client = BridgeClientManager(ServerConfig(state_dir=tmp_path))
    assert client.discover_instances() == []
    assert keep.is_file()


async def test_real_stdio_server_handshake_and_tool_call(mock_md_env):
    import sys

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "md_mcp_server.cli", "--state-dir", str(mock_md_env["state_dir"])],
    )
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            init = await session.initialize()
            assert "md_search_knowledge" in init.instructions
            tools = await session.list_tools()
            assert len(tools.tools) == len({t.name for t in tools.tools})
            assert {
                "md_search_knowledge",
                "md_save_project",
                "md_open_project",
                "md_export_garment",
                "md_plan_construction",
                "md_get_construction_guide",
                "md_measure_drape",
                "md_plan_segmented_arc",
                "md_assign_fabric_preset",
                "md_plan_tension",
                "md_build_pattern_template",
                "md_list_pattern_templates",
                "md_place_surface_sheet",
            } <= {t.name for t in tools.tools}
            found = await session.call_tool("md_search_knowledge", {"query": "领尖翘起"})
            key = found.structured_content["results"][0]["id"]
            guide = await session.call_tool("md_get_construction_guide", {"ids": [key]})
            call = guide.structured_content["guides"][0]["example_call"]
            preview = await session.call_tool(call["tool"], call["arguments"])
            assert key in preview.structured_content["knowledge"]["ids"]
            reply = await session.call_tool("md_get_scene_summary", {}, read_timeout_seconds=5)
            assert not reply.is_error
            assert reply.structured_content["pattern_count"] == 2


@pytest.mark.parametrize("length", [0, 16 * 1024 * 1024 + 1])
def test_invalid_frame_length_closes_without_waiting_for_payload(mock_md_env, length):
    with socket.create_connection(
        ("127.0.0.1", mock_md_env["bridge"].server.bound_port), timeout=2
    ) as sock:
        sock.sendall(struct.pack(">I", length))
        assert sock.recv(1) == b""


def test_md_2025_indexed_boxes_and_explicit_fabric_arguments(mock_md_env):
    bridge = mock_md_env["bridge"]
    pattern = bridge.host_modules.get("pattern_api")
    pattern.GetBoundingBoxOfPattern = lambda: [
        {"PatternCount": "2"},
        {"PatternIndex": "1", "Width": "200"},
        {"PatternIndex": "0", "Width": "100"},
    ]
    fabric = bridge.host_modules.get("fabric_api")
    fabric.GetFabricCount = lambda current: 1 if current else 0
    fabric.GetMaterialType = lambda index, face: 7 if face == 0 else 8
    result = bridge.dispatcher.dispatch("scene.get_summary", {})
    assert [p["bounding_box"]["Width"] for p in result["patterns"]] == ["100", "200"]
    assert result["fabric_count"] == 1
    assert result["fabrics"][0]["material_type"] == 7


def test_multiview_rejects_mixed_scene_revisions():
    from md_mcp_server.tools.vision_tools import _capture_slices

    calls = []

    def capture(method, params, **kwargs):
        calls.append(params["views_3d"])
        return {"revision": str(len(calls)), "views_3d": {params["views_3d"][0]: {}}}

    with pytest.raises(BridgeRPCError, match="Scene changed"):
        _capture_slices(SimpleNamespace(call=capture), "instance", "folder", False, True, None)
    assert calls == [["front"], ["right"]]


async def test_fabric_metadata_and_absent_texture_sentinels(mock_md_env):
    api = mock_md_env["bridge"].host_modules.get("fabric_api")
    api.GetBaseTextureMapImageFilePathW = lambda i: "NONE"
    api.GetNormalMapImageFilePathW = lambda i: "textures/none.png"
    api.GetFabricInfoW = lambda i: json.dumps({"sample": i})
    api.GetFabricInformation = lambda i: {"name": "test"}
    mcp, client = create_server(mock_md_env["config"])
    try:
        summary = await mcp.call_tool("md_get_scene_summary", {})
        result = await mcp.call_tool(
            "md_list_fabrics", {"include_details": True, "fabric_index": 0}
        )
        assert not summary.is_error and not result.is_error
        assert summary.structured_content["revision"] == result.structured_content["revision"]
        basic = summary.structured_content["fabrics"][0]
        full = result.structured_content["scene_fabrics"][0]
        assert "host_details" not in basic
        assert basic["maps"] == full["maps"]
        assert full["maps"]["base_color"] is None
        assert full["maps"]["normal"] == "textures/none.png"
        assert full["host_details"] == {
            "GetFabricInfo": {"sample": 0},
            "GetFabricInformation": {"name": "test"},
        }
    finally:
        client.close_all()


def test_admin_plugin_paths_resolve_the_bundled_code(capsys):
    from pathlib import Path

    from md_mcp_server import admin_cli

    assert admin_cli.main(["plugin-path"]) == 0
    paths = json.loads(capsys.readouterr().out)
    assert all(Path(value).is_file() for value in paths.values())
    assert (Path(paths["resident_plugin"]).parent / "md_bridge" / "inputs.py").is_file()
