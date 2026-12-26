"""Layer 1 unit tests: CAD geometry validation, edge remapping, policy sandbox, Win32 timer, and adapters."""

from __future__ import annotations

import ctypes
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from md_bridge.capability_probe import (
    TIER_RUNTIME_VISIBLE,
    TIER_UNAVAILABLE,
    HostModules,
    probe_capabilities,
)
from md_bridge.operations import (
    ChunkedJob,
    OperationConflictError,
    OperationManager,
    OperationRecord,
)
from md_bridge.policy import PolicyViolationError, SecurityPolicy
from md_bridge.timer_pump import Win32MainThreadTimerPump, get_current_os_thread_id

from md_mcp_server.cad import GeometryValidationError, validate_and_normalize_pattern


class TestGeometryValidatorAndRemapping:
    def test_ccw_rectangle_preserved_without_remapping(self) -> None:
        pts = [
            {"x": 0.0, "y": 0.0, "type": 0},
            {"x": 200.0, "y": 0.0, "type": 0},
            {"x": 200.0, "y": 300.0, "type": 0},
            {"x": 0.0, "y": 300.0, "type": 0},
            # Redundant closing vertex should be deduplicated automatically
            {"x": 0.0, "y": 0.0, "type": 0},
        ]
        res = validate_and_normalize_pattern(pts)
        assert res.original_winding == "CCW"
        assert res.winding_reversed is False
        assert res.area_mm2 == pytest.approx(60000.0)
        assert len(res.normalized_vertices) == 4
        assert len(res.segments) == 4
        for idx in range(4):
            assert res.remap_edge_reference(idx, True) == (idx, True)

    def test_cw_rectangle_reverses_to_ccw_and_remaps_edges_k_to_m_minus_1_minus_k(self) -> None:
        # CW order: C0(0,0) -> C1(0,300) [old edge 0: left up] -> C2(200,300) [old edge 1: top right]
        # -> C3(200,0) [old edge 2: right down] -> C0(0,0) [old edge 3: bottom left]
        cw_pts = [
            {"x": 0.0, "y": 0.0, "type": 0},
            {"x": 0.0, "y": 300.0, "type": 0},
            {"x": 200.0, "y": 300.0, "type": 0},
            {"x": 200.0, "y": 0.0, "type": 0},
        ]
        with pytest.raises(GeometryValidationError, match="Clockwise"):
            validate_and_normalize_pattern(cw_pts, normalize_winding=False)

        res = validate_and_normalize_pattern(cw_pts, normalize_winding=True)
        assert res.original_winding == "CW"
        assert res.winding_reversed is True
        assert res.signed_area_mm2 == pytest.approx(60000.0)

        # Old edge 0 was left vertical edge (0,0)->(0,300), length 300.
        # In CCW [C0(0,0), C3(200,0), C2(200,300), C1(0,300)], left vertical edge is now segment 3: C1(0,300)->C0(0,0)!
        new_edge, new_dir = res.remap_edge_reference(0, True)
        assert new_edge == 3
        assert new_dir is False
        assert res.segments[new_edge].approx_arc_length_mm == pytest.approx(300.0)
        assert res.segments[new_edge].start == (0.0, 300.0)
        assert res.segments[new_edge].end == (0.0, 0.0)

        # Old edge 3 was bottom horizontal edge (200,0)->(0,0), length 200 -> maps to new edge 0: (0,0)->(200,0)
        new_edge_bottom, new_dir_bottom = res.remap_edge_reference(3, True)
        assert new_edge_bottom == 0
        assert new_dir_bottom is False
        assert res.segments[new_edge_bottom].approx_arc_length_mm == pytest.approx(200.0)

    def test_curved_neckline_groups_spline_controls_into_single_logical_segment(self) -> None:
        # 4 corners (type=0) + 2 spline control points (type=2) on the top neckline edge => still 4 logical segments!
        pts = [
            {"x": -150.0, "y": 0.0, "type": 0},
            {"x": 150.0, "y": 0.0, "type": 0},
            {"x": 150.0, "y": 400.0, "type": 0},
            {"x": 50.0, "y": 350.0, "type": 2},
            {"x": -50.0, "y": 350.0, "type": 2},
            {"x": -150.0, "y": 400.0, "type": 0},
        ]
        res = validate_and_normalize_pattern(pts)
        assert len(res.normalized_vertices) == 6
        assert len(res.segments) == 4
        top_seg = res.segments[2]
        assert top_seg.is_curved is True
        assert len(top_seg.control_points) == 2
        # Curved dip neckline arc must be strictly longer than straight 300mm chord
        assert top_seg.approx_arc_length_mm > 305.0

    @pytest.mark.parametrize(
        "bad_pts,err_pattern",
        [
            ([{"x": 0, "y": 0}, {"x": 10, "y": 0}], "at least 3"),
            (
                [{"x": float("nan"), "y": 0}, {"x": 100, "y": 0}, {"x": 0, "y": 100}],
                "Non-finite",
            ),
            (
                [{"x": 0, "y": 0}, {"x": 0.1, "y": 0}, {"x": 0, "y": 100}],
                "Degenerate adjacent",
            ),
            (
                # Figure-8 self-intersecting hourglass
                [
                    {"x": 0.0, "y": 0.0, "type": 0},
                    {"x": 200.0, "y": 200.0, "type": 0},
                    {"x": 200.0, "y": 0.0, "type": 0},
                    {"x": 0.0, "y": 200.0, "type": 0},
                ],
                "Self-intersecting",
            ),
        ],
    )
    def test_invalid_geometries_rejected(self, bad_pts: list[dict], err_pattern: str) -> None:
        with pytest.raises(GeometryValidationError, match=err_pattern):
            validate_and_normalize_pattern(bad_pts)


class TestSecurityPolicyAndAdapters:
    def test_policy_blocks_repo_and_outside_roots_and_companion_collisions(
        self, tmp_path: Path
    ) -> None:
        read_dir = tmp_path / "assets"
        write_dir = tmp_path / "exports"
        runtime_dir = tmp_path / "runtime"
        read_dir.mkdir()
        write_dir.mkdir()

        sample_asset = read_dir / "Silk.zfab"
        sample_asset.write_text("zfab", encoding="utf-8")

        policy = SecurityPolicy(
            read_only_asset_roots=[read_dir],
            writable_export_roots=[write_dir],
            private_runtime_dir=runtime_dir,
            allow_overwrite_exports=False,
        )

        assert policy.validate_read_path(sample_asset) == sample_asset.resolve()

        # Cannot write to read-only root
        with pytest.raises(PolicyViolationError, match="outside authorized writable_export_roots"):
            policy.validate_write_path(read_dir / "hack.obj")

        # Cannot write into the MCP code repository even if someone misconfigured writable_export_roots!
        repo_root = Path(__file__).resolve().parents[2]
        misconfigured = SecurityPolicy(
            read_only_asset_roots=[read_dir],
            writable_export_roots=[write_dir, repo_root],
            private_runtime_dir=runtime_dir,
        )
        with pytest.raises(PolicyViolationError, match="protected code/system root"):
            misconfigured.validate_write_path(repo_root / "plugin" / "evil.py")

        # Companion file overwrite protection (.obj + .mtl)
        existing_mtl = write_dir / "look.mtl"
        existing_mtl.write_text("newmtl cloth", encoding="utf-8")
        with pytest.raises(PolicyViolationError, match="already exists"):
            policy.validate_write_path(write_dir / "look.obj", companion_suffixes=(".mtl",))

        # Succeeds when overwrite=True is explicitly granted
        valid_out = policy.validate_write_path(
            write_dir / "look.obj",
            overwrite=True,
            companion_suffixes=(".mtl",),
        )
        assert valid_out == (write_dir / "look.obj").resolve()

    def test_wide_char_dispatch_and_export_zprj_two_arg_guard(self, tmp_path: Path) -> None:
        calls: list[tuple] = []

        def export_zprj_w(path: str, create_thumb: bool) -> str:
            calls.append(("ExportZPrjW", path, create_thumb))
            return path

        fake_export = SimpleNamespace(
            ExportZPrjW=export_zprj_w,
            ExportZPrj=lambda _p: (_ for _ in ()).throw(
                AssertionError("Should prefer ExportZPrjW on Windows")
            ),
        )
        fake_pattern = SimpleNamespace(
            ExportPatternJSON=lambda _p: False,
        )
        # Also test 2026.1 deprecation detection when ExportPatternCPX is present
        fake_export_2026 = SimpleNamespace(
            ExportZPrjW=export_zprj_w,
        )

        host = HostModules(modules={"export_api": fake_export, "pattern_api": fake_pattern})
        out = host.call_path_api("export_api", "ExportZPrj", str(tmp_path / "chk.zprj"))
        assert out.endswith("chk.zprj")
        if os.name == "nt":
            assert len(calls) == 1
            assert calls[0][0] == "ExportZPrjW"
            assert calls[0][2] is False

        host_2026 = HostModules(
            modules={
                "export_api": fake_export_2026,
                "import_api": SimpleNamespace(ImportZprj=lambda _p: True),
                "pattern_api": SimpleNamespace(
                    ExportPatternCPX=lambda _p: True,
                    ImportPatternCPX=lambda _p: True,
                    ExportPatternJSON=lambda _p: False,
                    ImportPatternJSON=lambda _p: False,
                ),
            }
        )
        matrix = probe_capabilities(host_2026)
        assert matrix.capabilities["pattern_cpx_2026"]["tier"] == TIER_RUNTIME_VISIBLE
        assert matrix.capabilities["pattern_json_2025"]["tier"] == TIER_UNAVAILABLE

    def test_operation_dedup_conflict_and_stop_sim_beacon(self, tmp_path: Path) -> None:
        mgr = OperationManager(instance_gen=1, runtime_dir=tmp_path)
        rec1, dup1 = mgr.register_or_get("op_1", "sim.drape", {"steps": 100})
        assert dup1 is False
        rec2, dup2 = mgr.register_or_get("op_1", "sim.drape", {"steps": 100})
        assert dup2 is True
        assert rec2 is rec1

        with pytest.raises(OperationConflictError):
            mgr.register_or_get("op_1", "sim.drape", {"steps": 200})

        def _step(r: OperationRecord) -> bool:
            r.completed_steps += 20
            return r.completed_steps < r.total_steps

        rec1.total_steps = 100
        mgr.enqueue_chunked_job(
            ChunkedJob(
                record=rec1,
                step_fn=_step,
                finalize_fn=lambda r: {"done_steps": r.completed_steps, "final_status": r.status},
            )
        )
        mgr.tick_active_job()
        assert rec1.completed_steps == 20
        assert rec1.status == "running"

        # Drop STOP_SIM local emergency beacon
        (tmp_path / "STOP_SIM").write_text("stop", encoding="utf-8")
        mgr.tick_active_job()
        assert rec1.status == "cancelled"
        assert rec1.cancel_reason == "local_stop_beacon"
        assert not (tmp_path / "STOP_SIM").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 SetTimer test applies to Windows only")
def test_win32_timer_pump_fires_on_same_thread_and_retires_generations_safely() -> None:
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    pm_remove = 0x0001

    class MSG(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("message", wintypes.UINT),
            ("wParam", ctypes.c_size_t),
            ("lParam", ctypes.c_ssize_t),
            ("time", wintypes.DWORD),
            ("pt", wintypes.POINT),
        ]

    ticks_gen1: list[int] = []
    pump1 = Win32MainThreadTimerPump(
        lambda: ticks_gen1.append(get_current_os_thread_id()),
        interval_ms=15,
        require_gui_window=False,
    )
    pump1.start()
    try:
        msg = MSG()
        deadline = time.perf_counter() + 0.35
        while time.perf_counter() < deadline and len(ticks_gen1) < 3:
            while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, pm_remove):
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
            time.sleep(0.01)

        assert len(ticks_gen1) >= 2
        assert all(tid == get_current_os_thread_id() for tid in ticks_gen1)
        diag1 = pump1.diagnostics()
        assert diag1["callback_thread_id"] == diag1["script_thread_id"]

        # Hot-reload a second generation; pump1 must stop and retire cleanly without crashing
        ticks_gen2: list[int] = []
        pump2 = Win32MainThreadTimerPump(
            lambda: ticks_gen2.append(get_current_os_thread_id()),
            interval_ms=15,
            require_gui_window=False,
        )
        pump2.start()
        try:
            count_after_stop1 = len(ticks_gen1)
            deadline2 = time.perf_counter() + 0.25
            while time.perf_counter() < deadline2 and len(ticks_gen2) < 2:
                while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, pm_remove):
                    user32.TranslateMessage(ctypes.byref(msg))
                    user32.DispatchMessageW(ctypes.byref(msg))
                time.sleep(0.01)
            assert len(ticks_gen2) >= 2
            assert len(ticks_gen1) == count_after_stop1
            assert pump2.diagnostics()["retired_generations"] >= 1
        finally:
            stop2 = pump2.stop()
            assert stop2["kill_timer_ok"] is True
    finally:
        pump1.stop()


@pytest.mark.parametrize("vertex", [(True, 0), ("invalid", 3), (2, 5, 2.1), (0, 0, False)])
def test_invalid_vertices_never_silently_coerce(vertex):
    with pytest.raises(GeometryValidationError):
        validate_and_normalize_pattern([vertex, (10, 0), (0, 10)])


def test_blueprint_does_not_invent_edge_mapping_or_seam_membership():
    from md_mcp_server.vision import build_patterns_from_host_2d

    piece = {
        "summary": {"line_lengths_mm": [10, 10, 10], "seamline_groups": [1]},
        "pattern_information": {"points": [[0, 0], [10, 0], [10, 10], [0, 10]]},
    }
    patterns, source = build_patterns_from_host_2d({"patterns_readback": [piece]})
    assert source == "schematic_summary"
    assert patterns[0].has_seam_groups
    assert not any(edge.has_seam for edge in patterns[0].edges)


def test_runtime_location_respects_custom_policy(tmp_path):
    from md_mcp_server.config import ServerConfig

    root = tmp_path / "private"
    policy = SecurityPolicy(private_runtime_dir=root)
    policy.save(tmp_path / "policy.json")
    cfg = ServerConfig(state_dir=tmp_path)
    assert cfg.runtime_dir("instance") == policy.ensure_runtime_dir("instance")
    with pytest.raises(ValueError):
        cfg.runtime_dir("../other")


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 timer")
def test_retired_trampoline_does_not_retain_server():
    import gc
    import weakref

    pump = Win32MainThreadTimerPump(lambda: None, require_gui_window=False)
    pump.start()
    ref = weakref.ref(pump)
    callback = pump._cb_ref
    timer_id = pump.timer_id
    pump.stop()
    del pump
    gc.collect()
    assert ref() is None
    callback(None, 0x113, timer_id, 0)


def test_registration_failure_rolls_back_listener_and_token(tmp_path, monkeypatch):
    from md_bridge.framing_server import NonBlockingFramingServer

    dispatcher = SimpleNamespace(
        instance_id="test", instance_gen=1, capabilities=SimpleNamespace(host_version="2025.1")
    )
    server = NonBlockingFramingServer(dispatcher, state_dir=tmp_path, port=0)
    original = os.replace

    def fail_metadata(src, dst):
        if Path(dst).suffix == ".json":
            raise OSError("simulated registry failure")
        original(src, dst)

    monkeypatch.setattr(os, "replace", fail_metadata)
    with pytest.raises(OSError, match="registry failure"):
        server.start()
    assert not server.running and server._listen_sock is None
    assert not list(server.instances_dir.iterdir())


def test_cancel_dispatch_precedes_job_step_and_slow_client_does_not_block(tmp_path):
    import json
    import socket
    import struct

    from md_bridge.framing_server import NonBlockingFramingServer, _ClientConn

    jobs = OperationManager(1, tmp_path)
    rec, _ = jobs.register_or_get("active", "sim.drape", {})
    steps = []
    jobs.enqueue_chunked_job(ChunkedJob(rec, lambda r: steps.append(1) or True, lambda r: {}))
    dispatcher = SimpleNamespace(
        operations=jobs,
        is_mutating=lambda method: True,
        dispatch=lambda method, params: jobs.request_cancel("active"),
    )
    server = NonBlockingFramingServer(dispatcher, state_dir=tmp_path)
    server.running = True
    left, right = socket.socketpair()
    with left, right:
        left.setblocking(False)
        active = _ClientConn(left, "local", authenticated=True)
        slow = _ClientConn(
            SimpleNamespace(send=lambda data: 1, close=lambda: None),
            "slow",
            authenticated=True,
            closing_after_send=True,
            send_buf=bytearray(b"wait"),
        )
        server._clients = [active, slow]
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "operation.cancel"}).encode()
        active.recv_buf.extend(struct.pack(">I", len(body)) + body)
        server.tick()
        assert rec.status == "cancelled" and not steps
        assert slow.send_buf == b"ait"
        server.stop()


def test_string_false_never_enables_privileged_policy_flags():
    policy = SecurityPolicy.from_dict(
        {"allow_overwrite_exports": "false", "enable_unsafe_execute_python": "false"}
    )
    assert not policy.allow_overwrite_exports and not policy.enable_unsafe_execute_python


def test_permission_failure_removes_published_token(tmp_path, monkeypatch):
    from md_bridge import framing_server

    def fail_token_acl(path):
        if path.suffix == ".token":
            raise PolicyViolationError("denied")

    monkeypatch.setattr(framing_server, "restrict_path_to_current_user", fail_token_acl)
    server = framing_server.NonBlockingFramingServer(
        SimpleNamespace(instance_id="private"), state_dir=tmp_path, port=0
    )
    with pytest.raises(PolicyViolationError):
        server.start()
    assert not server.running
    assert not list(server.instances_dir.iterdir())


def test_md_2025_shape_info_preserves_polyline_and_line_order():
    from md_mcp_server.vision import build_patterns_from_host_2d

    chains = [[(0, 0), (4, -1), (10, 0)], [(10, 0), (0, 10)], [(0, 10), (0, 0)]]
    lines = [{"PointList": [{"Position": {"x": x, "y": y}} for x, y in chain]} for chain in chains]
    data = {
        "patterns_readback": [{"summary": {"name": "A", "line_lengths_mm": [11, 15, 10]}}],
        "export_pattern_json": {"PatternList": [{"Name": "A", "ShapeInfo": {"LineList": lines}}]},
    }
    pieces, source = build_patterns_from_host_2d(data)
    assert source == "host_readback"
    assert len(pieces[0].edges) == 3
    assert pieces[0].edges[0].midpoints == [(4, -1)]
    assert pieces[0].edges[1].start == (10, 0)
    lines[-1]["PointList"][-1]["Position"]["y"] = 2
    assert build_patterns_from_host_2d(data)[1] == "schematic_summary"


@pytest.mark.parametrize(
    ("thickness", "weight", "expected"),
    [
        ("0.01 mm", "300 g/m2", (0.01, 300)),
        ("0,25 mm", "188 g/m²", (0.25, 188)),
        ("NONE", "300 kg/m3", (None, None)),
        (None, "300", (None, None)),
    ],
)
def test_fabric_unit_readback(thickness, weight, expected):
    from md_mcp_server.tools.inspect_tools import _normalize_fabrics

    info = {"Thickness": thickness, "Weight": weight}
    fabric = {"host_details": {"GetFabricInformation": info}}
    _normalize_fabrics({"scene_fabrics": [fabric]})
    assert (fabric["thickness_mm"], fabric["weight_g_per_m2"]) == expected
    assert info == {"Thickness": thickness, "Weight": weight}
