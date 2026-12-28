"""Editable mesh placement and native settings on an authorized new copy."""

import hashlib
from typing import Annotated

import anyio
from mcp.types import ToolAnnotations
from pydantic import Field, StrictBool

from .._plugin.md_bridge.policy import PolicyViolationError, SecurityPolicy
from ..cad.fold_copy import StaleFoldPreview
from ..cad.native_copy import NativeEdit, inspect_native, prepare_native
from ..cad.native_seams import SeamProperties
from ..cad.panel_surface import Coord, measure_sections
from ..cad.surface_clearance import ClearanceSurface
from ..protocol import BridgeRPCError
from .common import OFFLINE, error_result, ok_result
from .spatial_tools import sample


def register_native_tools(mcp, client, config, knowledge=None):
    def policy():
        return SecurityPolicy.from_dict(
            config.read_policy(), policy_file=config.policy_file or config.state_dir / "policy.json"
        )

    async def invoke(fn, signals):
        try:
            result = await anyio.to_thread.run_sync(fn)
            if knowledge:
                result.update(knowledge.hints(signals=signals))
            return ok_result(result)
        except BridgeRPCError as exc:
            return error_result(exc)
        except StaleFoldPreview as exc:
            return error_result(BridgeRPCError("STALE_TARGET", str(exc)))
        except (PolicyViolationError, OSError) as exc:
            return error_result(BridgeRPCError("PERMISSION_DENIED", str(exc)))
        except (ValueError, OverflowError) as exc:
            return error_result(BridgeRPCError("INVALID_PARAMETERS", str(exc)))

    def verify(inst, revision):
        s = client.call("scene.get_summary", {}, instance_id=inst)
        if s["revision"] != revision:
            raise BridgeRPCError("STALE_TARGET", "Support changed. Measure again.")
        if s["avatar_count"] != 1:
            raise ValueError(
                "Isolate one visible avatar or use explicit placements without clearance."
            )

    @mcp.tool(
        name="md_measure_support_sections",
        description=(
            "Fit editable front/back wrap placement seeds to 2..32 increasing world Y sections of one upright avatar in mm, without markers. "
            "Use core=true to attempt to exclude separated limbs. Examine exclusions, depth and front_xz (+Z default). "
            "Use returned front and back as placement objects for md_prepare_native_copy. These enclose the sampled vertices only. "
            "For oblique limbs, accessories or non-body supports supply custom station frames directly."
        ),
    )
    async def measure(
        expected_revision: str,
        section_y_mm: list[Coord],
        band_mm: Annotated[float, Field(gt=0, le=500, strict=True)] = 16,
        front_xz: tuple[Coord, Coord] = (0, 1),
        padding_mm: Annotated[float, Field(ge=0, le=500, strict=True)] = 10,
        core: StrictBool = False,
        instance_id: str | None = None,
    ):
        def run():
            inst = client.resolve_instance(instance_id).instance_id
            verify(inst, expected_revision)
            points = sample(client, config, inst, expected_revision, "avatar")
            result = measure_sections(points, section_y_mm, band_mm, front_xz, padding_mm, core)
            verify(inst, expected_revision)
            return dict(revision=expected_revision, **result)

        return await invoke(run, ["native_placement"])

    @mcp.tool(
        name="md_inspect_native_project",
        annotations=OFFLINE,
        description=(
            "Read a saved authorized MD 2025.1.107 .zprj without opening it. Inspect named editable meshes, world and material bounds, "
            "pins, thickness, fold and elastic lines with zero-based indices, mesh mapping, native seam sides and flags. "
            "Line editability refers to md_prepare_native_copy. For whole-polyline angles, check the line reason for md_prepare_fold_copy guidance. "
            "Omit pattern_names for all fabric panels, use [] for seams alone or include_seams=false for panels alone. "
            "Use this before md_prepare_native_copy, and on a fresh save after reopening."
        ),
    )
    async def inspect(
        source_path: str, pattern_names: list[str] | None = None, include_seams: StrictBool = True
    ):
        return await invoke(
            lambda: inspect_native(policy(), source_path, pattern_names, include_seams),
            ["native_properties"],
        )

    @mcp.tool(
        name="md_prepare_native_copy",
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        ),
        description=(
            "Preview native 3D placement and/or physical edits for an unencrypted saved MD 2025.1.107 .zprj. Authorized absolute paths, fresh output only. "
            "First use md_inspect_native_project. edits contain pattern_name and placement and/or properties. "
            "kind=wrap uses stations from md_measure_support_sections or custom (t=0 bottom to 1 top, center_mm, radii_mm across/depth, sweep_deg over full material bounds). "
            "up and front orient each frame, +Y and +Z by default. Negative turn_deg folds turn_mm of bottom edge inward. "
            "For a mirrored lining set wrap.reverse_u=true with the same axes and smaller radii. Verify winding and gaps. "
            "kind=plane maps center_mm. kind=follow uses host name, center_uv_mm relative to host material bounds bottom center and signed offset_mm along the face. "
            "kind=local_offset moves an already placed panel by world delta_mm=[x,y,z] at center_uv_mm relative to its material bounds bottom center. "
            "radii_mm=[u,v] controls Gaussian falloff (37% on the ellipse). Use a nonzero shift no longer than the smaller radius. "
            "Nearby UV regions across cuts can move too. This changes the starting shape once, with no ongoing force. "
            "Optional per-placement clearance_mm samples the CURRENT single outward oriented avatar and requires expected_revision. Check that it matches the saved scene. "
            "properties.lines target one editable straight contour edge (scope=edge) or one open straight internal segment (scope=internal) by zero-based index. "
            "Set elastic_enabled, ratio 0.01..1, raw strength K or internal angle in degrees. "
            "For a single angle on a whole editable internal polyline use md_prepare_fold_copy with expected_line_count and expected_angle. Polyline elastic edits are unsupported. "
            "Seams use group index and optional expected_name, angle, bending_scale, turned. Review before/after, placement_crossings (listed cloth only) and any clearance shortfall, then repeat with dry_run=false and preview_id. "
            "Does not open or simulate. Open the new copy, inspect views and surface crossings before loading and after free drape."
        ),
    )
    async def prepare(
        source_path: str,
        output_path: str,
        edits: list[NativeEdit] | None = None,
        seams: list[SeamProperties] | None = None,
        expected_revision: str | None = None,
        instance_id: str | None = None,
        dry_run: StrictBool = True,
        preview_id: str | None = None,
    ):
        def run():
            inst = None

            def check():
                verify(inst, expected_revision)

            def capture():
                nonlocal inst
                if not expected_revision:
                    raise ValueError("Supply expected_revision for clearance_mm.")
                inst = client.resolve_instance(instance_id).instance_id
                check()

                def read(path):
                    surface = ClearanceSurface.from_obj(path)
                    with path.open("rb") as f:
                        digest = hashlib.file_digest(f, "sha256").hexdigest()
                    return surface, (inst, expected_revision, digest)

                return sample(client, config, inst, expected_revision, "avatar", read)

            return prepare_native(
                policy(),
                source_path,
                output_path,
                edits or [],
                seams or [],
                dry_run,
                preview_id,
                capture,
                check,
            )

        return await invoke(
            run,
            ["native_placement", "native_properties"]
            if any(e.placement for e in edits or [])
            else ["native_properties"],
        )
