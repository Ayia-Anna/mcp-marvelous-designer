"""Offline material-space drape diagnostics."""

from typing import Annotated

import anyio
from pydantic import Field, StrictBool

from .._plugin.md_bridge.policy import PolicyViolationError, SecurityPolicy
from ..cad.panel_folds import SeamProbe, measure_panel_folds, measure_seam_folds
from ..cad.panel_surface import Coord
from ..protocol import BridgeRPCError
from .common import OFFLINE, error_result, ok_result


def register_panel_fold_tools(mcp, config, knowledge=None):
    async def invoke(fn, *args):
        try:
            policy = SecurityPolicy.from_dict(
                config.read_policy(),
                policy_file=config.policy_file or config.state_dir / "policy.json",
            )
            result = await anyio.to_thread.run_sync(fn, policy, *args)
            if knowledge:
                result.update(knowledge.hints(signals=["panel_folds"]))
            return ok_result(result)
        except (PolicyViolationError, OSError) as exc:
            return error_result(BridgeRPCError("PERMISSION_DENIED", str(exc)))
        except (ValueError, OverflowError) as exc:
            return error_result(BridgeRPCError("INVALID_PARAMETERS", str(exc)))

    @mcp.tool(
        name="md_measure_panel_folds",
        annotations=OFFLINE,
        description=(
            "Trace material lines on one named panel in a saved authorized .zprj. "
            "No avatar or live connection required. Use md_inspect_native_project for bounds. "
            "UV is mm relative to the material bounds bottom center, like follow placement. "
            "offsets_mm defaults to [0]. Supply 1..64 signed parallel offsets to the left of "
            "start to end (+V for a rightward probe). Each continuous run is separate. "
            "For a curved boundary, extend the end outside and set end_span_mm to measure "
            "that many mm inward from each run's end. Check truncated before comparing. "
            "Start with summary.tightest and summary.sharpest and their neighbors. "
            "Compare path_3d_mm with material_length_mm for stretch, chord_to_path for "
            "foldback, max_bend_deg for local creases. Match design intent and check views. "
            "For bends across a join use md_measure_seam_folds. "
            "These measurements alone cannot establish a defect or collision."
        ),
    )
    async def measure(
        source_path: str,
        pattern_name: Annotated[str, Field(min_length=1, max_length=256)],
        start_uv_mm: tuple[Coord, Coord],
        end_uv_mm: tuple[Coord, Coord],
        offsets_mm: Annotated[list[Coord], Field(min_length=1, max_length=64)] | None = None,
        end_span_mm: Annotated[float, Field(strict=True, gt=0, le=100000)] | None = None,
    ):
        return await invoke(
            measure_panel_folds,
            source_path,
            pattern_name,
            start_uv_mm,
            end_uv_mm,
            offsets_mm,
            end_span_mm,
        )

    @mcp.tool(
        name="md_measure_seam_folds",
        annotations=OFFLINE,
        description=(
            "Read a saved authorized .zprj and check a bend across two different panels. "
            "Use each panel's own material bounds bottom center as UV origin in mm. "
            "On each side provide a corresponding seam_uv_mm and a short transverse end_uv_mm "
            "inside that panel. Prefer comparable lengths. Inspect seam mapping and direction "
            "before setting confirmed_pair=true. Proximity alone cannot confirm correspondence. "
            "Reports seam_gap_mm and individual traces. Only complete confirmed probes with "
            "coincident starts return opening_deg (opposed directions 180), chord_to_path and "
            "combined lengths. Each side's projection.values compares the four equal material "
            "steps from the seam to the other side's tip-to-seam direction. Negative means a "
            "return along this reference. Compare neighboring pairs and depths, then inspect views."
        ),
    )
    async def seam(
        source_path: str, side_a: SeamProbe, side_b: SeamProbe, confirmed_pair: StrictBool = False
    ):
        return await invoke(measure_seam_folds, source_path, side_a, side_b, confirmed_pair)
