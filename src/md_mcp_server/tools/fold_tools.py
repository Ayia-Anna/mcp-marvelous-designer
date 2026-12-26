"""Offline, preview-gated fold and seam edits on fresh project copies."""

import anyio
from mcp.types import ToolAnnotations
from pydantic import StrictBool, StrictInt

from .._plugin.md_bridge.policy import PolicyViolationError, SecurityPolicy
from ..cad.fold_copy import (
    FoldEdit,
    SeamEdit,
    StaleFoldPreview,
    inspect_internal_elastic,
    prepare_fold_copy,
    prepare_seam_copy,
)
from ..protocol import BridgeRPCError
from .common import OFFLINE, error_result, ok_result


def register_fold_tools(mcp, config):
    @mcp.tool(
        name="md_inspect_internal_elastic",
        annotations=OFFLINE,
        description=(
            "Read-only inspection of a saved, authorized MD 2025.1.107 .zprj without opening MD. "
            "Specify a unique pattern name and 1..64 distinct zero-based internal shape indices. "
            "Only single open straight segments are supported. Returns expected_line_count and "
            "lines with index, expected_enabled, expected_ratio (fraction of original length) "
            "and native strength. Pass the two expected fields to md_prepare_fold_copy's elastic "
            "object. Strength is informational only. No file is created."
        ),
    )
    async def inspect_elastic(source_path: str, pattern_name: str, indices: list[StrictInt]):
        return await run(inspect_internal_elastic, source_path, pattern_name, indices)

    @mcp.tool(
        name="md_prepare_fold_copy",
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        ),
        description=(
            "Experimental offline edit of internal fold angles or elastic in an unencrypted MD "
            "2025.1.107 project. Use absolute authorized .zprj paths. New copy only, never overwrite. "
            "For each uniquely named pattern supply the expected internal shape count and zero-based "
            "shape indices. Supply expected_angle and angle in integer degrees, elastic, or both. "
            "A polyline is one shape for angles. Elastic requires one open straight segment and "
            "elastic={expected_enabled, expected_ratio, enabled, ratio}. Both ratios are fractions "
            "0.01..1 of original length even when disabled. Existing strength is preserved. "
            "Preview, check the plan, then repeat with dry_run=false and preview_id. "
            "No live changes, seam edits or simulation. Verify with md_open_project and md_capture_views."
        ),
    )
    async def fold_copy(
        source_path: str,
        output_path: str,
        edits: list[FoldEdit],
        dry_run: StrictBool = True,
        preview_id: str | None = None,
    ):
        return await run(prepare_fold_copy, source_path, output_path, edits, dry_run, preview_id)

    @mcp.tool(
        name="md_prepare_seam_copy",
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        ),
        description=(
            "Experimental offline modification of Turned for named contour-to-contour seams in "
            "unencrypted MD 2025.1.107 projects. Supply absolute authorized .zprj paths and a new output. "
            "Use native_seams from md_capture_views on the saved project: expected_group_count is total. "
            "Each edit requires zero-based index, expected_name, expected_pair_count, expected_turned "
            "and new turned. Internal joins and differing symmetry mirrors are rejected. "
            "Preview first, then repeat with dry_run=false and preview_id. No live changes. Reopen "
            "the new copy, verify native_seams and test simulation."
        ),
    )
    async def seam_copy(
        source_path: str,
        output_path: str,
        expected_group_count: StrictInt,
        edits: list[SeamEdit],
        dry_run: StrictBool = True,
        preview_id: str | None = None,
    ):
        return await run(
            prepare_seam_copy,
            source_path,
            output_path,
            expected_group_count,
            edits,
            dry_run,
            preview_id,
        )

    async def run(prepare, *args):
        try:
            policy = SecurityPolicy.from_dict(
                config.read_policy(),
                policy_file=config.policy_file or config.state_dir / "policy.json",
            )
            result = await anyio.to_thread.run_sync(prepare, policy, *args)
            return ok_result(result)
        except StaleFoldPreview as exc:
            return error_result(BridgeRPCError("STALE_TARGET", str(exc)))
        except (PolicyViolationError, OSError) as exc:
            return error_result(BridgeRPCError("PERMISSION_DENIED", str(exc)))
        except ValueError as exc:
            return error_result(BridgeRPCError("INVALID_PARAMETERS", str(exc)))
