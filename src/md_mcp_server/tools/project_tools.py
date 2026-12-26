"""User-directed project and mesh file operations."""

from __future__ import annotations

from .._plugin.md_bridge.policy import PolicyViolationError, SecurityPolicy
from ..protocol import BridgeRPCError
from .common import ensure_operation_id, error_result, run_bridge_tool


def register_project_tools(mcp, client, config):
    def invoke(method, path, expected_revision, operation_id, instance_id):
        try:
            policy = SecurityPolicy.from_dict(
                config.read_policy(),
                policy_file=config.policy_file or config.state_dir / "policy.json",
            )
            path = str(policy.project_path(method, path, preflight=True))
        except (PolicyViolationError, OSError, ValueError, RuntimeError) as exc:
            return error_result(BridgeRPCError("PERMISSION_DENIED", str(exc)))
        op = ensure_operation_id(operation_id, method.replace(".", "_"))
        return run_bridge_tool(
            lambda: client.call(
                method,
                dict(path=path, expected_revision=expected_revision, operation_id=op),
                instance_id=instance_id,
                is_mutating=True,
                timeout_sec=max(config.default_timeout_sec, 120),
            )
        )

    @mcp.tool(
        name="md_save_project",
        description="Save As a new .zprj at an absolute path under writable_export_roots. "
        "Never overwrite files. Verify active document and revision after saving.",
    )
    def save(
        path: str,
        expected_revision: str,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ):
        return invoke("project.save", path, expected_revision, operation_id, instance_id)

    @mcp.tool(
        name="md_open_project",
        description="Replace the current scene with a private working copy of a trusted .zprj "
        "from authorized assets or exports. Checkpoints before replacing. Use md_save_project to keep edits.",
    )
    def load(
        path: str,
        expected_revision: str,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ):
        return invoke("project.open", path, expected_revision, operation_id, instance_id)

    @mcp.tool(
        name="md_export_garment",
        description="Export garment geometry without the avatar to a new .obj, .fbx or .usd file. "
        "Supply an absolute path under writable_export_roots. Never overwrite existing files.",
    )
    def export(
        path: str,
        expected_revision: str,
        operation_id: str | None = None,
        instance_id: str | None = None,
    ):
        return invoke("export.garment", path, expected_revision, operation_id, instance_id)
