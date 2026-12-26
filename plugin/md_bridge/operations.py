"""Operation idempotency registry and chunked asynchronous job scheduler."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

OPERATION_RETENTION_SEC = 1800.0  # 30 minutes
MAX_COMPLETED_OPERATIONS = 512


class OperationConflictError(ValueError):
    """Raised when the same operation_id is reused with different parameters."""


def canonical_params_digest(method: str, params: dict[str, Any]) -> str:
    filtered = {k: v for k, v in params.items() if k != "operation_id"}
    canonical = json.dumps(
        {"method": method, "params": filtered},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class OperationRecord:
    operation_id: str
    instance_gen: int
    method: str
    params_digest: str
    status: str = "queued"  # queued | running | succeeded | failed | cancelled
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    completed_steps: int = 0
    total_steps: int = 0
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    cancel_requested: bool = False
    cancel_reason: str | None = None

    def to_status_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "operation_id": self.operation_id,
            "instance_gen": self.instance_gen,
            "method": self.method,
            "status": self.status,
            "completed_steps": self.completed_steps,
            "total_steps": self.total_steps,
            "cancel_requested": self.cancel_requested,
            "updated_at": self.updated_at,
        }
        if self.cancel_reason:
            payload["cancel_reason"] = self.cancel_reason
        if self.result is not None:
            payload["result"] = self.result
        if self.error is not None:
            payload["error"] = self.error
        return payload


@dataclass
class ChunkedJob:
    record: OperationRecord
    step_fn: Callable[[OperationRecord], bool]
    finalize_fn: Callable[[OperationRecord], dict[str, Any]]


class OperationManager:
    """Manages operation deduplication, status queries, and chunked tick jobs."""

    def __init__(self, instance_gen: int, runtime_dir: Path) -> None:
        self.instance_gen = instance_gen
        self.runtime_dir = runtime_dir
        self.stop_beacon_path = runtime_dir / "STOP_SIM"
        self._records: dict[str, OperationRecord] = {}
        self._active_job: ChunkedJob | None = None

    @property
    def has_active_job(self) -> bool:
        return self._active_job is not None

    def active_operation_id(self) -> str | None:
        return self._active_job.record.operation_id if self._active_job else None

    def prune_expired(self) -> None:
        now = time.time()
        removable = [
            op_id
            for op_id, rec in self._records.items()
            if rec.status in ("succeeded", "failed", "cancelled")
            and (now - rec.updated_at > OPERATION_RETENTION_SEC)
        ]
        for op_id in removable:
            self._records.pop(op_id, None)

        if len(self._records) > MAX_COMPLETED_OPERATIONS:
            completed = sorted(
                (
                    rec
                    for rec in self._records.values()
                    if rec.status in ("succeeded", "failed", "cancelled")
                ),
                key=lambda r: r.updated_at,
            )
            excess = len(self._records) - MAX_COMPLETED_OPERATIONS
            for rec in completed[: max(0, excess)]:
                self._records.pop(rec.operation_id, None)

    def register_or_get(
        self,
        operation_id: str,
        method: str,
        params: dict[str, Any],
        *,
        total_steps: int = 1,
    ) -> tuple[OperationRecord, bool]:
        """Register a new operation or return existing `(record, is_duplicate)`."""
        self.prune_expired()
        digest = canonical_params_digest(method, params)
        existing = self._records.get(operation_id)
        if existing is not None:
            if existing.params_digest != digest:
                raise OperationConflictError(
                    f"operation_id '{operation_id}' was already used with different parameters."
                )
            return existing, True

        rec = OperationRecord(
            operation_id=operation_id,
            instance_gen=self.instance_gen,
            method=method,
            params_digest=digest,
            status="queued",
            total_steps=total_steps,
        )
        self._records[operation_id] = rec
        return rec, False

    def get_status(self, operation_id: str) -> dict[str, Any]:
        self.prune_expired()
        rec = self._records.get(operation_id)
        if rec is None:
            return {
                "operation_id": operation_id,
                "instance_gen": self.instance_gen,
                "status": "unknown",
            }
        return rec.to_status_dict()

    def request_cancel(
        self, operation_id: str | None = None, reason: str = "client_cancel"
    ) -> dict[str, Any]:
        target_id = operation_id or self.active_operation_id()
        if not target_id:
            return {"cancelled": False, "reason": "no_active_operation"}
        rec = self._records.get(target_id)
        if rec is None:
            return {"cancelled": False, "operation_id": target_id, "status": "unknown"}
        if rec.status in ("succeeded", "failed", "cancelled"):
            return {
                "cancelled": False,
                "operation_id": target_id,
                "status": rec.status,
                "reason": "already_terminal",
            }
        rec.cancel_requested = True
        rec.cancel_reason = reason
        rec.updated_at = time.time()
        return {
            "cancelled": True,
            "operation_id": target_id,
            "status": rec.status,
            "cancel_requested": True,
        }

    def enqueue_chunked_job(self, job: ChunkedJob) -> None:
        if self._active_job is not None:
            raise RuntimeError(
                f"Another async job '{self._active_job.record.operation_id}' is active."
            )
        # Clear any stale STOP_SIM beacon left before this job began
        self._consume_stop_beacon()
        job.record.status = "running"
        job.record.updated_at = time.time()
        self._active_job = job

    def _consume_stop_beacon(self) -> bool:
        try:
            if self.stop_beacon_path.exists():
                os.remove(self.stop_beacon_path)
                return True
        except OSError:
            return True
        return False

    def tick_active_job(self) -> None:
        """Advance the active chunked job by one slice on a main-thread tick."""
        job = self._active_job
        if job is None:
            return
        rec = job.record
        if self._consume_stop_beacon() and not rec.cancel_requested:
            rec.cancel_requested = True
            rec.cancel_reason = "local_stop_beacon"

        if rec.cancel_requested:
            rec.status = "cancelled"
        else:
            try:
                more = job.step_fn(rec)
                rec.updated_at = time.time()
                if more and rec.status == "running":
                    return
                if rec.status == "running":
                    rec.status = "succeeded"
            except Exception as exc:
                rec.status = "failed"
                rec.error = {"error_type": "JOB_EXECUTION_ERROR", "message": str(exc)}

        # Even a first-slice exception can follow an effective host write.
        try:
            rec.result = job.finalize_fn(rec)
        except Exception as exc:
            if rec.error is not None:
                rec.error["finalize_error"] = str(exc)
            else:
                rec.status = "failed"
                rec.error = {"error_type": "FINALIZE_ERROR", "message": str(exc)}
        finally:
            rec.updated_at = time.time()
            self._active_job = None
