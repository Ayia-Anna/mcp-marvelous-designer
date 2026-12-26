"""Non-blocking main-thread event pump using Win32 user32.SetTimer.

Safety guarantees enforced here:
1. Pointer-width `ctypes.c_size_t` (`UINT_PTR`) signatures for 64-bit Windows so
   timer IDs and handles are never 32-bit truncated.
2. GUI main-window thread affinity check (`GetWindowThreadProcessId` vs
   `GetCurrentThreadId`) before registering a resident timer.
3. Monotonic generation counter + append-only `_retired_callbacks` pool (cap 32)
   in `sys._md_mcp_runtime` so any queued `WM_TIMER` message dispatched after
   `KillTimer` hits a live no-op Python trampoline instead of freed memory.
4. Re-entrancy guard (`in_tick`) released unconditionally inside `try...finally`.
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
import weakref
from collections.abc import Callable
from typing import Any

MAX_RETIRED_GENERATIONS = 32
RUNTIME_SINGLETON_ATTR = "_md_mcp_runtime"


class TimerPumpError(RuntimeError):
    """Raised when the main-thread timer cannot be safely initialized."""


if os.name == "nt":
    from ctypes import wintypes

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    UINT_PTR = ctypes.c_size_t
    TIMERPROC = ctypes.WINFUNCTYPE(None, wintypes.HWND, wintypes.UINT, UINT_PTR, wintypes.DWORD)
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    _user32.SetTimer.argtypes = [wintypes.HWND, UINT_PTR, wintypes.UINT, TIMERPROC]
    _user32.SetTimer.restype = UINT_PTR

    _user32.KillTimer.argtypes = [wintypes.HWND, UINT_PTR]
    _user32.KillTimer.restype = wintypes.BOOL

    _user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
    _user32.EnumWindows.restype = wintypes.BOOL

    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.IsWindowVisible.restype = wintypes.BOOL

    _user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    _user32.GetWindow.restype = wintypes.HWND

    _user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _user32.GetWindowThreadProcessId.restype = wintypes.DWORD

    _kernel32.GetCurrentThreadId.argtypes = []
    _kernel32.GetCurrentThreadId.restype = wintypes.DWORD
else:
    UINT_PTR = ctypes.c_size_t
    TIMERPROC = None  # type: ignore[assignment]


def get_current_os_thread_id() -> int:
    if os.name == "nt":
        return int(_kernel32.GetCurrentThreadId())
    import threading

    return threading.get_native_id()


def find_process_gui_thread_ids(pid: int | None = None) -> list[int]:
    """Return OS thread IDs owning top-level visible windows for `pid` on Windows."""
    if os.name != "nt":
        return []
    target_pid = pid if pid is not None else os.getpid()
    gw_owner = 4
    tids: list[int] = []

    @WNDENUMPROC
    def _enum_cb(hwnd: int, _lparam: int) -> bool:
        if not _user32.IsWindowVisible(hwnd):
            return True
        if _user32.GetWindow(hwnd, gw_owner):
            return True
        win_pid = wintypes.DWORD(0)
        tid = int(_user32.GetWindowThreadProcessId(hwnd, ctypes.byref(win_pid)))
        if int(win_pid.value) == target_pid and tid and tid not in tids:
            tids.append(tid)
        return True

    _user32.EnumWindows(_enum_cb, 0)
    return tids


def get_or_init_runtime_slot() -> dict[str, Any]:
    slot = getattr(sys, RUNTIME_SINGLETON_ATTR, None)
    if not isinstance(slot, dict):
        slot = {
            "active_generation": 0,
            "active_timer_id": 0,
            "active_pump": None,
            "active_bridge": None,
            "retired_callbacks": [],
        }
        setattr(sys, RUNTIME_SINGLETON_ATTR, slot)
    return slot


class Win32MainThreadTimerPump:
    """Schedules periodic non-blocking ticks on the Windows GUI message loop."""

    def __init__(
        self,
        on_tick: Callable[[], None],
        *,
        interval_ms: int = 25,
        require_gui_window: bool = True,
    ) -> None:
        self._on_tick = on_tick
        self.interval_ms = max(10, min(500, int(interval_ms)))
        self.require_gui_window = require_gui_window

        self.generation: int = 0
        self.timer_id: int = 0
        self.in_tick: bool = False
        self.running: bool = False

        self.script_thread_id: int = get_current_os_thread_id()
        self.gui_thread_ids: list[int] = []
        self.callback_thread_id: int | None = None
        self.thread_affinity_verified: bool = False

        self.tick_count: int = 0
        self.reentry_skips: int = 0
        self.last_tick_at: float | None = None
        self.max_tick_duration_ms: float = 0.0
        self.last_error: str | None = None
        self._cb_ref: Any = None

    def start(self) -> None:
        if os.name != "nt":
            raise TimerPumpError("Win32MainThreadTimerPump is only supported on Windows.")

        slot = get_or_init_runtime_slot()
        retired: list[Any] = slot["retired_callbacks"]
        if len(retired) >= MAX_RETIRED_GENERATIONS:
            raise TimerPumpError(
                f"Hot-reload generation limit ({MAX_RETIRED_GENERATIONS}) reached; "
                "restart Marvelous Designer to clear retired Win32 timer trampolines safely."
            )

        # Tear down any previous generation cleanly first
        prev_pump: Win32MainThreadTimerPump | None = slot.get("active_pump")
        if prev_pump is not None:
            prev_pump.stop()

        self.callback_thread_id = None
        self.thread_affinity_verified = False
        self.script_thread_id = get_current_os_thread_id()
        self.gui_thread_ids = find_process_gui_thread_ids(os.getpid())
        if self.gui_thread_ids:
            if self.script_thread_id not in self.gui_thread_ids:
                raise TimerPumpError(
                    f"Thread mismatch: script is running on OS thread {self.script_thread_id}, "
                    f"but main GUI window belongs to {self.gui_thread_ids}. Refusing SetTimer."
                )
            self.thread_affinity_verified = True
        elif self.require_gui_window:
            raise TimerPumpError(
                "No visible top-level GUI window detected for current process; "
                "refusing resident SetTimer in headless/unknown loop."
            )

        next_gen = int(slot["active_generation"]) + 1
        slot["active_generation"] = next_gen
        self.generation = next_gen
        my_gen = next_gen

        # A retired Win32 trampoline must outlive queued messages, but must not
        # retain the stopped server, its host modules, buffers or credentials.
        owner = weakref.ref(self)

        @TIMERPROC
        def _timer_trampoline(_hwnd: int, _msg: int, _id_event: int, _dw_time: int) -> None:
            pump = owner()
            if pump is None or slot.get("active_generation") != my_gen or not pump.running:
                return
            if pump.in_tick:
                pump.reentry_skips += 1
                return
            pump.in_tick = True
            t0 = time.perf_counter()
            try:
                if pump.callback_thread_id is None:
                    pump.callback_thread_id = get_current_os_thread_id()
                    if pump.callback_thread_id != pump.script_thread_id:
                        pump.last_error = f"Callback thread {pump.callback_thread_id} != script thread {pump.script_thread_id}"
                        pump.stop()
                        return
                pump.tick_count += 1
                pump.last_tick_at = time.time()
                pump._on_tick()
            except Exception as exc:
                pump.last_error = f"{type(exc).__name__}: {exc}"
            finally:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if dt_ms > pump.max_tick_duration_ms:
                    pump.max_tick_duration_ms = dt_ms
                pump.in_tick = False

        self._cb_ref = _timer_trampoline
        self.running = True
        ctypes.set_last_error(0)
        timer_id = int(_user32.SetTimer(None, 0, self.interval_ms, self._cb_ref))
        if timer_id == 0:
            self.running = False
            err_code = ctypes.get_last_error()
            raise TimerPumpError(f"Win32 SetTimer failed (last_error={err_code}).")

        self.timer_id = timer_id
        slot["active_timer_id"] = timer_id
        slot["active_pump"] = self

    def stop(self) -> dict[str, Any]:
        slot = get_or_init_runtime_slot()
        was_running = self.running
        self.running = False

        # Invalidate this generation immediately so any queued WM_TIMER becomes a no-op
        if slot.get("active_generation") == self.generation:
            slot["active_generation"] = self.generation + 1

        kill_ok = True
        kill_last_error = 0
        if self.timer_id and os.name == "nt":
            ctypes.set_last_error(0)
            res = bool(_user32.KillTimer(None, self.timer_id))
            kill_ok = res
            if not res:
                kill_last_error = ctypes.get_last_error()
            self.timer_id = 0

        # Pin callback in retired pool so queued WM_TIMER never dereferences freed closure
        if self._cb_ref is not None:
            retired: list[Any] = slot["retired_callbacks"]
            if self._cb_ref not in retired:
                retired.append(self._cb_ref)

        if slot.get("active_pump") is self:
            slot["active_pump"] = None
            slot["active_timer_id"] = 0

        return {
            "was_running": was_running,
            "kill_timer_ok": kill_ok,
            "kill_last_error": kill_last_error,
            "retired_generations": len(slot["retired_callbacks"]),
        }

    def diagnostics(self) -> dict[str, Any]:
        slot = get_or_init_runtime_slot()
        return {
            "running": self.running,
            "generation": self.generation,
            "interval_ms": self.interval_ms,
            "timer_id_nonzero": bool(self.timer_id),
            "script_thread_id": self.script_thread_id,
            "gui_thread_ids": list(self.gui_thread_ids),
            "callback_thread_id": self.callback_thread_id,
            "thread_affinity_verified": self.thread_affinity_verified,
            "tick_count": self.tick_count,
            "reentry_skips": self.reentry_skips,
            "max_tick_duration_ms": round(self.max_tick_duration_ms, 3),
            "last_tick_at": self.last_tick_at,
            "last_error": self.last_error,
            "retired_generations": len(slot.get("retired_callbacks", [])),
        }
