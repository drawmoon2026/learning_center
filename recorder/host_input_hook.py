"""Host-side Win32 low-level mouse/keyboard hook with strict Wuying window filtering and dual coordinate mapping.

Safety invariants:
1. WH_MOUSE_LL / WH_KEYBOARD_LL callbacks NEVER do I/O, image work, or Win32 queries beyond reading the
   hook struct and pushing a tiny tuple to `queue.SimpleQueue` (< 0.1ms), then immediately calling `CallNextHookEx`.
2. Strictly discards all keyboard/mouse inputs outside the bound Wuying client HWND.
3. Never injects or suppresses inputs destined for the Wuying window (pure read-only observer).
"""
from __future__ import annotations

import ctypes
import logging
import math
import queue
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set, Tuple

from learning_center.schema import (
    DEFAULT_GAME_SIZE,
    DEFAULT_MOUSE_MOVE_MIN_DIST_PX,
    DEFAULT_MOUSE_MOVE_MIN_INTERVAL_MS,
)

logger = logging.getLogger("learning_center.hook")

ROI = Tuple[int, int, int, int]

# Win32 hook constants
WH_KEYBOARD_LL = 13
WH_MOUSE_LL = 14
WM_QUIT = 0x0012

WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105

WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_RBUTTONDOWN = 0x0204
WM_RBUTTONUP = 0x0205
WM_MBUTTONDOWN = 0x0207
WM_MBUTTONUP = 0x0208
WM_MOUSEWHEEL = 0x020A

GA_ROOT = 2

VK_NAMES: Dict[int, str] = {
    0x08: "backspace",
    0x09: "tab",
    0x0D: "enter",
    0x10: "shift",
    0x11: "ctrl",
    0x12: "alt",
    0x13: "pause",
    0x14: "capslock",
    0x1B: "esc",
    0x20: "space",
    0x21: "pageup",
    0x22: "pagedown",
    0x23: "end",
    0x24: "home",
    0x25: "left",
    0x26: "up",
    0x27: "right",
    0x28: "down",
    0x2C: "printscreen",
    0x2D: "insert",
    0x2E: "delete",
    0x5B: "meta",
    0x5C: "meta",
    0xA0: "shift",
    0xA1: "shift",
    0xA2: "ctrl",
    0xA3: "ctrl",
    0xA4: "alt",
    0xA5: "alt",
    0xBA: ";",
    0xBB: "=",
    0xBC: ",",
    0xBD: "-",
    0xBE: ".",
    0xBF: "/",
    0xC0: "`",
    0xDB: "[",
    0xDC: "\\",
    0xDD: "]",
    0xDE: "'",
}

MODIFIER_VKS: Dict[int, str] = {
    0x10: "shift",
    0xA0: "shift",
    0xA1: "shift",
    0x11: "ctrl",
    0xA2: "ctrl",
    0xA3: "ctrl",
    0x12: "alt",
    0xA4: "alt",
    0xA5: "alt",
    0x5B: "meta",
    0x5C: "meta",
}


def vk_to_name(vk: int) -> str:
    """Convert a Windows virtual-key code to a normalized canonical key name."""
    if vk in VK_NAMES:
        return VK_NAMES[vk]
    if 0x30 <= vk <= 0x39:  # 0-9
        return chr(vk)
    if 0x41 <= vk <= 0x5A:  # A-Z
        return chr(vk).lower()
    if 0x60 <= vk <= 0x69:  # Numpad 0-9
        return f"num{vk - 0x60}"
    if 0x70 <= vk <= 0x87:  # F1-F24
        return f"f{vk - 0x6F}"
    return f"vk_{vk:02x}"


def parse_hotkey_spec(spec: str) -> Tuple[frozenset[str], str]:
    """Parse e.g. 'ctrl+shift+f9' into `(frozenset({'ctrl', 'shift'}), 'f9')`."""
    parts = [p.strip().lower() for p in spec.split("+") if p.strip()]
    if not parts:
        raise ValueError(f"Empty hotkey spec: {spec!r}")
    mods = frozenset(p for p in parts[:-1])
    key = parts[-1]
    return mods, key


def map_wuying_to_game(
    wuying_xy: Tuple[int, int],
    game_roi: Optional[ROI],
    game_size: Tuple[int, int] = DEFAULT_GAME_SIZE,
) -> Tuple[Optional[Tuple[int, int]], bool]:
    """Map Wuying client pixel coordinates `(wx, wy)` into canonical `1024x768` game client coordinates.

    Returns `(game_xy, in_game)`. When `game_roi` is None, returns `(None, False)`.
    """
    if game_roi is None:
        return None, False
    rx, ry, rw, rh = game_roi
    if rw <= 0 or rh <= 0:
        return None, False
    wx, wy = int(wuying_xy[0]), int(wuying_xy[1])
    gw, gh = int(game_size[0]), int(game_size[1])

    if (rw, rh) == (gw, gh):
        gx = wx - rx
        gy = wy - ry
    else:
        gx = round((wx - rx) * gw / rw)
        gy = round((wy - ry) * gh / rh)

    in_game = (0 <= gx < gw) and (0 <= gy < gh)
    return (int(gx), int(gy)), in_game


@dataclass(frozen=True)
class WindowProbeResult:
    """Snapshot of target window geometry & focus state for filtering a raw host event."""
    target_visible: bool
    target_iconic: bool
    foreground_hwnd: int
    point_root_hwnd: Optional[int]
    client_size: Tuple[int, int]
    wuying_xy: Optional[Tuple[int, int]]


@dataclass(frozen=True)
class RawHookEvent:
    kind: str  # "mouse" | "key"
    msg: int
    mono_ns: int
    x: int = 0
    y: int = 0
    mouse_data: int = 0
    vk: int = 0


@dataclass(frozen=True)
class FilteredInputEvent:
    t_ms: int
    type: str
    wuying_xy: Optional[Tuple[int, int]] = None
    game_xy: Optional[Tuple[int, int]] = None
    in_game: Optional[bool] = None
    button: Optional[str] = None
    delta: Optional[int] = None
    vk: Optional[int] = None
    key: Optional[str] = None
    mods: Tuple[str, ...] = ()


class HostEventFilter:
    """Pure, deterministic event filter + coordinate mapper + move throttler + hotkey detector."""

    def __init__(
        self,
        *,
        target_hwnd: int,
        start_mono_ns: int,
        get_game_roi: Callable[[], Optional[ROI]],
        game_size: Tuple[int, int] = DEFAULT_GAME_SIZE,
        move_min_interval_ms: int = DEFAULT_MOUSE_MOVE_MIN_INTERVAL_MS,
        move_min_dist_px: int = DEFAULT_MOUSE_MOVE_MIN_DIST_PX,
        hotkeys: Optional[Dict[str, str]] = None,
    ):
        self.target_hwnd = int(target_hwnd)
        self.start_mono_ns = int(start_mono_ns)
        self._get_game_roi = get_game_roi
        self.game_size = game_size
        self.move_min_interval_ms = max(0, int(move_min_interval_ms))
        self.move_min_dist_px = max(0, int(move_min_dist_px))

        self.paused = False
        self.dropped_moves = 0

        self._pressed_vks: Set[int] = set()
        self._pressed_mods: Set[str] = set()
        self._pressed_buttons: Set[str] = set()
        self._last_move_t_ms: Optional[int] = None
        self._last_move_xy: Optional[Tuple[int, int]] = None

        raw_hotkeys = hotkeys or {
            "pause": "ctrl+shift+f9",
            "bookmark": "ctrl+shift+f8",
            "stop": "ctrl+shift+f10",
        }
        self._hotkeys: Dict[str, Tuple[frozenset[str], str]] = {
            name: parse_hotkey_spec(spec) for name, spec in raw_hotkeys.items()
        }

    def current_mods(self) -> Tuple[str, ...]:
        order = ("ctrl", "alt", "shift", "meta")
        return tuple(m for m in order if m in self._pressed_mods)

    def _to_t_ms(self, mono_ns: int) -> int:
        return max(0, (mono_ns - self.start_mono_ns) // 1_000_000)

    def _match_hotkey(self, key_name: str) -> Optional[str]:
        active = frozenset(self._pressed_mods)
        for action_name, (req_mods, req_key) in self._hotkeys.items():
            if key_name == req_key and active == req_mods:
                return action_name
        return None

    def process(
        self,
        raw: RawHookEvent,
        probe: WindowProbeResult,
    ) -> Tuple[Optional[FilteredInputEvent], Optional[str]]:
        """Process a raw host event with a window probe snapshot.

        Returns `(filtered_event, triggered_hotkey_name)`.
        """
        t_ms = self._to_t_ms(raw.mono_ns)

        if raw.kind == "key":
            return self._process_key(raw, probe, t_ms)
        if raw.kind == "mouse":
            return self._process_mouse(raw, probe, t_ms), None
        return None, None

    def _process_key(
        self,
        raw: RawHookEvent,
        probe: WindowProbeResult,
        t_ms: int,
    ) -> Tuple[Optional[FilteredInputEvent], Optional[str]]:
        is_down = raw.msg in (WM_KEYDOWN, WM_SYSKEYDOWN)
        is_up = raw.msg in (WM_KEYUP, WM_SYSKEYUP)
        if not (is_down or is_up):
            return None, None

        vk = int(raw.vk)
        key_name = vk_to_name(vk)
        mod_name = MODIFIER_VKS.get(vk)

        if is_down:
            already_held = vk in self._pressed_vks
            self._pressed_vks.add(vk)
            if mod_name:
                self._pressed_mods.add(mod_name)
            if already_held:
                return None, None

            # Control hotkeys work regardless of pause state or focus.
            triggered = self._match_hotkey(key_name)
            if triggered is not None:
                return None, triggered
        else:
            self._pressed_vks.discard(vk)
            if mod_name:
                # Clear modifier only if no other left/right VK for the same modifier remains held.
                still_held = any(MODIFIER_VKS.get(v) == mod_name for v in self._pressed_vks)
                if not still_held:
                    self._pressed_mods.discard(mod_name)

        if self.paused:
            return None, None
        if not probe.target_visible or probe.target_iconic:
            return None, None
        if probe.foreground_hwnd != self.target_hwnd:
            return None, None

        return (
            FilteredInputEvent(
                t_ms=t_ms,
                type="key_down" if is_down else "key_up",
                vk=vk,
                key=key_name,
                mods=self.current_mods(),
            ),
            None,
        )

    def _process_mouse(
        self,
        raw: RawHookEvent,
        probe: WindowProbeResult,
        t_ms: int,
    ) -> Optional[FilteredInputEvent]:
        if self.paused:
            return None
        if not probe.target_visible or probe.target_iconic:
            return None
        if probe.wuying_xy is None:
            return None

        wx, wy = probe.wuying_xy
        cw, ch = probe.client_size
        in_client = (0 <= wx < cw) and (0 <= wy < ch)

        msg = raw.msg
        is_up = msg in (WM_LBUTTONUP, WM_RBUTTONUP, WM_MBUTTONUP)

        # Ensure mouse belongs to target Wuying window and is not occluded by another app.
        owns_point = (probe.point_root_hwnd == self.target_hwnd)
        is_foreground = (probe.foreground_hwnd == self.target_hwnd)

        if is_up:
            button = {WM_LBUTTONUP: "left", WM_RBUTTONUP: "right", WM_MBUTTONUP: "middle"}[msg]
            was_held = button in self._pressed_buttons
            self._pressed_buttons.discard(button)
            if not was_held and not (in_client and owns_point):
                return None
        else:
            if not in_client:
                return None
            if not (owns_point or (is_foreground and probe.point_root_hwnd is None)):
                return None

        game_xy, in_game = map_wuying_to_game(
            (wx, wy), self._get_game_roi(), self.game_size
        )

        if msg == WM_MOUSEMOVE:
            if self._last_move_t_ms is not None and self._last_move_xy is not None:
                dt = t_ms - self._last_move_t_ms
                dist = math.hypot(wx - self._last_move_xy[0], wy - self._last_move_xy[1])
                if dt < self.move_min_interval_ms or dist < self.move_min_dist_px:
                    self.dropped_moves += 1
                    return None
            self._last_move_t_ms = t_ms
            self._last_move_xy = (wx, wy)
            return FilteredInputEvent(
                t_ms=t_ms,
                type="mouse_move",
                wuying_xy=(wx, wy),
                game_xy=game_xy,
                in_game=in_game,
                mods=self.current_mods(),
            )

        if msg in (WM_LBUTTONDOWN, WM_RBUTTONDOWN, WM_MBUTTONDOWN):
            button = {WM_LBUTTONDOWN: "left", WM_RBUTTONDOWN: "right", WM_MBUTTONDOWN: "middle"}[msg]
            self._pressed_buttons.add(button)
            self._last_move_t_ms = t_ms
            self._last_move_xy = (wx, wy)
            return FilteredInputEvent(
                t_ms=t_ms,
                type="mouse_down",
                wuying_xy=(wx, wy),
                game_xy=game_xy,
                in_game=in_game,
                button=button,
                mods=self.current_mods(),
            )

        if is_up:
            button = {WM_LBUTTONUP: "left", WM_RBUTTONUP: "right", WM_MBUTTONUP: "middle"}[msg]
            self._last_move_t_ms = t_ms
            self._last_move_xy = (wx, wy)
            return FilteredInputEvent(
                t_ms=t_ms,
                type="mouse_up",
                wuying_xy=(wx, wy),
                game_xy=game_xy,
                in_game=in_game,
                button=button,
                mods=self.current_mods(),
            )

        if msg == WM_MOUSEWHEEL:
            # High-order signed 16-bit word of mouseData is wheel delta (multiples of 120).
            signed = ctypes.c_short((raw.mouse_data >> 16) & 0xFFFF).value
            notches = round(signed / 120) if signed else 0
            if notches == 0 and signed != 0:
                notches = 1 if signed > 0 else -1
            return FilteredInputEvent(
                t_ms=t_ms,
                type="mouse_wheel",
                wuying_xy=(wx, wy),
                game_xy=game_xy,
                in_game=in_game,
                delta=notches,
                mods=self.current_mods(),
            )

        return None


# ---- Win32 ctypes structures for live host hooks ----

ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32
LRESULT = ctypes.c_int64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_int32


class MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("pt", wintypes.POINT),
        ("mouseData", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)


def probe_win32_window(target_hwnd: int, screen_xy: Optional[Tuple[int, int]] = None) -> WindowProbeResult:
    """Query Win32 focus, visibility, hit-test root HWND, and physical-pixel client coordinates."""
    import win32gui as gui
    from rdp_center.core.wuying import physical_pixels

    user32 = ctypes.windll.user32
    with physical_pixels():
        visible = bool(gui.IsWindow(target_hwnd) and gui.IsWindowVisible(target_hwnd))
        iconic = bool(gui.IsIconic(target_hwnd)) if visible else True
        fg = int(gui.GetForegroundWindow() or 0)
        cw, ch = (0, 0)
        wuying_xy = None
        point_root = None

        if visible and not iconic:
            try:
                _, _, cw, ch = gui.GetClientRect(target_hwnd)
            except Exception:
                cw, ch = (0, 0)

        if screen_xy is not None:
            sx, sy = int(screen_xy[0]), int(screen_xy[1])
            pt = wintypes.POINT(sx, sy)
            hit_hwnd = user32.WindowFromPoint(pt)
            if hit_hwnd:
                point_root = int(user32.GetAncestor(hit_hwnd, GA_ROOT) or hit_hwnd)
            if visible and not iconic:
                try:
                    wuying_xy = gui.ScreenToClient(target_hwnd, (sx, sy))
                except Exception:
                    wuying_xy = None

    return WindowProbeResult(
        target_visible=visible,
        target_iconic=iconic,
        foreground_hwnd=fg,
        point_root_hwnd=point_root,
        client_size=(int(cw), int(ch)),
        wuying_xy=wuying_xy,
    )


class Win32HostInputListener:
    """Live non-blocking Win32 WH_MOUSE_LL + WH_KEYBOARD_LL listener feeding a `HostEventFilter`."""

    def __init__(
        self,
        event_filter: HostEventFilter,
        *,
        on_event: Callable[[FilteredInputEvent], None],
        on_hotkey: Callable[[str, int], None],
    ):
        self.event_filter = event_filter
        self._on_event = on_event
        self._on_hotkey = on_hotkey

        self._raw_queue: queue.SimpleQueue[Optional[RawHookEvent]] = queue.SimpleQueue()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._hook_error: Optional[BaseException] = None
        self._hook_thread_id: Optional[int] = None
        self._hook_thread: Optional[threading.Thread] = None
        self._worker_thread: Optional[threading.Thread] = None

    def start(self, *, timeout_s: float = 3.0) -> None:
        self._worker_thread = threading.Thread(
            target=self._consume_loop, name="host-input-filter", daemon=True
        )
        self._hook_thread = threading.Thread(
            target=self._hook_pump, name="host-win32-hook", daemon=True
        )
        self._worker_thread.start()
        self._hook_thread.start()

        if not self._ready_event.wait(timeout=timeout_s):
            self.stop()
            raise RuntimeError("宿主机键鼠 Hook 启动超时")
        if self._hook_error is not None:
            err = self._hook_error
            self.stop()
            raise RuntimeError(f"宿主机键鼠 Hook 安装失败: {err}") from err

    def _hook_pump(self) -> None:
        from rdp_center.core.wuying import physical_pixels

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32

        user32.SetWindowsHookExW.argtypes = [
            ctypes.c_int,
            HOOKPROC,
            wintypes.HINSTANCE,
            wintypes.DWORD,
        ]
        user32.SetWindowsHookExW.restype = wintypes.HHOOK
        user32.CallNextHookEx.argtypes = [
            wintypes.HHOOK,
            ctypes.c_int,
            wintypes.WPARAM,
            wintypes.LPARAM,
        ]
        user32.CallNextHookEx.restype = LRESULT
        user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
        user32.UnhookWindowsHookEx.restype = wintypes.BOOL

        self._hook_thread_id = int(kernel32.GetCurrentThreadId())
        q = self._raw_queue

        @HOOKPROC
        def mouse_proc(n_code: int, w_param: int, l_param: int) -> int:
            if n_code >= 0 and l_param:
                info = ctypes.cast(l_param, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
                q.put_nowait(
                    RawHookEvent(
                        kind="mouse",
                        msg=int(w_param),
                        mono_ns=time.monotonic_ns(),
                        x=int(info.pt.x),
                        y=int(info.pt.y),
                        mouse_data=int(info.mouseData),
                    )
                )
            return int(user32.CallNextHookEx(None, n_code, w_param, l_param))

        @HOOKPROC
        def keyboard_proc(n_code: int, w_param: int, l_param: int) -> int:
            if n_code >= 0 and l_param:
                info = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                q.put_nowait(
                    RawHookEvent(
                        kind="key",
                        msg=int(w_param),
                        mono_ns=time.monotonic_ns(),
                        vk=int(info.vkCode),
                    )
                )
            return int(user32.CallNextHookEx(None, n_code, w_param, l_param))

        # Keep strong references to callbacks for lifetime of hooks.
        self._mouse_cb = mouse_proc
        self._kbd_cb = keyboard_proc

        mouse_hook = None
        kbd_hook = None
        try:
            with physical_pixels():
                mouse_hook = user32.SetWindowsHookExW(WH_MOUSE_LL, mouse_proc, None, 0)
                if not mouse_hook:
                    raise OSError(f"SetWindowsHookExW(WH_MOUSE_LL) failed, err={ctypes.get_last_error()}")
                kbd_hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, keyboard_proc, None, 0)
                if not kbd_hook:
                    raise OSError(f"SetWindowsHookExW(WH_KEYBOARD_LL) failed, err={ctypes.get_last_error()}")

                self._ready_event.set()
                msg = wintypes.MSG()
                while not self._stop_event.is_set():
                    res = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                    if res <= 0:
                        break
                    user32.TranslateMessage(ctypes.byref(msg))
                    user32.DispatchMessageW(ctypes.byref(msg))
        except BaseException as exc:
            self._hook_error = exc
            self._ready_event.set()
        finally:
            if mouse_hook:
                user32.UnhookWindowsHookEx(mouse_hook)
            if kbd_hook:
                user32.UnhookWindowsHookEx(kbd_hook)

    def _consume_loop(self) -> None:
        target_hwnd = self.event_filter.target_hwnd
        while True:
            raw = self._raw_queue.get()
            if raw is None:
                break
            screen_xy = (raw.x, raw.y) if raw.kind == "mouse" else None
            probe = probe_win32_window(target_hwnd, screen_xy)
            filtered, hotkey_name = self.event_filter.process(raw, probe)
            if hotkey_name is not None:
                try:
                    t_ms = max(0, (raw.mono_ns - self.event_filter.start_mono_ns) // 1_000_000)
                    self._on_hotkey(hotkey_name, t_ms)
                except Exception as exc:
                    logger.warning("on_hotkey callback failed: %s", exc)
            if filtered is not None:
                try:
                    self._on_event(filtered)
                except Exception as exc:
                    logger.warning("on_event callback failed: %s", exc)

    def stop(self) -> None:
        self._stop_event.set()
        if self._hook_thread_id is not None:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._hook_thread_id, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._hook_thread is not None and self._hook_thread.is_alive():
            self._hook_thread.join(timeout=2.0)
        self._raw_queue.put_nowait(None)
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
