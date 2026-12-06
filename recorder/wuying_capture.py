"""Host-side WGC capture for the Wuying Cloud desktop client window (`stream_viewer.exe`).

Read-only observer:
- Reuses `rdp_center.core.wuying` for window discovery, DPI physical-pixel context, and client crop.
- Reuses `rdp_center.core.window_calibrator.locate_anchor` to locate the 1024x768 game client ROI.
- Never sends input to Wuying and never requires `:8800` or `biz_center` to be running.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from learning_center.schema import (
    CropMode,
    DEFAULT_FPS,
    DEFAULT_GAME_SIZE,
    DEFAULT_RING_BUFFER_FRAMES,
)

logger = logging.getLogger("learning_center.capture")

ROI = Tuple[int, int, int, int]  # (x, y, w, h)
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANCHOR_TEMPLATE = REPO_ROOT / "rdp_center" / "config" / "anchors" / "mhxy_title_icon.png"
DEFAULT_MACHINES_YAML = REPO_ROOT / "rdp_center" / "config" / "machines.yaml"


@dataclass(frozen=True)
class BufferedFrame:
    frame_idx: int
    t_ms: int
    wall_ts: float
    bgr: np.ndarray
    roi: Optional[ROI]
    captured_t_ms: Optional[int] = None


class FrameRingBuffer:
    """Thread-safe bounded ring buffer of lossless BGR frames for pre/post keyframe extraction."""

    def __init__(self, maxlen: int = DEFAULT_RING_BUFFER_FRAMES):
        self._buf: Deque[BufferedFrame] = deque(maxlen=max(2, maxlen))
        self._lock = threading.Lock()

    def push(self, item: BufferedFrame) -> None:
        with self._lock:
            self._buf.append(item)

    def latest(self) -> Optional[BufferedFrame]:
        with self._lock:
            return self._buf[-1] if self._buf else None

    def nearest(self, target_t_ms: int) -> Optional[BufferedFrame]:
        with self._lock:
            if not self._buf:
                return None
            return min(self._buf, key=lambda f: abs(f.t_ms - target_t_ms))

    def at_or_before(self, target_t_ms: int) -> Optional[BufferedFrame]:
        with self._lock:
            if not self._buf:
                return None
            candidates = [f for f in self._buf if f.t_ms <= target_t_ms]
            if candidates:
                return candidates[-1]
            return self._buf[0]

    def nearest_at_or_after(self, target_t_ms: int, min_t_ms: int) -> Optional[BufferedFrame]:
        """Return frame nearest to `target_t_ms` whose timestamp is strictly >= `min_t_ms` (causal post-frame)."""
        with self._lock:
            if not self._buf:
                return None
            candidates = [f for f in self._buf if f.t_ms >= min_t_ms]
            if not candidates:
                return None
            return min(candidates, key=lambda f: abs(f.t_ms - target_t_ms))

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)


def load_fallback_roi_from_machines(
    window_title: str,
    machines_yaml: Path = DEFAULT_MACHINES_YAML,
) -> Optional[ROI]:
    """Read configured game ROI for a Wuying window from `rdp_center/config/machines.yaml` (read-only)."""
    if not machines_yaml.exists():
        return None
    try:
        data = yaml.safe_load(machines_yaml.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        logger.debug("Failed to parse machines.yaml: %s", exc)
        return None
    for machine in data.get("machines") or []:
        if machine.get("provider") != "wuying":
            continue
        if (machine.get("window_title") or "") != window_title:
            continue
        slots = machine.get("slots") or []
        if slots and len(slots[0].get("roi") or []) == 4:
            rx, ry, rw, rh = map(int, slots[0]["roi"])
            return (rx, ry, rw, rh)
    return None


def crop_bgr_with_padding(frame_bgr: np.ndarray, roi: ROI, target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Safely extract `roi=(x, y, w, h)` from `frame_bgr`, padding with black if partially out-of-bounds."""
    fh, fw = frame_bgr.shape[:2]
    rx, ry, rw, rh = roi
    if rw <= 0 or rh <= 0:
        raise ValueError(f"Invalid ROI dimensions: {roi}")

    if rx >= 0 and ry >= 0 and rx + rw <= fw and ry + rh <= fh:
        cropped = frame_bgr[ry : ry + rh, rx : rx + rw].copy()
    else:
        cropped = np.zeros((rh, rw, 3), dtype=frame_bgr.dtype)
        src_x0 = max(0, rx)
        src_y0 = max(0, ry)
        src_x1 = min(fw, rx + rw)
        src_y1 = min(fh, ry + rh)
        if src_x1 > src_x0 and src_y1 > src_y0:
            dst_x0 = src_x0 - rx
            dst_y0 = src_y0 - ry
            cropped[dst_y0 : dst_y0 + (src_y1 - src_y0), dst_x0 : dst_x0 + (src_x1 - src_x0)] = (
                frame_bgr[src_y0:src_y1, src_x0:src_x1]
            )

    if target_size is not None and (cropped.shape[1], cropped.shape[0]) != target_size:
        cropped = cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)
    return cropped


class GameRoiTracker:
    """Locates and tracks the 1024x768 MHXY game client area inside a Wuying client frame."""

    def __init__(
        self,
        *,
        template_path: Path = DEFAULT_ANCHOR_TEMPLATE,
        match_threshold: float = 0.78,
        client_offset: Tuple[int, int] = (0, 50),
        client_size: Tuple[int, int] = DEFAULT_GAME_SIZE,
        fallback_roi: Optional[ROI] = None,
        recheck_interval_s: float = 1.5,
        local_search_radius: int = 48,
        full_fallback_interval_s: float = 4.0,
    ):
        self.template_path = Path(template_path)
        self.match_threshold = float(match_threshold)
        self.client_offset = client_offset
        self.client_size = client_size
        self.recheck_interval_s = float(recheck_interval_s)
        self.local_search_radius = max(16, int(local_search_radius))
        self.full_fallback_interval_s = max(1.0, float(full_fallback_interval_s))
        self._lock = threading.Lock()
        self._roi: Optional[ROI] = fallback_roi
        self._confidence: Optional[float] = None
        self._last_anchor_xy: Optional[Tuple[int, int]] = None
        self._last_check_mono: float = 0.0
        self._last_full_search_mono: float = 0.0
        self._template_bgr: Optional[np.ndarray] = None
        self._template_loaded: bool = False

    @property
    def roi(self) -> Optional[ROI]:
        with self._lock:
            return self._roi

    @property
    def confidence(self) -> Optional[float]:
        with self._lock:
            return self._confidence

    def _load_template(self) -> Optional[np.ndarray]:
        if self._template_loaded:
            return self._template_bgr
        self._template_loaded = True
        if not self.template_path.exists():
            return None
        try:
            raw = np.fromfile(str(self.template_path), dtype=np.uint8)
            self._template_bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        except Exception:
            self._template_bgr = None
        return self._template_bgr

    def _match_region(
        self,
        frame_bgr: np.ndarray,
        template: np.ndarray,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
    ) -> Optional[Tuple[int, int, float]]:
        th, tw = template.shape[:2]
        if (x1 - x0) < tw or (y1 - y0) < th:
            return None
        patch = frame_bgr[y0:y1, x0:x1]
        res = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        conf = float(max_val)
        if conf < self.match_threshold:
            return None
        return (x0 + int(max_loc[0]), y0 + int(max_loc[1]), conf)

    def _commit_match(self, ax: int, ay: int, conf: float) -> ROI:
        cx = ax + int(self.client_offset[0])
        cy = ay + int(self.client_offset[1])
        cw, ch = int(self.client_size[0]), int(self.client_size[1])
        roi: ROI = (cx, cy, cw, ch)
        with self._lock:
            self._roi = roi
            self._confidence = conf
            self._last_anchor_xy = (ax, ay)
            self._last_check_mono = time.monotonic()
        return roi

    def locate(self, frame_bgr: np.ndarray, *, allow_full_search: bool = True) -> Tuple[Optional[ROI], Optional[float]]:
        """Locate game client ROI: tries fast ±local_search_radius patch first (<2ms), falls back to full frame."""
        template = self._load_template()
        if template is None:
            return self.roi, None

        fh, fw = frame_bgr.shape[:2]
        th, tw = template.shape[:2]
        if th > fh or tw > fw:
            return self.roi, None

        # 1) Ultra-fast local window check around previous anchor position (< 2ms)
        with self._lock:
            last_anchor = self._last_anchor_xy
        if last_anchor is not None:
            ax, ay = last_anchor
            r = self.local_search_radius
            x0 = max(0, ax - r)
            y0 = max(0, ay - r)
            x1 = min(fw, ax + tw + r)
            y1 = min(fh, ay + th + r)
            hit = self._match_region(frame_bgr, template, x0, y0, x1, y1)
            if hit is not None:
                roi = self._commit_match(hit[0], hit[1], hit[2])
                return roi, hit[2]

        if not allow_full_search:
            return self.roi, None

        # 2) Full-frame search via rdp_center's canonical locate_anchor
        from rdp_center.core.models import AnchorSpec
        from rdp_center.core.window_calibrator import locate_anchor

        self._last_full_search_mono = time.monotonic()
        spec = AnchorSpec(
            template_path=str(self.template_path),
            match_threshold=self.match_threshold,
            client_offset=self.client_offset,
            client_size=self.client_size,
        )
        try:
            match = locate_anchor(frame_bgr, spec, base_dir=REPO_ROOT)
        except Exception:
            return self.roi, None

        roi = self._commit_match(match.anchor_x, match.anchor_y, match.confidence)
        return roi, match.confidence

    def maybe_recheck(self, frame_bgr: np.ndarray) -> Optional[Tuple[Optional[ROI], ROI, float]]:
        """Periodically check whether the game window moved inside Wuying without stalling 15 FPS capture.

        Returns `(old_roi, new_roi, confidence)` if shifted by >= 2px, else `None`.
        """
        now = time.monotonic()
        if now - self._last_check_mono < self.recheck_interval_s:
            return None
        self._last_check_mono = now

        old_roi = self.roi
        allow_full = (now - self._last_full_search_mono) >= self.full_fallback_interval_s
        new_roi, conf = self.locate(frame_bgr, allow_full_search=allow_full)
        if new_roi is None or conf is None:
            return None
        if old_roi is None:
            return (None, new_roi, conf)
        dx = abs(new_roi[0] - old_roi[0])
        dy = abs(new_roi[1] - old_roi[1])
        if dx >= 2 or dy >= 2 or new_roi[2:] != old_roi[2:]:
            return (old_roi, new_roi, conf)
        return None


def list_wuying_windows() -> List[Dict[str, object]]:
    """List visible personal Wuying Cloud desktop client windows (`stream_viewer.exe`)."""
    import ctypes
    import psutil
    import win32con as win
    import win32gui as gui
    import win32process
    from rdp_center.core.wuying import physical_pixels

    pids = set()
    for proc in psutil.process_iter(["name", "exe"], ad_value=""):
        if (proc.info["name"] or "").lower() != "stream_viewer.exe":
            continue
        path = str(Path(proc.info["exe"] or "")).lower()
        if "wuying" in path or "无影" in path:
            pids.add(proc.pid)

    result: List[Dict[str, object]] = []
    if not pids:
        return result

    def visit(hwnd: int, _extra: object) -> bool:
        if not gui.IsWindowVisible(hwnd):
            return True
        pid = win32process.GetWindowThreadProcessId(hwnd)[1]
        if pid not in pids:
            return True
        title = gui.GetWindowText(hwnd)
        if title and not gui.GetWindow(hwnd, win.GW_OWNER):
            _, _, w, h = gui.GetClientRect(hwnd)
            result.append(
                dict(
                    title=title,
                    hwnd=hwnd,
                    pid=pid,
                    width=w,
                    height=h,
                    minimized=bool(gui.IsIconic(hwnd)),
                )
            )
        return True

    with physical_pixels():
        # Clear stale thread LastError left by psutil.process_iter before EnumWindows.
        ctypes.windll.kernel32.SetLastError(0)
        try:
            gui.EnumWindows(visit, None)
        except gui.error:
            pass
    return result


def resolve_wuying_window(title: str, *, restore: bool = False) -> Dict[str, object]:
    """Resolve a unique Wuying Cloud client window by exact title."""
    import ctypes
    import win32con as win
    import win32gui as gui

    matches = [w for w in list_wuying_windows() if w["title"] == title]
    if len(matches) != 1:
        raise ValueError("请打开对应的无影云桌面，并确保窗口名称唯一")
    window = matches[0]
    possible: List[int] = []

    def check_dup(hwnd: int, _extra: object) -> bool:
        if gui.IsWindowVisible(hwnd) and title.casefold() in gui.GetWindowText(hwnd).casefold():
            possible.append(hwnd)
        return True

    ctypes.windll.kernel32.SetLastError(0)
    try:
        gui.EnumWindows(check_dup, None)
    except gui.error:
        pass

    if possible and possible != [window["hwnd"]]:
        raise ValueError("当前窗口标题与其他窗口重复，无法唯一绑定")
    if window["minimized"]:
        if not restore:
            raise ValueError("无影窗口已最小化，请还原窗口")
        gui.ShowWindow(window["hwnd"], win.SW_SHOWNOACTIVATE)
    return window


class WuyingFrameCapture:
    """Captures Wuying client frames via Windows Graphics Capture (WGC) at a target FPS."""

    def __init__(
        self,
        window: Dict[str, object],
        *,
        crop_mode: CropMode = "game",
        fps: int = DEFAULT_FPS,
        roi_tracker: Optional[GameRoiTracker] = None,
        ring_buffer: Optional[FrameRingBuffer] = None,
        start_mono_ns: Optional[int] = None,
        on_frame: Optional[Callable[[BufferedFrame], None]] = None,
        on_roi_changed: Optional[Callable[[ROI, float, int], None]] = None,
        on_window_state: Optional[Callable[[bool, str, int], None]] = None,
    ):
        self.hwnd = int(window["hwnd"])
        self.pid = int(window["pid"])
        self.title = str(window["title"])
        self.crop_mode: CropMode = crop_mode
        self.fps = max(1, int(fps))
        self.roi_tracker = (
            roi_tracker
            if roi_tracker is not None
            else GameRoiTracker(fallback_roi=load_fallback_roi_from_machines(self.title))
        )
        self.ring_buffer = ring_buffer if ring_buffer is not None else FrameRingBuffer()
        self.start_mono_ns = start_mono_ns if start_mono_ns is not None else time.monotonic_ns()
        self._on_frame = on_frame
        self._on_roi_changed = on_roi_changed
        self._on_window_state = on_window_state

        self._capture = None
        self._lock = threading.Lock()
        self._closed = False
        self._paused = False
        self._window_available = True
        self._last_stamp = None
        self._latest_raw: Optional[np.ndarray] = None
        self._latest_raw_ts: float = 0.0
        self._latest_raw_t_ms: Optional[int] = None
        self._min_raw_copy_interval_s: float = min(0.04, 0.6 / float(self.fps))
        self._latest_client_size: Tuple[int, int] = (
            int(window.get("width") or 0),
            int(window.get("height") or 0),
        )
        self._video_size: Tuple[int, int] = (
            DEFAULT_GAME_SIZE if crop_mode == "game" else self._latest_client_size
        )
        self._frame_idx = 0
        self._sampler_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    @property
    def video_size(self) -> Tuple[int, int]:
        return self._video_size

    @property
    def client_size(self) -> Tuple[int, int]:
        with self._lock:
            return self._latest_client_size

    @property
    def frame_count(self) -> int:
        with self._lock:
            return self._frame_idx

    def t_ms(self) -> int:
        return max(0, (time.monotonic_ns() - self.start_mono_ns) // 1_000_000)

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)

    def same_window(self) -> bool:
        import win32gui as gui
        import win32process

        return (
            not self._closed
            and bool(gui.IsWindow(self.hwnd))
            and win32process.GetWindowThreadProcessId(self.hwnd)[1] == self.pid
            and gui.GetWindowText(self.hwnd) == self.title
        )

    def start(
        self,
        *,
        wait_timeout_s: float = 5.0,
        start_sampler: bool = True,
    ) -> Tuple[Tuple[int, int], Optional[ROI], Optional[float]]:
        """Start WGC capture, wait for the first clean frame, locate initial game ROI, then optionally start FPS sampler."""
        import win32gui as gui
        from windows_capture import WindowsCapture
        from rdp_center.core.wuying import client_crop

        cap = WindowsCapture(
            cursor_capture=False,
            draw_border=False,
            minimum_update_interval=0,
            window_name=self.title,
        )

        @cap.event
        def on_frame_arrived(frame, control):
            if self._stop_event.is_set():
                control.stop()
                return
            if not self.same_window() or gui.IsIconic(self.hwnd):
                with self._lock:
                    self._latest_raw = None
                return
            if self._last_stamp == frame.timespan:
                return
            now_mono = time.monotonic()
            # Throttle 60Hz WGC callback copies to ~25Hz (1.5x+ sampler FPS) to cut CPU & memory bandwidth ~60%.
            if self._latest_raw is not None and (now_mono - self._latest_raw_ts) < self._min_raw_copy_interval_s:
                return
            self._last_stamp = frame.timespan
            crop = client_crop(self.hwnd, frame.width, frame.height)
            if not crop:
                return
            x, y, w, h = crop
            arrived_t_ms = self.t_ms()
            image = frame.frame_buffer[y : y + h, x : x + w, :3].copy()
            with self._lock:
                self._latest_raw = image
                self._latest_raw_ts = now_mono
                self._latest_raw_t_ms = arrived_t_ms
                self._latest_client_size = (w, h)

        @cap.event
        def on_closed():
            self._closed = True

        self._capture = cap.start_free_threaded()

        deadline = time.monotonic() + wait_timeout_s
        first_frame: Optional[np.ndarray] = None
        while time.monotonic() < deadline:
            with self._lock:
                if self._latest_raw is not None:
                    first_frame = self._latest_raw.copy()
                    break
            time.sleep(0.03)

        if first_frame is None:
            self.stop()
            raise RuntimeError("等待无影客户端首帧超时，请确保窗口未最小化且正常显示")

        roi, conf = self.roi_tracker.locate(first_frame)
        if self.crop_mode == "game":
            if roi is None:
                self.stop()
                raise RuntimeError(
                    "未在无影窗口中识别到梦幻西游游戏锚点，也无预设 ROI；"
                    "请确认游戏窗口已打开，或改用 --crop wuying / --roi x,y,w,h"
                )
            self._video_size = (int(roi[2]), int(roi[3]))
        else:
            self._video_size = (first_frame.shape[1], first_frame.shape[0])

        if start_sampler:
            self.start_sampling()
        return self._video_size, roi, conf

    def start_sampling(self) -> None:
        """Start the fixed-FPS sampler thread (call after SessionWriter is wired so frame_idx starts at 0)."""
        if self._sampler_thread is not None and self._sampler_thread.is_alive():
            return
        self._sampler_thread = threading.Thread(
            target=self._sample_loop, name="wuying-fps-sampler", daemon=True
        )
        self._sampler_thread.start()

    def _emit_window_state(self, available: bool, reason: str) -> None:
        if available == self._window_available:
            return
        self._window_available = available
        if self._on_window_state is not None:
            try:
                self._on_window_state(available, reason, self.t_ms())
            except Exception as exc:
                logger.warning("on_window_state callback failed: %s", exc)

    def _sample_loop(self) -> None:
        import win32gui as gui

        interval = 1.0 / float(self.fps)
        next_tick = time.monotonic()

        while not self._stop_event.is_set():
            now = time.monotonic()
            sleep_s = next_tick - now
            if sleep_s > 0:
                self._stop_event.wait(min(sleep_s, 0.05))
                continue
            next_tick += interval
            if now - next_tick > interval * 2:
                next_tick = now + interval

            if self._paused:
                continue

            if not self.same_window():
                self._emit_window_state(False, "window_closed_or_changed")
                continue
            if gui.IsIconic(self.hwnd) or not gui.IsWindowVisible(self.hwnd):
                self._emit_window_state(False, "window_minimized_or_hidden")
                continue

            with self._lock:
                raw = self._latest_raw
                raw_ts = self._latest_raw_ts
                raw_t_ms = self._latest_raw_t_ms

            if raw is None or (time.monotonic() - raw_ts > 3.0):
                self._emit_window_state(False, "frame_stale")
                continue

            self._emit_window_state(True, "ok")

            changed = self.roi_tracker.maybe_recheck(raw)
            if changed is not None:
                _, new_roi, conf = changed
                if self._on_roi_changed is not None:
                    try:
                        self._on_roi_changed(new_roi, conf, self.t_ms())
                    except Exception as exc:
                        logger.warning("on_roi_changed callback failed: %s", exc)

            current_roi = self.roi_tracker.roi
            if self.crop_mode == "game" and current_roi is not None:
                out_bgr = crop_bgr_with_padding(raw, current_roi, self._video_size)
            else:
                if (raw.shape[1], raw.shape[0]) != self._video_size:
                    out_bgr = cv2.resize(raw, self._video_size, interpolation=cv2.INTER_AREA)
                else:
                    out_bgr = raw.copy()

            t_now_ms = self.t_ms()
            wall_ts = time.time()
            with self._lock:
                idx = self._frame_idx
                self._frame_idx += 1

            buffered = BufferedFrame(
                frame_idx=idx,
                t_ms=t_now_ms,
                wall_ts=wall_ts,
                bgr=out_bgr,
                roi=current_roi,
                captured_t_ms=raw_t_ms if raw_t_ms is not None else t_now_ms,
            )
            self.ring_buffer.push(buffered)
            if self._on_frame is not None:
                try:
                    self._on_frame(buffered)
                except Exception as exc:
                    logger.warning("on_frame callback failed: %s", exc)

    def stop(self) -> None:
        self._stop_event.set()
        if self._sampler_thread is not None and self._sampler_thread.is_alive():
            self._sampler_thread.join(timeout=2.0)
        self._closed = True
        if self._capture is not None:
            try:
                self._capture.stop()
            except Exception:
                pass
            self._capture = None
