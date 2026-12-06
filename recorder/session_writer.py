"""Async session writer: H.264 MP4 (PyAV) + frames.jsonl + events.jsonl + deduplicated WebP/PNG keyframes."""
from __future__ import annotations

import json
import logging
import queue
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from learning_center.recorder.host_input_hook import FilteredInputEvent
from learning_center.recorder.wuying_capture import BufferedFrame, FrameRingBuffer
from learning_center.schema import (
    DEFAULT_KEYFRAME_FORMAT,
    DEFAULT_KEYFRAME_QUALITY,
    DEFAULT_POST_KEYFRAME_DELAY_MS,
    FrameRecord,
    InputEvent,
    SessionMeta,
    SessionStats,
)

logger = logging.getLogger("learning_center.writer")

MODIFIER_NAMES = frozenset({"ctrl", "alt", "shift", "meta"})


def slugify_task(task_tag: str) -> str:
    """Create a filesystem-safe directory slug preserving Chinese characters and ASCII alphanumerics."""
    cleaned = re.sub(r'[<>:"/\\|?*\s]+', "_", (task_tag or "session").strip()).strip("_.")
    return (cleaned[:48] or "session")


def make_session_dir(base_dir: Path, task_tag: str, now: Optional[datetime] = None) -> Tuple[str, Path]:
    dt = now or datetime.now()
    ts = dt.strftime("%Y%m%d_%H%M%S")
    session_id = f"{ts}_{slugify_task(task_tag)}"
    session_dir = Path(base_dir) / session_id
    suffix = 1
    while session_dir.exists():
        session_id = f"{ts}_{slugify_task(task_tag)}_{suffix}"
        session_dir = Path(base_dir) / session_id
        suffix += 1
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "keyframes").mkdir(parents=True, exist_ok=True)
    return session_id, session_dir


def save_keyframe_unicode(
    path: Path,
    bgr: np.ndarray,
    *,
    fmt: str = DEFAULT_KEYFRAME_FORMAT,
    quality: int = DEFAULT_KEYFRAME_QUALITY,
) -> bool:
    """Encode BGR frame as WebP (default q=90) or lossless PNG and write via Unicode-safe Path.write_bytes."""
    ext = ".webp" if fmt == "webp" else ".png"
    params = (
        [cv2.IMWRITE_WEBP_QUALITY, max(1, min(100, int(quality)))]
        if ext == ".webp"
        else [cv2.IMWRITE_PNG_COMPRESSION, 1]
    )
    ok, encoded = cv2.imencode(ext, bgr, params)
    if not ok:
        return False
    path.write_bytes(encoded.tobytes())
    return True


def _pad_to_even(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    pad_b = h % 2
    pad_r = w % 2
    if pad_b == 0 and pad_r == 0:
        return bgr
    return cv2.copyMakeBorder(bgr, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))


class _VideoEncoder:
    """Encodes BGR frames to an MP4 container via PyAV (H.264), with OpenCV fallback."""

    def __init__(self, path: Path, width: int, height: int, fps: int):
        self.path = path
        self.width = int(width) + (int(width) % 2)
        self.height = int(height) + (int(height) % 2)
        self.fps = max(1, int(fps))
        self.codec = "h264"
        self._backend = "av"
        self._container = None
        self._stream = None
        self._cv_writer = None
        self._frame_num = 0
        self._open()

    def _open(self) -> None:
        try:
            import av

            container = av.open(str(self.path), mode="w", options={"movflags": "+faststart"})
            try:
                stream = container.add_stream("libx264", rate=self.fps)
                stream.options = {"crf": "19", "preset": "veryfast"}
                self.codec = "h264"
            except Exception:
                stream = container.add_stream("mpeg4", rate=self.fps)
                self.codec = "mpeg4"
            stream.width = self.width
            stream.height = self.height
            stream.pix_fmt = "yuv420p"
            self._container = container
            self._stream = stream
            self._backend = "av"
            return
        except Exception as exc:
            logger.warning("PyAV open failed (%s), falling back to OpenCV mp4v", exc)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self.path), fourcc, float(self.fps), (self.width, self.height))
        if not writer.isOpened():
            raise RuntimeError(f"无法打开视频写入器: {self.path}")
        self._cv_writer = writer
        self._backend = "cv2"
        self.codec = "mp4v"

    def write(self, bgr: np.ndarray) -> None:
        img = _pad_to_even(bgr)
        if (img.shape[1], img.shape[0]) != (self.width, self.height):
            img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA)

        if self._backend == "av":
            import av

            frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            frame.pts = self._frame_num
            self._frame_num += 1
            for packet in self._stream.encode(frame):
                self._container.mux(packet)
        else:
            self._cv_writer.write(img)
            self._frame_num += 1

    def close(self) -> None:
        if self._backend == "av" and self._container is not None:
            try:
                for packet in self._stream.encode(None):
                    self._container.mux(packet)
            finally:
                self._container.close()
                self._container = None
                self._stream = None
        elif self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


@dataclass
class _PendingEvent:
    record: InputEvent
    post_due_t_ms: Optional[int] = None


class SessionWriter:
    """Thread-safe asynchronous writer producing a complete learning_center session directory.

    Deduplicates keyframes by `frame_idx` (`keyframes/f_<frame_idx:06d>.<ext>`) so burst clicks
    and adjacent pre/post references sharing the same video frame reuse a single image file.
    """

    def __init__(
        self,
        session_dir: Path,
        meta: SessionMeta,
        ring_buffer: FrameRingBuffer,
        *,
        frame_queue_size: int = 60,
    ):
        self.session_dir = Path(session_dir)
        self.keyframes_dir = self.session_dir / "keyframes"
        self.keyframes_dir.mkdir(parents=True, exist_ok=True)
        self.meta = meta
        self.ring_buffer = ring_buffer

        self._kf_fmt = meta.keyframe_format or DEFAULT_KEYFRAME_FORMAT
        self._kf_quality = int(meta.keyframe_quality or DEFAULT_KEYFRAME_QUALITY)
        self._kf_ext = "webp" if self._kf_fmt == "webp" else "png"

        self._video_path = self.session_dir / "video.mp4"
        self._frames_path = self.session_dir / "frames.jsonl"
        self._events_path = self.session_dir / "events.jsonl"
        self._meta_path = self.session_dir / "meta.json"

        self._encoder = _VideoEncoder(
            self._video_path,
            width=int(meta.video_size[0]),
            height=int(meta.video_size[1]),
            fps=int(meta.fps),
        )
        self.meta.video_codec = self._encoder.codec

        self._frames_fp = self._frames_path.open("w", encoding="utf-8", buffering=1)
        self._events_fp = self._events_path.open("w", encoding="utf-8", buffering=1)

        self._frame_queue: queue.Queue[Optional[BufferedFrame]] = queue.Queue(maxsize=max(4, frame_queue_size))
        self._event_queue: queue.SimpleQueue[Optional[Tuple[str, Any]]] = queue.SimpleQueue()
        self._pending_events: Deque[_PendingEvent] = deque()
        self._saved_keyframes: Set[str] = set()

        self._seq_lock = threading.Lock()
        self._seq = 0
        self._last_frame_idx = -1
        self._last_t_ms = 0
        self._stats = SessionStats()
        self._closed = False
        self._stop_event = threading.Event()

        self._write_meta()

        self._frame_thread = threading.Thread(
            target=self._frame_worker, name="session-video-writer", daemon=True
        )
        self._event_thread = threading.Thread(
            target=self._event_worker, name="session-event-writer", daemon=True
        )
        self._frame_thread.start()
        self._event_thread.start()

    def _next_seq(self) -> int:
        with self._seq_lock:
            seq = self._seq
            self._seq += 1
            return seq

    def _frame_rel_path(self, frame_idx: int) -> str:
        return f"keyframes/f_{frame_idx:06d}.{self._kf_ext}"

    def _write_meta(self) -> None:
        self.meta.stats = self._stats
        self._meta_path.write_text(
            json.dumps(self.meta.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _save_frame_dedup(self, frame: Optional[BufferedFrame]) -> Optional[str]:
        if frame is None:
            return None
        rel = self._frame_rel_path(frame.frame_idx)
        if rel in self._saved_keyframes:
            return rel
        if save_keyframe_unicode(
            self.session_dir / rel, frame.bgr, fmt=self._kf_fmt, quality=self._kf_quality
        ):
            self._saved_keyframes.add(rel)
            self._stats.keyframe_count += 1
            return rel
        return None

    def submit_frame(self, frame: BufferedFrame) -> None:
        if self._closed:
            return
        self._last_frame_idx = frame.frame_idx
        self._last_t_ms = max(self._last_t_ms, frame.t_ms)
        try:
            self._frame_queue.put_nowait(frame)
        except queue.Full:
            self._stats.dropped_frames += 1

    def submit_input(self, ev: FilteredInputEvent) -> int:
        if self._closed:
            return -1
        seq = self._next_seq()
        frame_idx = self._last_frame_idx
        self._last_t_ms = max(self._last_t_ms, ev.t_ms)

        wants_pre = ev.type == "mouse_down" or (
            ev.type == "key_down" and (ev.key or "") not in MODIFIER_NAMES
        )
        wants_post = ev.type == "mouse_up" or (
            ev.type == "key_down" and (ev.key or "") not in MODIFIER_NAMES
        )

        pre_frame: Optional[BufferedFrame] = None
        if wants_pre:
            pre_frame = self.ring_buffer.at_or_before(ev.t_ms) or self.ring_buffer.latest()

        record = InputEvent(
            seq=seq,
            t_ms=ev.t_ms,
            frame_idx=frame_idx,
            type=ev.type,  # type: ignore[arg-type]
            wuying_xy=list(ev.wuying_xy) if ev.wuying_xy is not None else None,
            game_xy=list(ev.game_xy) if ev.game_xy is not None else None,
            in_game=ev.in_game,
            button=ev.button,
            delta=ev.delta,
            vk=ev.vk,
            key=ev.key,
            mods=list(ev.mods),
        )
        self._event_queue.put_nowait(("event", (record, pre_frame, wants_post)))
        return seq

    def submit_system_event(
        self,
        event_type: str,
        t_ms: int,
        *,
        label: Optional[str] = None,
        roi: Optional[Tuple[int, int, int, int]] = None,
        extra: Optional[Dict[str, Any]] = None,
        capture_keyframe: bool = False,
    ) -> int:
        if self._closed:
            return -1
        seq = self._next_seq()
        self._last_t_ms = max(self._last_t_ms, t_ms)
        pre_frame: Optional[BufferedFrame] = None
        if capture_keyframe:
            pre_frame = self.ring_buffer.at_or_before(t_ms) or self.ring_buffer.latest()

        record = InputEvent(
            seq=seq,
            t_ms=t_ms,
            frame_idx=self._last_frame_idx,
            type=event_type,  # type: ignore[arg-type]
            label=label,
            roi=list(roi) if roi is not None else None,
            extra=extra,
        )
        if event_type == "bookmark":
            self._stats.bookmark_count += 1
        self._event_queue.put_nowait(("event", (record, pre_frame, False)))
        return seq

    def _frame_worker(self) -> None:
        while True:
            item = self._frame_queue.get()
            if item is None:
                break
            try:
                self._encoder.write(item.bgr)
                rec = FrameRecord(
                    frame_idx=item.frame_idx,
                    t_ms=item.t_ms,
                    wall_ts=item.wall_ts,
                    captured_t_ms=item.captured_t_ms,
                    roi=list(item.roi) if item.roi is not None else None,
                )
                self._frames_fp.write(
                    json.dumps(rec.model_dump(exclude_none=True), ensure_ascii=False) + "\n"
                )
                self._stats.frame_count += 1
                self._event_queue.put_nowait(("tick", item.t_ms))
            except Exception as exc:
                logger.exception("Frame write failed: %s", exc)

    def _flush_ready_events(self, current_t_ms: int, *, force: bool = False) -> None:
        while self._pending_events:
            head = self._pending_events[0]
            if head.post_due_t_ms is not None and not force and current_t_ms < head.post_due_t_ms:
                break
            self._pending_events.popleft()
            rec = head.record
            if head.post_due_t_ms is not None:
                post_frame = self.ring_buffer.nearest_at_or_after(
                    head.post_due_t_ms, min_t_ms=rec.t_ms
                )
                post_rel = self._save_frame_dedup(post_frame)
                if post_rel is not None:
                    rec = rec.model_copy(update={"post_keyframe": post_rel})
            self._events_fp.write(
                json.dumps(rec.model_dump(exclude_none=True), ensure_ascii=False) + "\n"
            )
            self._stats.event_count += 1

    def _event_worker(self) -> None:
        delay_ms = int(self.meta.post_keyframe_delay_ms or DEFAULT_POST_KEYFRAME_DELAY_MS)
        while True:
            msg = self._event_queue.get()
            if msg is None:
                self._flush_ready_events(self._last_t_ms, force=True)
                break
            kind, payload = msg
            if kind == "tick":
                self._flush_ready_events(int(payload), force=False)
                continue
            if kind == "event":
                record, pre_frame, wants_post = payload
                try:
                    if pre_frame is not None:
                        pre_rel = self._save_frame_dedup(pre_frame)
                        if pre_rel is not None:
                            record = record.model_copy(update={"pre_keyframe": pre_rel})
                    due = (record.t_ms + delay_ms) if wants_post else None
                    self._pending_events.append(_PendingEvent(record=record, post_due_t_ms=due))
                    self._flush_ready_events(self._last_t_ms, force=False)
                except Exception as exc:
                    logger.exception("Event write failed: %s", exc)

    def close(self, *, dropped_moves: int = 0, wait_post_s: float = 0.6) -> SessionMeta:
        if self._closed:
            return self.meta

        # Allow briefly pending post-action frames to arrive before sealing.
        if self._pending_events and wait_post_s > 0:
            deadline = time.monotonic() + min(1.0, wait_post_s)
            while self._pending_events and time.monotonic() < deadline:
                time.sleep(0.03)

        self._closed = True
        self._stop_event.set()

        self._frame_queue.put(None)
        self._frame_thread.join(timeout=5.0)

        self._event_queue.put_nowait(None)
        self._event_thread.join(timeout=5.0)

        try:
            self._encoder.close()
        finally:
            try:
                self._frames_fp.flush()
                self._frames_fp.close()
            finally:
                self._events_fp.flush()
                self._events_fp.close()

        self._stats.dropped_moves = int(dropped_moves)
        self._stats.duration_ms = int(self._last_t_ms)
        self.meta.ended_at_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        self._write_meta()
        return self.meta
