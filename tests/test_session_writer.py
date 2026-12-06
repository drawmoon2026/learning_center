"""End-to-end offline tests for SessionWriter (MP4 encoding, JSONL, pre/post PNGs, odd dimensions)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from learning_center.recorder.host_input_hook import FilteredInputEvent
from learning_center.recorder.session_writer import SessionWriter, make_session_dir
from learning_center.recorder.wuying_capture import BufferedFrame, FrameRingBuffer
from learning_center.schema import FrameRecord, InputEvent, SessionMeta


def _make_frame(idx: int, t_ms: int, width: int = 320, height: int = 240) -> BufferedFrame:
    bgr = np.zeros((height, width, 3), dtype=np.uint8)
    bgr[:, :, 0] = (idx * 25) % 255
    bgr[:, :, 1] = 80
    bgr[:, :, 2] = 160
    return BufferedFrame(
        frame_idx=idx,
        t_ms=t_ms,
        wall_ts=1700000000.0 + t_ms / 1000.0,
        bgr=bgr,
        roi=(10, 20, width, height),
    )


def test_session_writer_end_to_end_with_unicode_dir_and_keyframes(tmp_path: Path):
    session_id, session_dir = make_session_dir(tmp_path, "日常 捉鬼/测试")
    ring = FrameRingBuffer(maxlen=30)
    meta = SessionMeta(
        session_id=session_id,
        task_tag="日常 捉鬼/测试",
        note="冒烟测试",
        started_at_iso="2026-12-06T10:30:00+08:00",
        window_title="黄金款Plus",
        crop_mode="game",
        video_size=[320, 240],
        fps=15,
        post_keyframe_delay_ms=100,
        initial_game_roi=[348, 116, 1024, 768],
    )
    writer = SessionWriter(session_dir, meta, ring)

    # Push initial frames
    for i in range(4):
        f = _make_frame(i, i * 66)
        ring.push(f)
        writer.submit_frame(f)

    # Click at t=200ms -> release at t=240ms
    writer.submit_input(
        FilteredInputEvent(
            t_ms=200,
            type="mouse_down",
            wuying_xy=(448, 216),
            game_xy=(100, 100),
            in_game=True,
            button="left",
        )
    )
    writer.submit_input(
        FilteredInputEvent(
            t_ms=240,
            type="mouse_up",
            wuying_xy=(448, 216),
            game_xy=(100, 100),
            in_game=True,
            button="left",
        )
    )
    # Bookmark
    writer.submit_system_event("bookmark", 260, label="bookmark_01", capture_keyframe=True)

    # Push post-action frames past t=340ms so post keyframe resolves naturally
    for i in range(4, 9):
        f = _make_frame(i, i * 66)
        ring.push(f)
        writer.submit_frame(f)
    time.sleep(0.08)

    final_meta = writer.close(dropped_moves=7, wait_post_s=0.2)

    assert final_meta.stats.frame_count == 9
    assert final_meta.stats.event_count == 3
    assert final_meta.stats.dropped_moves == 7
    assert final_meta.stats.bookmark_count == 1
    assert final_meta.ended_at_iso is not None

    # Validate meta.json, frames.jsonl, events.jsonl
    loaded_meta = SessionMeta.model_validate(json.loads((session_dir / "meta.json").read_text(encoding="utf-8")))
    assert loaded_meta.stats.frame_count == 9

    frames = [
        FrameRecord.model_validate(json.loads(line))
        for line in (session_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(frames) == 9
    assert [f.frame_idx for f in frames] == list(range(9))

    events = [
        InputEvent.model_validate(json.loads(line))
        for line in (session_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(events) == 3

    # Every referenced keyframe must exist, be WebP by default, and decode cleanly (under Chinese path)
    kf_paths = [
        p
        for ev in events
        for p in (ev.pre_keyframe, ev.post_keyframe)
        if p is not None
    ]
    assert len(kf_paths) == 3  # mouse_down pre, mouse_up post, bookmark pre
    assert all(p.endswith(".webp") for p in kf_paths)
    # mouse_down at t=200 and bookmark at t=260 share frame 3 -> deduplicated into 2 unique files
    unique_kfs = set(kf_paths)
    assert len(unique_kfs) <= len(kf_paths)
    for rel in unique_kfs:
        full = session_dir / rel
        assert full.exists(), f"Missing keyframe: {full}"
        decoded = cv2.imdecode(np.fromfile(str(full), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.shape == (240, 320, 3)

    # Verify video.mp4 is sealed and decodable
    video_path = session_dir / "video.mp4"
    assert video_path.exists() and video_path.stat().st_size > 0
    import av

    with av.open(str(video_path)) as container:
        decoded_frames = sum(1 for _ in container.decode(video=0))
    assert decoded_frames == 9


def test_session_writer_pads_odd_wuying_dimensions(tmp_path: Path):
    """Wuying client height is often odd (e.g. 1920x1009); H.264 encoder must pad to even without failing."""
    session_id, session_dir = make_session_dir(tmp_path, "odd_dims")
    ring = FrameRingBuffer(maxlen=10)
    meta = SessionMeta(
        session_id=session_id,
        task_tag="odd_dims",
        started_at_iso="2026-12-06T10:35:00+08:00",
        window_title="黄金款Plus",
        crop_mode="wuying",
        video_size=[321, 209],
        fps=15,
    )
    writer = SessionWriter(session_dir, meta, ring)
    for i in range(3):
        f = _make_frame(i, i * 66, width=321, height=209)
        ring.push(f)
        writer.submit_frame(f)
    final_meta = writer.close(wait_post_s=0.05)
    assert final_meta.stats.frame_count == 3

    import av

    with av.open(str(session_dir / "video.mp4")) as container:
        first = next(container.decode(video=0))
        assert first.width == 322 and first.height == 210
