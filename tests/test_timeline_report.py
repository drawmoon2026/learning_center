"""Offline tests for digest generation (`steps.jsonl` + self-contained `timeline.html`) and CLI."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from learning_center.postprocess.timeline_report import build_session_digest
from learning_center.recorder.cli import main as cli_main
from learning_center.recorder.host_input_hook import FilteredInputEvent
from learning_center.recorder.session_writer import SessionWriter, make_session_dir
from learning_center.recorder.wuying_capture import BufferedFrame, FrameRingBuffer
from learning_center.schema import SessionMeta, StepRecord


def test_digest_generates_steps_and_xss_safe_timeline_html(tmp_path: Path):
    session_id, session_dir = make_session_dir(tmp_path, "shanhe")
    ring = FrameRingBuffer(maxlen=10)
    meta = SessionMeta(
        session_id=session_id,
        task_tag="山河画境<script>alert(1)</script>",
        note="测试<b>转义</b>",
        started_at_iso="2026-12-06T10:40:00+08:00",
        window_title="黄金款Plus",
        crop_mode="game",
        video_size=[1024, 768],
        fps=15,
        post_keyframe_delay_ms=50,
    )
    writer = SessionWriter(session_dir, meta, ring)
    img = np.full((768, 1024, 3), 40, dtype=np.uint8)
    for i in range(4):
        f = BufferedFrame(frame_idx=i, t_ms=i * 66, wall_ts=1700000000.0 + i, bgr=img, roi=(0, 0, 1024, 768))
        ring.push(f)
        writer.submit_frame(f)

    writer.submit_input(
        FilteredInputEvent(
            t_ms=80, type="mouse_down", wuying_xy=(500, 350), game_xy=(500, 350), in_game=True, button="left"
        )
    )
    writer.submit_input(
        FilteredInputEvent(
            t_ms=120, type="mouse_up", wuying_xy=(500, 350), game_xy=(500, 350), in_game=True, button="left"
        )
    )
    writer.close(wait_post_s=0.1)

    steps_path, html_path = build_session_digest(session_dir)
    assert steps_path.exists()
    assert html_path.exists()

    steps = [
        StepRecord.model_validate(json.loads(line))
        for line in steps_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(steps) == 1
    assert steps[0].type == "click"
    assert steps[0].game_xy == [500, 350]

    html_text = html_path.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
    assert "keyframes/f_000001.webp" in html_text
    assert "keyframes/f_000003.webp" in html_text
    assert 'cx="500" cy="350"' in html_text
    assert 'id="page-size"' in html_text
    assert 'id="jump-step"' in html_text

    # CLI digest subcommand exits 0
    assert cli_main(["digest", str(session_dir)]) == 0
