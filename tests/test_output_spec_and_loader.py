"""Offline tests for OUTPUT_SPEC compliance, JSON Schema zero-drift, loader API, and path-traversal safety."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from learning_center.loader import (
    SCHEMAS_DIR,
    build_json_schemas,
    load_session,
    validate_session,
)
from learning_center.postprocess.timeline_report import build_session_digest
from learning_center.recorder.cli import main as cli_main
from learning_center.recorder.host_input_hook import FilteredInputEvent
from learning_center.recorder.session_writer import SessionWriter, make_session_dir
from learning_center.recorder.wuying_capture import BufferedFrame, FrameRingBuffer
from learning_center.schema import SessionMeta


def test_exported_json_schemas_match_pydantic_models_without_drift():
    expected = build_json_schemas()
    for filename, schema_obj in expected.items():
        path = SCHEMAS_DIR / filename
        assert path.is_file(), f"Missing exported schema: {path}"
        on_disk = json.loads(path.read_text(encoding="utf-8"))
        assert on_disk == schema_obj, (
            f"Schema drift detected in {filename}. Run: python -m learning_center.recorder.cli export-schema"
        )


def test_loader_validate_iter_samples_and_security(tmp_path: Path):
    session_id, session_dir = make_session_dir(tmp_path, "spec_check")
    ring = FrameRingBuffer(maxlen=10)
    meta = SessionMeta(
        session_id=session_id,
        task_tag="spec_check",
        started_at_iso="2026-12-06T10:50:00+08:00",
        window_title="黄金款Plus",
        crop_mode="game",
        video_size=[320, 240],
        fps=15,
        post_keyframe_delay_ms=50,
    )
    writer = SessionWriter(session_dir, meta, ring)
    img = np.full((240, 320, 3), 90, dtype=np.uint8)
    for i in range(4):
        f = BufferedFrame(
            frame_idx=i,
            t_ms=i * 66,
            wall_ts=1700000000.0 + i,
            bgr=img,
            roi=(0, 0, 320, 240),
            captured_t_ms=max(0, i * 66 - 5),
        )
        ring.push(f)
        writer.submit_frame(f)

    writer.submit_input(
        FilteredInputEvent(
            t_ms=80, type="mouse_down", wuying_xy=(120, 90), game_xy=(120, 90), in_game=True, button="left"
        )
    )
    writer.submit_input(
        FilteredInputEvent(
            t_ms=110, type="mouse_up", wuying_xy=(120, 90), game_xy=(120, 90), in_game=True, button="left"
        )
    )
    writer.close(wait_post_s=0.1)
    build_session_digest(session_dir)

    report = validate_session(session_dir)
    assert report.ok, f"Unexpected errors: {report.errors}"
    assert report.schema_version == 1
    assert report.frame_count == 4
    assert report.event_count == 2
    assert report.step_count == 1
    assert cli_main(["validate", str(session_dir)]) == 0

    bundle = load_session(session_dir, require_steps_file=True)
    assert bundle.frames[1].captured_t_ms == 61
    samples = list(bundle.iter_action_samples(include_types=("click",)))
    assert len(samples) == 1
    assert samples[0].pre_image is not None and samples[0].pre_image.is_file()
    assert samples[0].post_image is not None and samples[0].post_image.is_file()
    assert samples[0].pre_t_ms == 66
    assert samples[0].post_t_ms == 132
    assert samples[0].post_t_ms >= samples[0].step.t_end_ms

    # Path traversal blocked
    with pytest.raises(ValueError, match="escapes session directory"):
        bundle.resolve_asset("../outside.png")

    # Deleting a referenced keyframe must fail validation
    samples[0].pre_image.unlink()
    bad_report = validate_session(session_dir, check_video=False)
    assert not bad_report.ok
    assert any("引用的关键帧缺失" in err for err in bad_report.errors)
    assert cli_main(["validate", "--skip-video", str(session_dir)]) == 1

    # Backfill recovers the missing keyframe directly from video.mp4 and passes validation again
    assert cli_main(["backfill-keyframes", str(session_dir)]) == 0
    recovered = validate_session(session_dir)
    assert recovered.ok, f"Expected backfill to recover session, got: {recovered.errors}"

    # Migration to PNG and back to deduplicated WebP cleans up legacy files cleanly
    assert cli_main(["backfill-keyframes", "--format", "png", "--migrate-existing", str(session_dir)]) == 0
    png_files = list((session_dir / "keyframes").glob("*.png"))
    webp_files = list((session_dir / "keyframes").glob("*.webp"))
    assert len(png_files) >= 1 and len(webp_files) == 0
    assert validate_session(session_dir).ok

    assert cli_main(["backfill-keyframes", "--format", "webp", "--migrate-existing", str(session_dir)]) == 0
    assert len(list((session_dir / "keyframes").glob("*.png"))) == 0
    assert len(list((session_dir / "keyframes").glob("*.webp"))) >= 1
    assert validate_session(session_dir).ok
