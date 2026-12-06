"""Offline unit tests for PARSER_SPEC contract: JSON Schema zero-drift, pipeline cache, XSS, path safety, VLM fallback."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np

from learning_center.parser.pipeline import (
    load_parsed_session,
    parse_session,
    validate_parsed_session,
)
from learning_center.parser.report_renderer import render_parsed_report_html
from learning_center.parser.schema import (
    EpisodeRecord,
    PARSER_SCHEMAS_DIR,
    WorkflowReport,
    build_parser_json_schemas,
)
from learning_center.parser.state_extractor import FrameStateExtractor, OCRLine
from learning_center.parser.vlm_enricher import VLMEnrichment, apply_vlm_enrichment
from learning_center.postprocess.timeline_report import build_session_digest
from learning_center.recorder.cli import main as cli_main
from learning_center.recorder.host_input_hook import FilteredInputEvent
from learning_center.recorder.session_writer import SessionWriter, make_session_dir
from learning_center.recorder.wuying_capture import BufferedFrame, FrameRingBuffer
from learning_center.schema import SessionMeta
from learning_center.tests.test_parser_state_extractor import StubOCRBackend, _make_dialog_frame, _make_world_frame


def test_exported_parser_json_schemas_match_pydantic_models_without_drift():
    expected = build_parser_json_schemas()
    for filename, schema_obj in expected.items():
        path = PARSER_SCHEMAS_DIR / filename
        assert path.is_file(), f"Missing exported parser schema: {path}"
        on_disk = json.loads(path.read_text(encoding="utf-8"))
        assert on_disk == schema_obj, (
            f"Parser schema drift detected in {filename}. Run: python -m learning_center.recorder.cli export-schema"
        )


def _create_mini_session(tmp_path: Path) -> Path:
    sid, sdir = make_session_dir(tmp_path, "parser_e2e")
    ring = FrameRingBuffer(maxlen=16)
    meta = SessionMeta(
        session_id=sid,
        task_tag="parser_e2e",
        started_at_iso="2026-12-06T12:10:00+08:00",
        window_title="黄金款Plus",
        crop_mode="game",
        video_size=[1024, 768],
        fps=15,
        post_keyframe_delay_ms=60,
    )
    writer = SessionWriter(sdir, meta, ring)
    world = _make_world_frame()
    dialog = _make_dialog_frame()

    for i in range(6):
        img = dialog if i >= 2 else world
        bf = BufferedFrame(
            frame_idx=i,
            t_ms=i * 100,
            wall_ts=1700000000.0 + i,
            bgr=img,
            roi=(0, 0, 1024, 768),
            captured_t_ms=i * 100,
        )
        ring.push(bf)
        writer.submit_frame(bf)

    # Click in playfield to open dialog
    writer.submit_input(
        FilteredInputEvent(t_ms=120, type="mouse_down", wuying_xy=(450, 320), game_xy=(450, 320), in_game=True, button="left")
    )
    writer.submit_input(
        FilteredInputEvent(t_ms=170, type="mouse_up", wuying_xy=(450, 320), game_xy=(450, 320), in_game=True, button="left")
    )
    # Click yellow dialog option
    writer.submit_input(
        FilteredInputEvent(t_ms=320, type="mouse_down", wuying_xy=(230, 448), game_xy=(230, 448), in_game=True, button="left")
    )
    writer.submit_input(
        FilteredInputEvent(t_ms=360, type="mouse_up", wuying_xy=(230, 448), game_xy=(230, 448), in_game=True, button="left")
    )
    writer.close(wait_post_s=0.1)
    build_session_digest(sdir)
    return sdir


def test_parse_pipeline_cache_reuse_validation_and_xss_safety(tmp_path: Path):
    sdir = _create_mini_session(tmp_path)
    xss_payload = '<script>alert("xss")</script>'
    ocr = StubOCRBackend(
        {
            "coord": [OCRLine("建邺城[203,24]", 0.98, (2, 2, 110, 18))],
            "quest": [OCRLine(f"新手试炼", 0.95, (6, 5, 80, 16))],
            "dialog_speaker": [OCRLine(f"NPC{xss_payload}", 0.95, (10, 2, 90, 18))],
            "dialog_body": [OCRLine("主线任务", 0.96, (16, 68, 90, 20))],
        }
    )
    wf1 = parse_session(sdir, reuse_cache=False, probe_gaps=False, extractor=FrameStateExtractor(ocr=ocr))
    assert wf1.stats.total_steps == 2
    assert wf1.stats.ocr_calls > 0
    assert (sdir / "parsed" / "workflow.md").is_file()
    assert (sdir / "parsed" / "report.html").is_file()

    # Verify XSS is escaped in report.html
    html_text = (sdir / "parsed" / "report.html").read_text(encoding="utf-8")
    assert xss_payload not in html_text
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_text

    # Validate parsed artifacts via API & CLI
    vrep = validate_parsed_session(sdir)
    assert vrep.ok, f"Unexpected validation errors: {vrep.errors}"
    assert cli_main(["validate-parsed", str(sdir)]) == 0

    # Hot cache re-run should perform ZERO OCR calls
    ocr2 = StubOCRBackend({})
    wf2 = parse_session(sdir, reuse_cache=True, probe_gaps=False, extractor=FrameStateExtractor(ocr=ocr2))
    assert wf2.stats.ocr_calls == 0
    assert wf2.stats.cache_hits >= 1

    # Tampering with evidence_frames path traversal must fail validation
    ep_path = sdir / "parsed" / "episodes.jsonl"
    eps = [json.loads(line) for line in ep_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    eps[0]["evidence_frames"] = ["../outside_secret.png"]
    ep_path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in eps) + "\n", encoding="utf-8")
    bad_rep = validate_parsed_session(sdir)
    assert not bad_rep.ok
    assert any("路径穿越" in err for err in bad_rep.errors)


class _StubVLM:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.called = 0

    def enrich(self, episode: EpisodeRecord, images: List[Path]) -> Optional[VLMEnrichment]:
        self.called += 1
        if self.fail:
            raise RuntimeError("simulated API timeout")
        return VLMEnrichment(note=f"VLM说明:{episode.episode_id}", refined_title="精标标题")


def test_optional_vlm_enricher_caps_budget_and_degrades_gracefully(tmp_path: Path):
    sdir = _create_mini_session(tmp_path)
    from learning_center.loader import load_session

    bundle = load_session(sdir)
    sample_kf = bundle.steps[0].pre_keyframe or ""
    episodes = [
        EpisodeRecord(
            episode_id=f"ep_{i:03d}",
            kind="unknown_modal",
            title="未知弹窗",
            t_start_ms=i * 1000,
            t_end_ms=(i + 1) * 1000,
            duration_ms=1000,
            evidence_frames=[sample_kf],
            needs_vlm_review=True,
        )
        for i in range(5)
    ]

    # 1. Failing VLM never raises and preserves needs_vlm_review=True
    failing = _StubVLM(fail=True)
    assert apply_vlm_enrichment(bundle, episodes, failing, max_items=3) == 0
    assert all(ep.needs_vlm_review for ep in episodes)

    # 2. Working VLM respects max_items budget
    working = _StubVLM(fail=False)
    count = apply_vlm_enrichment(bundle, episodes, working, max_items=2)
    assert count == 2
    assert working.called == 2
    assert episodes[0].vlm_note == "VLM说明:ep_000" and not episodes[0].needs_vlm_review
    assert episodes[1].title == "精标标题" and not episodes[1].needs_vlm_review
    assert episodes[2].needs_vlm_review is True
