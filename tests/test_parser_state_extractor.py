"""Offline unit tests for L1 FrameStateExtractor: UI/occlusion detection, caching, and OCR normalization."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from learning_center.loader import load_session
from learning_center.parser.layout_profile import ROIS, normalize_scene_name
from learning_center.parser.state_extractor import (
    FrameStateExtractor,
    OCRLine,
    detect_visual_panels,
    extract_quest_entries,
    extract_session_frame_states,
    parse_coord_text,
)
from learning_center.recorder.host_input_hook import FilteredInputEvent
from learning_center.recorder.session_writer import SessionWriter, make_session_dir
from learning_center.recorder.wuying_capture import BufferedFrame, FrameRingBuffer
from learning_center.schema import SessionMeta


class StubOCRBackend:
    """Deterministic in-memory OCR stub keyed by cropped image dimensions."""

    def __init__(self, responses: Dict[str, List[OCRLine]]) -> None:
        self.responses = responses
        self.calls: List[str] = []

    def read_lines(self, img_bgr: np.ndarray, *, scale: float = 1.0, min_score: float = 0.45) -> List[OCRLine]:
        h, w = img_bgr.shape[:2]
        if w == 148 and h == 24:
            key = "coord"
        elif w == 118 and h == 28:
            key = "level"
        elif w == 150 and h == 28:
            key = "dialog_speaker"
        elif w <= 175 and h >= 200:
            key = "quest"
        elif w >= 600:
            key = "dialog_body"
        else:
            key = "dialog_options" if "dialog_options" in self.responses else "dialog_body"
        self.calls.append(key)
        return list(self.responses.get(key, []))


def _make_world_frame() -> np.ndarray:
    img = np.full((768, 1024, 3), (95, 130, 105), dtype=np.uint8)
    # Dark translucent quest tracker header
    img[104:132, 854:1022] = (20, 22, 20)
    # Green quest title pixels + yellow link pixels inside quest tracker body
    img[135:152, 862:960] = (30, 175, 40)
    img[160:176, 862:960] = (20, 195, 215)
    # HP / MP bars filled
    img[5:13, 970:1020] = (20, 30, 200)
    img[17:25, 970:1020] = (210, 40, 20)
    return img


def _make_dialog_frame() -> np.ndarray:
    img = _make_world_frame()
    # Dark slate-teal dialog panel
    img[362:582, 174:864] = (42, 38, 20)
    # Yellow option line inside dialog body
    img[438:458, 198:300] = (25, 195, 220)
    return img


def _make_char_panel_frame() -> np.ndarray:
    img = _make_world_frame()
    # Right-side purple-blue title bar + dark body covering quest_tracker
    img[148:174, 712:1018] = (110, 62, 55)
    img[174:558, 712:1018] = (65, 58, 48)
    return img


def _make_battle_frame() -> np.ndarray:
    # Darkened blue-shifted battlefield without quest tracker header
    img = np.full((768, 1024, 3), (88, 60, 42), dtype=np.uint8)
    img[118:383, 1010:1024] = (95, 110, 80)
    img[285:475, 898:952] = (35, 45, 52)
    return img


def test_scene_name_and_coord_parsing():
    assert normalize_scene_name("录台宫")[0] == "灵台宫"
    assert normalize_scene_name("建邢城")[0] == "建邺城"
    assert normalize_scene_name("建北城")[0] == "建邺城"

    loc = parse_coord_text("录台宫[45, 28]")
    assert loc is not None
    assert loc.scene == "灵台宫"
    assert loc.coords == [45, 28]
    assert loc.confidence >= 0.9


def test_visual_panel_and_occlusion_detection():
    mode, panels, occ = detect_visual_panels(_make_world_frame())
    assert mode == "world" and occ is None

    mode, panels, occ = detect_visual_panels(_make_dialog_frame())
    assert mode == "dialog" and "dialog" in panels

    mode, panels, occ = detect_visual_panels(_make_char_panel_frame())
    assert mode == "char_panel" and occ == "char_panel"

    mode, panels, occ = detect_visual_panels(_make_battle_frame())
    assert mode == "battle" and occ == "battle"

    black = np.zeros((768, 1024, 3), dtype=np.uint8)
    mode, panels, occ = detect_visual_panels(black)
    assert mode == "loading" and occ == "loading"


def test_extract_image_handles_char_panel_level_and_dialog_options():
    ocr = StubOCRBackend(
        {
            "coord": [OCRLine("建邺城[203,24]", 0.98, (2, 2, 110, 18))],
            "quest": [
                OCRLine("新手试炼", 0.95, (6, 5, 80, 16)),
                OCRLine("找人族使者", 0.92, (6, 30, 90, 16)),
            ],
            "dialog_speaker": [OCRLine("人族使者", 0.95, (10, 2, 80, 20))],
            "dialog_body": [
                OCRLine("请点击NPC进行对话，按F9可以屏蔽周围玩家。", 0.95, (80, 2, 240, 16)),
                OCRLine("天地间芸芸众生分为三族。", 0.95, (16, 28, 220, 18)),
                OCRLine("主线任务", 0.96, (16, 68, 90, 20)),
            ],
            "dialog_options": [OCRLine("主线任务", 0.96, (12, 8, 90, 20))],
            "level": [OCRLine("等级 29", 0.97, (4, 4, 80, 18))],
        }
    )
    ext = FrameStateExtractor(ocr=ocr)

    # 1. Dialog frame: extracts speaker, skips top floating tooltip, keeps yellow option
    st_dlg = ext.extract_image(_make_dialog_frame(), frame_idx=10, t_ms=1000)
    assert st_dlg.ui_mode == "dialog"
    assert st_dlg.location is not None and st_dlg.location.scene == "建邺城"
    assert st_dlg.dialog is not None
    assert st_dlg.dialog.speaker == "人族使者"
    assert len(st_dlg.dialog.options) == 1
    assert st_dlg.dialog.options[0].text == "主线任务"
    assert st_dlg.quest_tracker.visible and st_dlg.quest_tracker.entries[0].title == "新手试炼"

    # 2. Identical frame again -> ROI cache hits, zero new OCR calls!
    calls_before = len(ocr.calls)
    st_dlg_2 = ext.extract_image(_make_dialog_frame(), frame_idx=11, t_ms=1066)
    assert len(ocr.calls) == calls_before
    assert ext.stats.cache_hits >= 3
    assert st_dlg_2.dialog is not None and st_dlg_2.dialog.speaker == "人族使者"

    # 3. Char panel frame -> quest_tracker occluded, level extracted!
    st_char = ext.extract_image(_make_char_panel_frame(), frame_idx=12, t_ms=1200)
    assert st_char.ui_mode == "char_panel"
    assert not st_char.quest_tracker.visible
    assert st_char.quest_tracker.occluded_by == "char_panel"
    assert st_char.char_stats is not None and st_char.char_stats.level == 29


def test_secondary_friend_panel_occlusion_blocks_quest_contamination():
    crop = np.full((260, 166, 3), 40, dtype=np.uint8)
    lines = [
        OCRLine("梦幻精灵", 0.95, (4, 10, 80, 18)),
        OCRLine("所有在线好友(0)", 0.92, (4, 34, 120, 18)),
        OCRLine("自定义分组1(0/0)", 0.90, (4, 58, 120, 18)),
    ]
    entries, occ = extract_quest_entries(crop, lines, roi_origin=(856, 130))
    assert entries == []
    assert occ == "friend_panel"


def test_captured_t_ms_static_frame_shortcut_skips_decode_and_ocr(tmp_path: Path):
    sid, sdir = make_session_dir(tmp_path, "static_shortcut")
    ring = FrameRingBuffer(maxlen=10)
    meta = SessionMeta(
        session_id=sid,
        task_tag="static_shortcut",
        started_at_iso="2026-12-06T12:00:00+08:00",
        window_title="黄金款Plus",
        crop_mode="game",
        video_size=[1024, 768],
        fps=15,
        post_keyframe_delay_ms=60,
    )
    writer = SessionWriter(sdir, meta, ring)
    frame_img = _make_world_frame()
    # Two consecutive frames share the exact same `captured_t_ms=100`
    for i, t_ms in enumerate([0, 66, 132, 198]):
        cap_t = 100 if i in (1, 2) else t_ms
        bf = BufferedFrame(
            frame_idx=i, t_ms=t_ms, wall_ts=1700000000.0 + i, bgr=frame_img, roi=(0, 0, 1024, 768), captured_t_ms=cap_t
        )
        ring.push(bf)
        writer.submit_frame(bf)
    writer.submit_input(
        FilteredInputEvent(t_ms=70, type="mouse_down", wuying_xy=(400, 300), game_xy=(400, 300), in_game=True, button="left")
    )
    writer.submit_input(
        FilteredInputEvent(t_ms=100, type="mouse_up", wuying_xy=(400, 300), game_xy=(400, 300), in_game=True, button="left")
    )
    writer.close(wait_post_s=0.1)

    bundle = load_session(sdir)
    ocr = StubOCRBackend({"coord": [OCRLine("建邺城[186,18]", 0.95, (2, 2, 100, 18))], "quest": []})
    ext = FrameStateExtractor(ocr=ocr)
    states, stats = extract_session_frame_states(bundle, extractor=ext, probe_gaps=False)
    assert len(states) >= 2
    assert stats.cache_hits >= 1
    # Only the first unique frame triggered OCR calls (coord + quest = 2 calls)
    assert stats.ocr_calls == 2
