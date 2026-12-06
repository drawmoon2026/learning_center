"""L1 Frame State Extractor: deterministic local visual/OCR observation with multi-level caching.

Features:
- Level 1 cache: `captured_t_ms` identical static-frame shortcut (zero decode, zero OCR).
- Level 2 cache: quantized ROI pixel hash cache for coord_bar / quest_tracker / dialog / char_level.
- Level 3 cache: optional reuse of existing `parsed/frame_states.jsonl` keyed by `frame_idx`.
- Occlusion-aware UI detection (`battle`, `char_panel`, `friend_panel`, `bag`, `dialog`, `minimap`, `loading`).
- Sparse PyAV seek probing of `video.mp4` during long idle gaps (`>= gap_sec`) and delayed verification frames.
"""
from __future__ import annotations

import bisect
from concurrent.futures import ProcessPoolExecutor
import hashlib
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Protocol, Sequence, Set, Tuple

import cv2
import numpy as np

from learning_center.loader import SessionBundle
from learning_center.parser.layout_profile import (
    ROIS,
    ROI,
    normalize_scene_name,
)
from learning_center.parser.schema import (
    CharStatsState,
    DialogOption,
    DialogState,
    FrameSource,
    FrameStateRecord,
    LocationState,
    QuestEntry,
    QuestTrackerState,
    UIMode,
)

logger = logging.getLogger("learning_center.parser.state_extractor")

_COORD_RE = re.compile(
    r"([^\[\(\s\d]{2,8})\s*[\[\(【（]?\s*(\d{1,3})\s*[,，\.\s]\s*(\d{1,3})\s*[\]\)】）]?"
)
_LEVEL_RE = re.compile(r"(?:等级|LV\.?|Lv\.?)\s*[:：]?\s*(\d{1,3})")
_TOOLTIP_COORD_RE = re.compile(r"^在[^\s]{2,8}[\(（]\d+[,，]\d+[\)）]处")
_FRIEND_OCCLUDE_HINTS = ("梦幻精灵", "在线好友", "自定义分组", "临时好友")
_CHAR_PANEL_HINTS = ("人物属性", "人气", "活力", "体力", "门贡", "帮贡")
_BATTLE_MENU_HINTS = ("法术", "道具", "防御", "保护", "召唤", "逃跑")


@dataclass(frozen=True)
class OCRLine:
    text: str
    score: float
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) relative to cropped image


class OCRBackend(Protocol):
    def read_lines(
        self,
        img_bgr: np.ndarray,
        *,
        scale: float = 1.0,
        min_score: float = 0.45,
    ) -> List[OCRLine]: ...


class RapidOCRBackend:
    """CPU RapidOCR (ONNX) backend with det max-side and ONNX thread/spin optimization."""

    def __init__(self) -> None:
        from importlib.metadata import version
        from onnxruntime import SessionOptions
        from rapidocr_onnxruntime import RapidOCR

        if version("rapidocr_onnxruntime").startswith("1.2."):
            from rapidocr_onnxruntime import utils

            def _make_opts():
                settings = SessionOptions()
                settings.intra_op_num_threads = 2
                settings.inter_op_num_threads = 1
                settings.add_session_config_entry("session.intra_op.allow_spinning", "0")
                return settings

            old_factory = utils.SessionOptions
            try:
                utils.SessionOptions = _make_opts
                self._engine = RapidOCR(use_cls=False, use_angle_cls=False)
            finally:
                utils.SessionOptions = old_factory
        else:
            self._engine = RapidOCR(use_cls=False, use_angle_cls=False, intra_op_num_threads=2)

        try:
            det_ops = getattr(self._engine.text_detector, "preprocess_op", None)
            if isinstance(det_ops, list) and det_ops:
                resize_op = det_ops[0]
                if hasattr(resize_op, "limit_type"):
                    resize_op.limit_type = "max"
                if hasattr(resize_op, "limit_side_len"):
                    resize_op.limit_side_len = 1440
        except Exception as exc:
            logger.debug("RapidOCR preprocess optimization skipped: %s", exc)
        self.call_count = 0

    def read_lines(
        self,
        img_bgr: np.ndarray,
        *,
        scale: float = 1.0,
        min_score: float = 0.45,
    ) -> List[OCRLine]:
        if img_bgr is None or img_bgr.size == 0:
            return []
        inp = img_bgr
        inv = 1.0
        if scale and abs(scale - 1.0) > 1e-3:
            inp = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            inv = 1.0 / scale
        self.call_count += 1
        res, _ = self._engine(inp)
        if not res:
            return []
        lines: List[OCRLine] = []
        for item in res:
            pts, text, raw_score = item[0], str(item[1]).strip(), float(item[2])
            if not text or raw_score < min_score:
                continue
            xs = [float(p[0]) * inv for p in pts]
            ys = [float(p[1]) * inv for p in pts]
            x0, y0 = int(round(min(xs))), int(round(min(ys)))
            x1, y1 = int(round(max(xs))), int(round(max(ys)))
            lines.append(OCRLine(text=text, score=raw_score, bbox=(x0, y0, max(1, x1 - x0), max(1, y1 - y0))))
        lines.sort(key=lambda ln: (ln.bbox[1], ln.bbox[0]))
        return lines


def imread_bgr(path: Path) -> Optional[np.ndarray]:
    """Read image supporting non-ASCII (Chinese) Windows paths."""
    if not path.is_file():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def crop_roi(img: np.ndarray, roi: ROI) -> np.ndarray:
    h, w = img.shape[:2]
    x, y, rw, rh = roi
    x0 = max(0, min(w, x))
    y0 = max(0, min(h, y))
    x1 = max(x0, min(w, x + rw))
    y1 = max(y0, min(h, y + rh))
    return img[y0:y1, x0:x1]


def roi_fingerprint(crop: np.ndarray, grid: Tuple[int, int] = (32, 16)) -> str:
    """Quantized perceptual hash for fast ROI change detection."""
    if crop is None or crop.size == 0:
        return "empty"
    small = cv2.resize(crop, grid, interpolation=cv2.INTER_AREA)
    quant = (small >> 4).astype(np.uint8)
    return hashlib.md5(quant.tobytes()).hexdigest()[:16]


def text_mask_grid(
    crop: np.ndarray,
    *,
    grid: Tuple[int, int] = (24, 32),
    bright_thresh: int = 160,
    white_only: bool = False,
) -> np.ndarray:
    """Extract a background-invariant foreground text mask for translucent UI panels."""
    if crop is None or crop.size == 0:
        return np.zeros((grid[1], grid[0]), dtype=np.uint8)
    if white_only:
        mask = (crop.min(axis=2) >= bright_thresh).astype(np.uint8) * 255
    else:
        mask = (crop.max(axis=2) >= bright_thresh).astype(np.uint8) * 255
    small = cv2.resize(mask, grid, interpolation=cv2.INTER_AREA)
    return (small >= 32).astype(np.uint8)


def mask_diff_ratio(a: Optional[np.ndarray], b: np.ndarray) -> float:
    if a is None or a.shape != b.shape:
        return 1.0
    return float(np.mean(a != b))


def mask_hash(mask: np.ndarray) -> str:
    return hashlib.md5(mask.tobytes()).hexdigest()[:16]


def parse_coord_text(text: str) -> Optional[LocationState]:
    """Parse OCR output like `建邺城[186,18]` or `沉船二层[69, 11]`."""
    raw = (text or "").strip()
    if not raw:
        return None
    m = _COORD_RE.search(raw)
    if m:
        raw_scene = m.group(1).strip()
        x = int(m.group(2))
        y = int(m.group(3))
        canon, score = normalize_scene_name(raw_scene)
        if not canon:
            return None
        return LocationState(
            scene=canon,
            raw_scene=raw_scene,
            coords=[x, y],
            confidence=round(float(score), 3),
        )
    # Fallback: scene name only without valid numeric coordinates
    canon, score = normalize_scene_name(raw)
    if canon and len(canon) >= 2 and score >= 0.66:
        return LocationState(scene=canon, raw_scene=raw, coords=None, confidence=round(score * 0.75, 3))
    return None


def _measure_bar_fill(crop: np.ndarray, channel_mode: str) -> Optional[float]:
    if crop is None or crop.size == 0:
        return None
    b = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    r = crop[:, :, 2].astype(np.int16)
    if channel_mode == "hp":
        mask = (r > 110) & ((r - b) > 35) & ((r - g) > 25)
    else:
        mask = (b > 110) & ((b - r) > 30)
    col_fill = mask.mean(axis=0) > 0.3
    return round(float(col_fill.mean()), 3)


def _line_ink_color(crop: np.ndarray, bbox: Tuple[int, int, int, int]) -> str:
    """Classify dominant foreground ink color of an OCR line (`green` / `yellow` / `red` / `white`)."""
    x, y, w, h = bbox
    sub = crop[max(0, y) : min(crop.shape[0], y + h), max(0, x) : min(crop.shape[1], x + w)]
    if sub.size == 0:
        return "white"
    b = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    r = sub[:, :, 2].astype(np.int16)
    bright = np.maximum(np.maximum(b, g), r) > 125
    if int(bright.sum()) < 4:
        return "white"
    rb = r[bright]
    gb = g[bright]
    bb = b[bright]
    yellow_ratio = float(((rb > 155) & (gb > 135) & (bb < 105) & ((rb - bb) > 65)).mean())
    green_ratio = float(((gb > 115) & ((gb - rb) > 35) & ((gb - bb) > 30)).mean())
    red_ratio = float(((rb > 145) & ((rb - gb) > 55) & ((rb - bb) > 55)).mean())
    if yellow_ratio >= 0.28:
        return "yellow"
    if green_ratio >= 0.25:
        return "green"
    if red_ratio >= 0.30:
        return "red"
    return "white"


def _is_dark_tooltip_bg(crop: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
    x, y, w, h = bbox
    sub = crop[max(0, y) : min(crop.shape[0], y + h), max(0, x) : min(crop.shape[1], x + w)]
    if sub.size == 0:
        return False
    return float(np.percentile(sub, 25)) < 18.0 and float(sub.mean()) < 42.0


def detect_visual_panels(img: np.ndarray) -> Tuple[UIMode, List[str], Optional[str]]:
    """Fast deterministic OpenCV panel/mode classifier (zero OCR cost).

    Returns `(primary_ui_mode, active_panels, quest_occluded_by)`.
    """
    h, w = img.shape[:2]
    if h < 600 or w < 900:
        return ("unknown", [], None)

    active: List[str] = []

    # 1. Loading / transition black screen
    center = img[140:640, 140:880]
    if float(center.mean()) < 12.0 and float(center.std()) < 14.0:
        return ("loading", ["loading"], "loading")

    # 2. Quest tracker dark translucent header bar (y=106..130, x=855..1018)
    qt_hdr = crop_roi(img, ROIS["quest_tracker_header"])
    qt_dark = float((qt_hdr.max(axis=2) < 58).mean())
    qt_header_visible = qt_dark >= 0.35

    # 3. Bottom-left auto-battle floating panel
    ab_hdr = crop_roi(img, ROIS["auto_battle_title"])
    ab_purple = float(
        (
            (ab_hdr[:, :, 0] > 65)
            & (ab_hdr[:, :, 0] < 140)
            & (ab_hdr[:, :, 1] < 80)
            & (ab_hdr[:, :, 2] < 90)
            & (ab_hdr[:, :, 0].astype(np.int16) - ab_hdr[:, :, 2].astype(np.int16) > 8)
        ).mean()
    )
    ab_body = img[592:662, 20:182]
    ab_body_dark = float(ab_body.mean()) < 72.0
    if ab_purple >= 0.42 and ab_body_dark:
        active.append("auto_battle_float")

    # 4. Battle mode: quest tracker disappears + battle border / darkened battlefield
    edge = crop_roi(img, ROIS["battle_edge_strip"])
    edge_teal_gold = float(
        ((edge[:, :, 1] > 45) & (edge[:, :, 0] > 35) & (edge[:, :, 2] < 165)).mean()
    )
    bmenu = img[285:475, 898:952]
    bmenu_dark_gold = float(
        (
            (bmenu[:, :, 0] < 65)
            & (bmenu[:, :, 1] < 75)
            & (bmenu[:, :, 2] < 85)
        ).mean()
    )
    playfield = crop_roi(img, ROIS["playfield"])
    pf_b, pf_g, pf_r = playfield[:, :, 0].mean(), playfield[:, :, 1].mean(), playfield[:, :, 2].mean()
    blue_shifted_dark = (pf_b > pf_r + 12.0) and (float(playfield.mean()) < 95.0)

    is_battle = (not qt_header_visible) and (
        blue_shifted_dark
        or (edge_teal_gold >= 0.55 and bmenu_dark_gold >= 0.45)
        or ("auto_battle_float" in active and qt_dark < 0.22)
    )
    if is_battle:
        active.append("battle")

    # 5. Dialog box: large uniform dark slate-teal rectangle at bottom-center
    dlg_inner = img[460:555, 195:820]
    dlg_slate = float(
        (
            (dlg_inner[:, :, 0] < 78)
            & (dlg_inner[:, :, 1] < 72)
            & (dlg_inner[:, :, 2] < 50)
            & (dlg_inner[:, :, 0].astype(np.int16) >= dlg_inner[:, :, 2].astype(np.int16))
        ).mean()
    )
    dlg_top_edge = img[365:385, 220:820]
    dlg_top_slate = float(
        (
            (dlg_top_edge[:, :, 0] < 85)
            & (dlg_top_edge[:, :, 1] < 80)
            & (dlg_top_edge[:, :, 2] < 60)
        ).mean()
    )
    dlg_std = float(dlg_inner.std())
    is_dialog = (not is_battle) and (dlg_slate >= 0.62) and (dlg_top_slate >= 0.55) and (dlg_std < 38.0)
    if is_dialog:
        active.append("dialog")

    # 6. Character panel (Alt+W): right-side purple-blue title bar + dark panel body
    char_hdr = img[148:172, 720:1005]
    char_hdr_blue = float(
        (
            (char_hdr[:, :, 0] > 65)
            & (char_hdr[:, :, 2] < 82)
            & (char_hdr[:, :, 0].astype(np.int16) - char_hdr[:, :, 2].astype(np.int16) > 12)
        ).mean()
    )
    char_body = img[185:535, 720:1005]
    char_body_dark = float(char_body.mean()) < 105.0 and float(char_body[:, :, 0].mean()) >= float(char_body[:, :, 2].mean())
    is_char_panel = (not is_battle) and (char_hdr_blue >= 0.48) and char_body_dark
    if is_char_panel:
        active.append("char_panel")

    # 7. Bag panel (Alt+E): center purple-blue title bar + dark slate interior
    bag_hdr = img[215:238, 260:765]
    bag_hdr_blue = float(
        (
            (bag_hdr[:, :, 0] > 65)
            & (bag_hdr[:, :, 2] < 82)
            & (bag_hdr[:, :, 0].astype(np.int16) - bag_hdr[:, :, 2].astype(np.int16) > 12)
        ).mean()
    )
    bag_body = img[245:520, 260:765]
    bag_body_dark = float(bag_body.mean()) < 115.0
    is_bag_panel = (not is_battle) and (not is_dialog) and (bag_hdr_blue >= 0.45) and bag_body_dark
    if is_bag_panel:
        active.append("bag")

    # 8. Minimap (Tab): centered blue header bar around y=172..212 (not bag)
    mm_hdr = img[176:204, 260:740]
    mm_blue = float(
        (
            (mm_hdr[:, :, 0] > 75)
            & (mm_hdr[:, :, 1] < 95)
            & (mm_hdr[:, :, 2] < 70)
            & (mm_hdr[:, :, 0].astype(np.int16) - mm_hdr[:, :, 2].astype(np.int16) > 25)
        ).mean()
    )
    is_minimap = (not is_battle) and (not is_dialog) and (not is_bag_panel) and (mm_blue >= 0.42)
    if is_minimap:
        active.append("minimap")

    # Occlusion of quest tracker
    occluded_by: Optional[str] = None
    if is_battle:
        occluded_by = "battle"
    elif is_char_panel:
        occluded_by = "char_panel"
    elif not qt_header_visible:
        occluded_by = "hidden"

    # Primary UI mode precedence
    if is_battle:
        primary: UIMode = "battle"
    elif is_dialog:
        primary = "dialog"
    elif is_bag_panel:
        primary = "bag"
    elif is_char_panel:
        primary = "char_panel"
    elif is_minimap:
        primary = "minimap"
    else:
        primary = "world"

    return (primary, active, occluded_by)


def extract_quest_entries(
    qt_crop: np.ndarray,
    lines: List[OCRLine],
    *,
    roi_origin: Tuple[int, int],
) -> Tuple[List[QuestEntry], Optional[str]]:
    """Group OCR lines inside quest tracker into structured `QuestEntry` items.

    Also detects secondary occlusion if right-side panel text (e.g. friend list / char stats) leaked in.
    Returns `(entries, secondary_occluded_by)`.
    """
    full_text = " ".join(ln.text for ln in lines)
    if sum(1 for kw in _FRIEND_OCCLUDE_HINTS if kw in full_text) >= 2:
        return ([], "friend_panel")
    if sum(1 for kw in _CHAR_PANEL_HINTS if kw in full_text) >= 3:
        return ([], "char_panel")
    if sum(1 for kw in _BATTLE_MENU_HINTS if kw in full_text) >= 2:
        return ([], "battle")

    ox, oy = roi_origin
    entries: List[QuestEntry] = []
    current: Optional[QuestEntry] = None

    for ln in lines:
        txt = ln.text.strip()
        if not txt or _TOOLTIP_COORD_RE.match(txt):
            continue
        if _is_dark_tooltip_bg(qt_crop, ln.bbox) and ("(" in txt or "（" in txt):
            continue
        color = _line_ink_color(qt_crop, ln.bbox)
        gx, gy, gw, gh = ox + ln.bbox[0], oy + ln.bbox[1], ln.bbox[2], ln.bbox[3]

        if color == "red" and len(txt) <= 4 and current is not None:
            current.badge = txt
            continue

        if color == "green" and len(txt) >= 2:
            # Start a new quest entry
            current = QuestEntry(title=txt, body="", links=[], bbox=[gx, gy, gw, gh])
            entries.append(current)
            continue

        if current is None:
            # Only allow very top line (`bbox.y <= 22`) without digits/punctuation as fallback title
            if (
                ln.bbox[1] <= 22
                and 2 <= len(txt) <= 8
                and not any(ch.isdigit() or ch in ("。", "，", "、", "◆", "(", ")", "（", "）") for ch in txt)
            ):
                current = QuestEntry(title=txt, body="", links=[], bbox=[gx, gy, gw, gh])
                entries.append(current)
            continue

        if color == "yellow":
            current.links.append(txt)
        current.body = (current.body + txt) if not current.body else (current.body + " " + txt)
        # Expand entry bbox to include body lines
        if current.bbox is not None:
            ex0 = min(current.bbox[0], gx)
            ey0 = min(current.bbox[1], gy)
            ex1 = max(current.bbox[0] + current.bbox[2], gx + gw)
            ey1 = max(current.bbox[1] + current.bbox[3], gy + gh)
            current.bbox = [ex0, ey0, ex1 - ex0, ey1 - ey0]

    return (entries, None)


def extract_dialog_state(
    img: np.ndarray,
    ocr: OCRBackend,
    *,
    fast_option_crop: bool = True,
) -> DialogState:
    speaker_crop = crop_roi(img, ROIS["dialog_speaker"])
    speaker_lines = ocr.read_lines(speaker_crop, scale=1.5, min_score=0.45)
    speaker = " ".join(ln.text for ln in speaker_lines).strip()

    body_roi = ROIS["dialog_body"]
    body_crop = crop_roi(img, body_roi)
    ox, oy = body_roi[0], body_roi[1]

    # Fast path for real dialogs: if yellow clickable options occupy a compact sub-band,
    # OCR just that band (cuts CPU ONNX time from ~1.5-4s down to ~150-450ms).
    if fast_option_crop and body_crop.size > 0:
        b = body_crop[:, :, 0].astype(np.int16)
        g = body_crop[:, :, 1].astype(np.int16)
        r = body_crop[:, :, 2].astype(np.int16)
        ymask = (r > 130) & (g > 120) & ((r - b) > 55) & ((g - b) > 45)
        ymask[:44, :] = False  # Ignore top floating tooltip / upper narrative band
        ys = np.where(ymask.sum(axis=1) >= 4)[0]
        if len(ys) >= 4:
            y0 = max(0, int(ys[0]) - 8)
            y1 = min(body_crop.shape[0], int(ys[-1]) + 10)
            xs = np.where(ymask[y0:y1, :].sum(axis=0) >= 1)[0]
            if len(xs) >= 8:
                x0 = max(0, int(xs[0]) - 12)
                x1 = min(body_crop.shape[1], int(xs[-1]) + 18)
                sub_crop = body_crop[y0:y1, x0:x1]
                # Require real glyph edge variance (std > 18) so flat synthetic test frames use full body
                if (x1 - x0) < 460 and float(sub_crop.std()) > 18.0:
                    opt_lines = ocr.read_lines(sub_crop, scale=1.0, min_score=0.45)
                    options = [
                        DialogOption(
                            idx=i,
                            text=ln.text,
                            bbox=[
                                ox + x0 + ln.bbox[0],
                                oy + y0 + ln.bbox[1],
                                ln.bbox[2],
                                ln.bbox[3],
                            ],
                        )
                        for i, ln in enumerate(opt_lines)
                        if ln.text and len(ln.text) <= 36
                    ]
                    if options:
                        return DialogState(speaker=speaker, text="", options=options)

    body_lines = ocr.read_lines(body_crop, scale=1.0, min_score=0.45)
    narrative: List[str] = []
    options_full: List[DialogOption] = []
    for ln in body_lines:
        color = _line_ink_color(body_crop, ln.bbox)
        gx, gy, gw, gh = ox + ln.bbox[0], oy + ln.bbox[1], ln.bbox[2], ln.bbox[3]
        if color in ("yellow", "green") and len(ln.text) <= 32:
            if gy < 388 and ("F9" in ln.text or "请点击" in ln.text):
                continue
            options_full.append(DialogOption(idx=len(options_full), text=ln.text, bbox=[gx, gy, gw, gh]))
        else:
            narrative.append(ln.text)

    return DialogState(speaker=speaker, text="".join(narrative), options=options_full)


@dataclass
class ExtractionStats:
    ocr_calls: int = 0
    cache_hits: int = 0
    keyframe_count: int = 0
    gap_probe_count: int = 0
    verify_probe_count: int = 0


class FrameStateExtractor:
    """Stateful L1 extractor with multi-level background-invariant caching across frames."""

    def __init__(
        self,
        ocr: Optional[OCRBackend] = None,
        *,
        quest_min_interval_ms: int = 6000,
        coord_min_interval_ms: int = 750,
    ) -> None:
        self._ocr: Optional[OCRBackend] = ocr
        self._quest_min_interval_ms = int(quest_min_interval_ms)
        self._coord_min_interval_ms = int(coord_min_interval_ms)
        self._coord_cache: Dict[str, Optional[LocationState]] = {}
        self._quest_cache: Dict[str, Tuple[List[QuestEntry], Optional[str]]] = {}
        self._dialog_cache: Dict[str, DialogState] = {}
        self._level_cache: Dict[str, Optional[int]] = {}
        self._last_coord_mask: Optional[np.ndarray] = None
        self._last_coord_val: Optional[LocationState] = None
        self._last_coord_t_ms: int = -10_000
        self._last_quest_mask: Optional[np.ndarray] = None
        self._last_quest_val: Optional[Tuple[List[QuestEntry], Optional[str]]] = None
        self._last_quest_t_ms: int = -10_000
        self._last_scene: str = ""
        self._last_ui_mode: str = ""
        self._last_dialog_mask: Optional[np.ndarray] = None
        self._last_dialog_val: Optional[DialogState] = None
        self.stats = ExtractionStats()

    @property
    def ocr(self) -> OCRBackend:
        if self._ocr is None:
            self._ocr = RapidOCRBackend()
        return self._ocr

    def extract_image(
        self,
        img: np.ndarray,
        *,
        frame_idx: int,
        t_ms: int,
        captured_t_ms: Optional[int] = None,
        source: FrameSource = "keyframe",
        force_quest_ocr: bool = False,
    ) -> FrameStateRecord:
        ui_mode, active_panels, occluded_by = detect_visual_panels(img)
        roi_hashes: Dict[str, str] = {}
        ui_switched = bool(self._last_ui_mode and self._last_ui_mode != ui_mode)

        if ui_mode == "loading":
            self._last_ui_mode = ui_mode
            return FrameStateRecord(
                frame_idx=frame_idx,
                t_ms=t_ms,
                captured_t_ms=captured_t_ms,
                source=source,
                location=None,
                ui_mode="loading",
                active_panels=active_panels,
                quest_tracker=QuestTrackerState(visible=False, occluded_by="loading"),
            )

        # 1. Location OCR (coord_bar with white-text mask cache & short-interval reuse)
        coord_crop = crop_roi(img, ROIS["coord_bar"])
        coord_mask = text_mask_grid(coord_crop, grid=(36, 12), bright_thresh=160, white_only=True)
        coord_hash = mask_hash(coord_mask)
        roi_hashes["coord"] = coord_hash
        coord_diff = mask_diff_ratio(self._last_coord_mask, coord_mask)
        if coord_hash in self._coord_cache:
            location = self._coord_cache[coord_hash]
            self.stats.cache_hits += 1
        elif (
            self._last_coord_val is not None
            and not ui_switched
            and (
                coord_diff < 0.025
                or (0 <= (t_ms - self._last_coord_t_ms) < self._coord_min_interval_ms and coord_diff < 0.14)
            )
        ):
            location = self._last_coord_val
            self.stats.cache_hits += 1
        else:
            lines = self.ocr.read_lines(coord_crop, scale=1.5, min_score=0.45)
            self.stats.ocr_calls += 1
            location = parse_coord_text(" ".join(ln.text for ln in lines))
            self._coord_cache[coord_hash] = location
            self._last_coord_mask = coord_mask
            self._last_coord_val = location
            self._last_coord_t_ms = t_ms

        cur_scene = location.scene if location else ""
        scene_switched = bool(cur_scene and self._last_scene and cur_scene != self._last_scene)
        if cur_scene:
            self._last_scene = cur_scene

        # 2. Quest tracker OCR (background-invariant bright-text mask + smart throttle)
        quest_tracker = QuestTrackerState(visible=False, occluded_by=occluded_by)
        if occluded_by is None:
            qt_roi = ROIS["quest_tracker_body"]
            qt_crop = crop_roi(img, qt_roi)
            qt_mask = text_mask_grid(qt_crop, grid=(24, 36), bright_thresh=165, white_only=False)
            qt_hash = mask_hash(qt_mask)
            roi_hashes["quest"] = qt_hash
            qt_diff = mask_diff_ratio(self._last_quest_mask, qt_mask)
            force_now = force_quest_ocr or scene_switched or (ui_switched and self._last_ui_mode in ("dialog", "battle"))

            if qt_hash in self._quest_cache:
                entries, sec_occ = self._quest_cache[qt_hash]
                self.stats.cache_hits += 1
            elif (
                self._last_quest_val is not None
                and not force_now
                and (
                    qt_diff < 0.045
                    or (0 <= (t_ms - self._last_quest_t_ms) < self._quest_min_interval_ms)
                )
            ):
                entries, sec_occ = self._last_quest_val
                self.stats.cache_hits += 1
            else:
                qt_lines = self.ocr.read_lines(qt_crop, scale=1.0, min_score=0.45)
                self.stats.ocr_calls += 1
                entries, sec_occ = extract_quest_entries(
                    qt_crop, qt_lines, roi_origin=(qt_roi[0], qt_roi[1])
                )
                self._quest_cache[qt_hash] = (entries, sec_occ)
                self._last_quest_mask = qt_mask
                self._last_quest_val = (entries, sec_occ)
                self._last_quest_t_ms = t_ms

            if sec_occ is not None:
                quest_tracker = QuestTrackerState(visible=False, occluded_by=sec_occ)
                if sec_occ == "battle" and ui_mode == "world":
                    ui_mode = "battle"
                    if "battle" not in active_panels:
                        active_panels.append("battle")
                elif sec_occ == "char_panel" and ui_mode == "world":
                    ui_mode = "char_panel"
                    if "char_panel" not in active_panels:
                        active_panels.append("char_panel")
                elif sec_occ == "friend_panel" and "friend_panel" not in active_panels:
                    active_panels.append("friend_panel")
            else:
                quest_tracker = QuestTrackerState(visible=True, occluded_by=None, entries=entries)

        # 3. Dialog OCR (bright-text mask cache immune to translucent background motion)
        dialog_state: Optional[DialogState] = None
        if ui_mode == "dialog":
            dlg_crop = crop_roi(img, ROIS["dialog_body"])
            dlg_mask = text_mask_grid(dlg_crop, grid=(48, 24), bright_thresh=150, white_only=False)
            dlg_hash = mask_hash(dlg_mask)
            roi_hashes["dialog"] = dlg_hash
            dlg_diff = mask_diff_ratio(self._last_dialog_mask, dlg_mask)
            if dlg_hash in self._dialog_cache:
                dialog_state = self._dialog_cache[dlg_hash]
                self.stats.cache_hits += 1
            elif self._last_dialog_val is not None and dlg_diff < 0.025:
                dialog_state = self._last_dialog_val
                self.stats.cache_hits += 1
            else:
                dialog_state = extract_dialog_state(img, self.ocr)
                self.stats.ocr_calls += 2
                self._dialog_cache[dlg_hash] = dialog_state
                self._last_dialog_mask = dlg_mask
                self._last_dialog_val = dialog_state
                if not dialog_state.speaker and not dialog_state.text and not dialog_state.options:
                    dialog_state = None
                    ui_mode = "world"
                    active_panels = [p for p in active_panels if p != "dialog"]

        # 4. Character stats (HP/MP + opportunistic level extraction when Alt+W char_panel is open)
        hp_pct = _measure_bar_fill(crop_roi(img, ROIS["char_hp_bar"]), "hp")
        mp_pct = _measure_bar_fill(crop_roi(img, ROIS["char_mp_bar"]), "mp")
        level: Optional[int] = None
        if "char_panel" in active_panels:
            lvl_crop = crop_roi(img, ROIS["char_panel_level"])
            lvl_hash = roi_fingerprint(lvl_crop, grid=(24, 12))
            roi_hashes["char_level"] = lvl_hash
            if lvl_hash in self._level_cache:
                level = self._level_cache[lvl_hash]
                self.stats.cache_hits += 1
            else:
                lvl_lines = self.ocr.read_lines(lvl_crop, scale=1.5, min_score=0.45)
                self.stats.ocr_calls += 1
                lvl_text = " ".join(ln.text for ln in lvl_lines)
                m_lvl = _LEVEL_RE.search(lvl_text)
                if m_lvl:
                    val = int(m_lvl.group(1))
                    if 0 <= val <= 175:
                        level = val
                self._level_cache[lvl_hash] = level

        self._last_ui_mode = ui_mode
        char_stats = CharStatsState(level=level, hp_pct=hp_pct, mp_pct=mp_pct)
        return FrameStateRecord(
            frame_idx=frame_idx,
            t_ms=t_ms,
            captured_t_ms=captured_t_ms,
            source=source,
            location=location,
            ui_mode=ui_mode,
            active_panels=active_panels,
            quest_tracker=quest_tracker,
            dialog=dialog_state,
            char_stats=char_stats,
            roi_hashes=roi_hashes,
        )


def collect_target_keyframe_indices(bundle: SessionBundle) -> Dict[int, Path]:
    """Collect unique `(frame_idx -> resolved keyframe Path)` referenced by steps."""
    mapping: Dict[int, Path] = {}
    keyframe_re = re.compile(r"(?:^|/)f_(\d+)\.(?:webp|png)$", re.IGNORECASE)
    for step in bundle.steps:
        for rel, fallback_idx in (
            (step.pre_keyframe, step.frame_start),
            (step.post_keyframe, step.frame_end),
        ):
            if not rel:
                continue
            resolved = bundle.resolve_asset(rel)
            if resolved is None:
                continue
            m = keyframe_re.search(rel.replace("\\", "/"))
            f_idx = int(m.group(1)) if m else int(fallback_idx)
            mapping.setdefault(f_idx, resolved)
    return mapping


def plan_gap_probe_frames(
    bundle: SessionBundle,
    *,
    gap_sec: float = 5.0,
    gap_step_sec: float = 4.0,
    existing_indices: Optional[Set[int]] = None,
) -> List[int]:
    """Identify sparse `frame_idx` values to probe from `video.mp4` during idle gaps >= `gap_sec`."""
    if not bundle.frames or len(bundle.steps) < 2:
        return []
    frame_ts = [f.t_ms for f in bundle.frames]
    frame_ids = [f.frame_idx for f in bundle.frames]
    existing = existing_indices or set()
    gap_ms = int(round(gap_sec * 1000))
    step_ms = max(1000, int(round(gap_step_sec * 1000)))
    probes: Set[int] = set()

    for prev_step, next_step in zip(bundle.steps, bundle.steps[1:]):
        delta = next_step.t_start_ms - prev_step.t_end_ms
        if delta < gap_ms:
            continue
        t_cur = prev_step.t_end_ms + min(2000, step_ms // 2)
        t_lim = next_step.t_start_ms - 1000
        while t_cur <= t_lim:
            pos = bisect.bisect_left(frame_ts, t_cur)
            if pos >= len(frame_ids):
                pos = len(frame_ids) - 1
            elif pos > 0 and abs(frame_ts[pos - 1] - t_cur) < abs(frame_ts[pos] - t_cur):
                pos -= 1
            f_idx = frame_ids[pos]
            if f_idx not in existing:
                probes.add(f_idx)
            t_cur += step_ms

    return sorted(probes)


def decode_video_frames(
    video_path: Path,
    target_indices: Sequence[int],
    *,
    fps: int = 15,
) -> Dict[int, np.ndarray]:
    """Decode only the requested `frame_idx` frames from `video.mp4` using PyAV seek."""
    wanted = sorted(set(int(i) for i in target_indices if i >= 0))
    if not wanted or not video_path.is_file():
        return {}

    import av

    results: Dict[int, np.ndarray] = {}
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        time_base = float(stream.time_base) if stream.time_base else (1.0 / max(1, fps))
        avg_fps = float(stream.average_rate) if stream.average_rate else float(max(1, fps))

        # Group nearby indices within 60 frames so we don't seek redundantly
        clusters: List[List[int]] = []
        for idx in wanted:
            if not clusters or (idx - clusters[-1][-1]) > 60:
                clusters.append([idx])
            else:
                clusters[-1].append(idx)

        for cluster in clusters:
            start_idx = cluster[0]
            end_idx = cluster[-1]
            wanted_set = set(cluster)
            seek_sec = max(0.0, (start_idx - 2) / avg_fps)
            try:
                container.seek(int(seek_sec / time_base), stream=stream, backward=True, any_frame=False)
            except Exception:
                container.seek(0)

            for frame in container.decode(stream):
                if frame.pts is not None:
                    est_idx = int(round(frame.pts * time_base * avg_fps))
                else:
                    continue
                if est_idx in wanted_set and est_idx not in results:
                    results[est_idx] = frame.to_ndarray(format="bgr24")
                if est_idx > end_idx + 2 or len(wanted_set.intersection(results.keys())) == len(wanted_set):
                    break

    return results


def _extract_keyframe_chunk_worker(
    tasks: List[Tuple[int, str, int, Optional[int]]],
) -> Tuple[List[dict], int, int, int]:
    """Top-level picklable worker for parallel L1 keyframe extraction."""
    ext = FrameStateExtractor()
    out: List[dict] = []
    last_cap: Optional[int] = None
    last_state: Optional[FrameStateRecord] = None

    for f_idx, img_path_str, t_ms, cap_t in tasks:
        if cap_t is not None and last_cap is not None and cap_t == last_cap and last_state is not None:
            st = last_state.model_copy(
                update={"frame_idx": f_idx, "t_ms": t_ms, "captured_t_ms": cap_t, "source": "keyframe"}
            )
            ext.stats.cache_hits += 1
            ext.stats.keyframe_count += 1
            out.append(st.model_dump(exclude_none=True))
            continue

        img = imread_bgr(Path(img_path_str))
        if img is None:
            continue
        st = ext.extract_image(img, frame_idx=f_idx, t_ms=t_ms, captured_t_ms=cap_t, source="keyframe")
        out.append(st.model_dump(exclude_none=True))
        ext.stats.keyframe_count += 1
        last_state = st
        last_cap = cap_t

    return (out, ext.stats.ocr_calls, ext.stats.cache_hits, ext.stats.keyframe_count)


def extract_session_frame_states(
    bundle: SessionBundle,
    *,
    extractor: Optional[FrameStateExtractor] = None,
    cached_states: Optional[Dict[int, FrameStateRecord]] = None,
    probe_gaps: bool = True,
    gap_sec: float = 5.0,
    gap_step_sec: float = 4.0,
    extra_video_indices: Optional[Iterable[Tuple[int, FrameSource]]] = None,
    workers: int = 0,
) -> Tuple[Dict[int, FrameStateRecord], ExtractionStats]:
    """Run L1 extraction over all referenced keyframes + sparse video gap probes."""
    ext = extractor or FrameStateExtractor()
    states: Dict[int, FrameStateRecord] = dict(cached_states or {})
    frame_meta_map = {f.frame_idx: f for f in bundle.frames}

    # 1. Keyframes
    kf_map = collect_target_keyframe_indices(bundle)
    uncached_tasks: List[Tuple[int, str, int, Optional[int]]] = []
    for f_idx in sorted(kf_map.keys()):
        if f_idx in states:
            ext.stats.cache_hits += 1
            continue
        frec = frame_meta_map.get(f_idx)
        t_ms = frec.t_ms if frec is not None else 0
        cap_t = frec.captured_t_ms if frec is not None else None
        uncached_tasks.append((f_idx, str(kf_map[f_idx]), t_ms, cap_t))

    auto_workers = min(4, max(1, (os.cpu_count() or 2) // 3))
    eff_workers = auto_workers if workers <= 0 else max(1, int(workers))

    if extractor is None and eff_workers > 1 and len(uncached_tasks) >= 200:
        chunk_size = (len(uncached_tasks) + eff_workers - 1) // eff_workers
        chunks = [
            uncached_tasks[i : i + chunk_size]
            for i in range(0, len(uncached_tasks), chunk_size)
        ]
        logger.info(
            "L1 parallel extraction: %d keyframes across %d workers",
            len(uncached_tasks),
            len(chunks),
        )
        with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
            for rows, ocr_c, hit_c, kf_c in pool.map(_extract_keyframe_chunk_worker, chunks):
                for row in rows:
                    st = FrameStateRecord.model_validate(row)
                    states[st.frame_idx] = st
                ext.stats.ocr_calls += ocr_c
                ext.stats.cache_hits += hit_c
                ext.stats.keyframe_count += kf_c
    else:
        total_kfs = len(uncached_tasks)
        last_captured_t: Optional[int] = None
        last_state: Optional[FrameStateRecord] = None
        for done_idx, (f_idx, img_path_str, t_ms, cap_t) in enumerate(uncached_tasks, 1):
            if (
                cap_t is not None
                and last_captured_t is not None
                and cap_t == last_captured_t
                and last_state is not None
            ):
                states[f_idx] = last_state.model_copy(
                    update={"frame_idx": f_idx, "t_ms": t_ms, "captured_t_ms": cap_t, "source": "keyframe"}
                )
                ext.stats.cache_hits += 1
                ext.stats.keyframe_count += 1
                continue

            img = imread_bgr(Path(img_path_str))
            if img is None:
                continue
            state = ext.extract_image(img, frame_idx=f_idx, t_ms=t_ms, captured_t_ms=cap_t, source="keyframe")
            states[f_idx] = state
            ext.stats.keyframe_count += 1
            last_state = state
            last_captured_t = cap_t
            if done_idx % 500 == 0 or done_idx == total_kfs:
                logger.info(
                    "L1 progress: %d/%d keyframes | ocr_calls=%d | cache_hits=%d",
                    done_idx,
                    total_kfs,
                    ext.stats.ocr_calls,
                    ext.stats.cache_hits,
                )

    # 2. Sparse video gap probes & extra verification frames
    video_requests: Dict[int, FrameSource] = {}
    if probe_gaps:
        for f_idx in plan_gap_probe_frames(
            bundle,
            gap_sec=gap_sec,
            gap_step_sec=gap_step_sec,
            existing_indices=set(states.keys()),
        ):
            video_requests[f_idx] = "video_gap_probe"

    if extra_video_indices:
        for f_idx, src in extra_video_indices:
            if f_idx not in states:
                video_requests.setdefault(int(f_idx), src)

    if video_requests and bundle.video_path.is_file():
        decoded = decode_video_frames(bundle.video_path, sorted(video_requests.keys()), fps=bundle.meta.fps)
        for f_idx in sorted(decoded.keys()):
            src = video_requests[f_idx]
            frec = frame_meta_map.get(f_idx)
            t_ms = frec.t_ms if frec is not None else int(round(f_idx * 1000.0 / max(1, bundle.meta.fps)))
            cap_t = frec.captured_t_ms if frec is not None else None
            state = ext.extract_image(decoded[f_idx], frame_idx=f_idx, t_ms=t_ms, captured_t_ms=cap_t, source=src)
            states[f_idx] = state
            if src == "video_gap_probe":
                ext.stats.gap_probe_count += 1
            else:
                ext.stats.verify_probe_count += 1

    return (states, ext.stats)
