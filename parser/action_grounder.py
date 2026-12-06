"""L2 Action Grounder: map raw `StepRecord` to semantic target, causal effect, and noise status.

Handles empirically observed real-session nuances:
- Drag dual-point check: catches human "press-and-slide release on dialog option/button" false drags.
- Delayed verification (`verify_frame_idx`): compensates for Wuying Cloud render RTT when `post` lags.
- Targeted local OCR: only reads a tight crop around interactive clicks lacking structured labels.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from learning_center.loader import SessionBundle
from learning_center.parser.layout_profile import (
    HOTKEY_PANEL_MAP,
    ROIS,
    bag_cell_from_xy,
    rect_contains,
)
from learning_center.parser.schema import (
    ActionEffect,
    ActionTarget,
    DialogOption,
    EnrichedStepRecord,
    FrameStateRecord,
    QuestEntry,
    SemanticAction,
    TargetRegion,
)
from learning_center.parser.state_extractor import OCRBackend, crop_roi, imread_bgr
from learning_center.schema import StepRecord

_KF_IDX_RE = re.compile(r"(?:^|/)f_(\d+)\.(?:webp|png)$", re.IGNORECASE)
_SKILL_KEYS = frozenset({f"f{i}" for i in range(1, 13)})


def _resolve_frame_idx(rel_path: Optional[str], fallback: int) -> int:
    if rel_path:
        m = _KF_IDX_RE.search(rel_path.replace("\\", "/"))
        if m:
            return int(m.group(1))
    return int(fallback)


def _xy_dist(a: Optional[List[int]], b: Optional[List[int]]) -> float:
    if not a or not b or len(a) < 2 or len(b) < 2:
        return 0.0
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _match_dialog_option(
    state: Optional[FrameStateRecord],
    xy: Optional[List[int]],
) -> Optional[DialogOption]:
    if not state or not state.dialog or not state.dialog.options or not xy:
        return None
    x, y = xy[0], xy[1]
    # 1. Exact bbox match with small padding
    for opt in state.dialog.options:
        if opt.bbox and len(opt.bbox) == 4:
            bx, by, bw, bh = opt.bbox
            if (bx - 14) <= x <= (bx + bw + 36) and (by - 8) <= y <= (by + bh + 8):
                return opt
    # 2. Horizontal row match inside dialog option column (x between 180 and 680)
    if 180 <= x <= 680:
        best: Optional[Tuple[int, DialogOption]] = None
        for opt in state.dialog.options:
            if opt.bbox and len(opt.bbox) == 4:
                cy = opt.bbox[1] + opt.bbox[3] // 2
                dy = abs(y - cy)
                if dy <= 14 and (best is None or dy < best[0]):
                    best = (dy, opt)
        if best is not None:
            return best[1]
    return None


def _match_quest_entry(
    state: Optional[FrameStateRecord],
    xy: Optional[List[int]],
) -> Optional[QuestEntry]:
    if not state or not state.quest_tracker.visible or not xy:
        return None
    x, y = xy[0], xy[1]
    if not rect_contains(ROIS["quest_tracker_body"], x, y, pad=4):
        return None
    for entry in state.quest_tracker.entries:
        if entry.bbox and len(entry.bbox) == 4:
            bx, by, bw, bh = entry.bbox
            if (by - 6) <= y <= (by + bh + 8):
                return entry
    return state.quest_tracker.entries[0] if state.quest_tracker.entries else None


def _compute_effect(
    pre: Optional[FrameStateRecord],
    post: Optional[FrameStateRecord],
) -> ActionEffect:
    if pre is None or post is None:
        return ActionEffect(effective=False)

    changes: List[str] = []
    scene_changed = False
    quest_changed = False
    ui_changed = False
    moved_dist = 0.0

    # Location diff
    if pre.location and post.location:
        if pre.location.scene and post.location.scene and pre.location.scene != post.location.scene:
            scene_changed = True
            changes.append("scene_switched")
        elif pre.location.coords and post.location.coords:
            moved_dist = round(_xy_dist(pre.location.coords, post.location.coords), 2)
            if moved_dist >= 1.5:
                changes.append("coord_moved")

    # UI mode & panel diff
    if pre.ui_mode != post.ui_mode:
        ui_changed = True
        if post.ui_mode == "dialog":
            changes.append("dialog_opened")
        elif pre.ui_mode == "dialog":
            changes.append("dialog_closed")
        if post.ui_mode == "battle":
            changes.append("entered_battle")
        elif pre.ui_mode == "battle":
            changes.append("exited_battle")

    pre_panels = set(pre.active_panels)
    post_panels = set(post.active_panels)
    for opened in sorted(post_panels - pre_panels):
        ui_changed = True
        if opened not in ("dialog", "battle"):
            changes.append(f"panel_opened:{opened}")
    for closed in sorted(pre_panels - post_panels):
        ui_changed = True
        if closed not in ("dialog", "battle"):
            changes.append(f"panel_closed:{closed}")

    # Dialog content progression while remaining in dialog
    if pre.ui_mode == "dialog" and post.ui_mode == "dialog" and pre.dialog and post.dialog:
        if (
            pre.dialog.speaker != post.dialog.speaker
            or pre.dialog.text != post.dialog.text
            or [o.text for o in pre.dialog.options] != [o.text for o in post.dialog.options]
        ):
            changes.append("dialog_advanced")

    # Quest tracker text diff (only when both visible)
    if pre.quest_tracker.visible and post.quest_tracker.visible:
        pre_sig = [(e.title, e.body[:18]) for e in pre.quest_tracker.entries]
        post_sig = [(e.title, e.body[:18]) for e in post.quest_tracker.entries]
        if pre_sig != post_sig and (pre_sig or post_sig):
            quest_changed = True
            changes.append("quest_updated")

    # Level up signal
    if (
        pre.char_stats
        and post.char_stats
        and pre.char_stats.level is not None
        and post.char_stats.level is not None
        and post.char_stats.level > pre.char_stats.level
    ):
        changes.append("level_up")

    # Deduplicate preserving order
    dedup_changes = list(dict.fromkeys(changes))
    return ActionEffect(
        effective=bool(dedup_changes),
        changes=dedup_changes,
        scene_changed=scene_changed,
        quest_changed=quest_changed,
        ui_changed=ui_changed,
        moved_dist=moved_dist,
    )


def _classify_point_target(
    state: Optional[FrameStateRecord],
    xy: Optional[List[int]],
    match_point: str,
) -> Tuple[SemanticAction, ActionTarget]:
    if not xy or len(xy) < 2:
        return ("unknown", ActionTarget(region="unknown", match_point="none"))

    x, y = int(xy[0]), int(xy[1])
    ui_mode = state.ui_mode if state else "unknown"
    panels = set(state.active_panels) if state else set()

    # 1. Dialog panel & options
    if ui_mode == "dialog" or "dialog" in panels:
        opt = _match_dialog_option(state, xy)
        if opt is not None:
            return (
                "dialog_select",
                ActionTarget(
                    region="dialog_option",
                    match_point=match_point,  # type: ignore[arg-type]
                    label=opt.text,
                    local_ocr=opt.text,
                    bbox=opt.bbox,
                    confidence=0.92,
                ),
            )
        if rect_contains(ROIS["dialog_panel"], x, y, pad=6):
            return (
                "dialog_advance",
                ActionTarget(
                    region="dialog_panel",
                    match_point=match_point,  # type: ignore[arg-type]
                    label=(state.dialog.speaker if state and state.dialog else ""),
                    confidence=0.80,
                ),
            )

    # 2. Battle mode
    if ui_mode == "battle" or "battle" in panels:
        if rect_contains(ROIS["battle_menu"], x, y, pad=6):
            return (
                "battle_cmd",
                ActionTarget(region="battle_menu", match_point=match_point, confidence=0.85),  # type: ignore[arg-type]
            )
        if "auto_battle_float" in panels and rect_contains(ROIS["auto_battle_float"], x, y, pad=4):
            return (
                "battle_cmd",
                ActionTarget(region="auto_battle_float", match_point=match_point, confidence=0.85),  # type: ignore[arg-type]
            )
        return (
            "battle_cmd",
            ActionTarget(region="playfield", match_point=match_point, confidence=0.70),  # type: ignore[arg-type]
        )

    # 3. Bag panel (Alt+E)
    if "bag" in panels or ui_mode == "bag":
        cell = bag_cell_from_xy(x, y)
        if cell is not None:
            return (
                "bag_item_use",
                ActionTarget(
                    region="bag_grid",
                    match_point=match_point,  # type: ignore[arg-type]
                    label=f"bag_cell({cell[0]},{cell[1]})",
                    grid_cell=[cell[0], cell[1]],
                    confidence=0.90,
                ),
            )
        if rect_contains(ROIS["bag_panel"], x, y, pad=6):
            return (
                "panel_click",
                ActionTarget(region="bag_panel", match_point=match_point, label="bag_panel", confidence=0.82),  # type: ignore[arg-type]
            )

    # 4. Character panel (Alt+W)
    if "char_panel" in panels or ui_mode == "char_panel":
        if rect_contains(ROIS["char_panel"], x, y, pad=6):
            return (
                "panel_click",
                ActionTarget(region="char_panel", match_point=match_point, label="char_panel", confidence=0.85),  # type: ignore[arg-type]
            )

    # 5. Minimap (Tab)
    if "minimap" in panels or ui_mode == "minimap":
        if rect_contains(ROIS["minimap_body"], x, y, pad=6) or rect_contains(
            ROIS["minimap_title_bar"], x, y, pad=4
        ):
            return (
                "minimap_click",
                ActionTarget(region="minimap", match_point=match_point, label="minimap", confidence=0.88),  # type: ignore[arg-type]
            )

    # 6. Quest tracker link click
    q_entry = _match_quest_entry(state, xy)
    if q_entry is not None:
        link_hint = f" ({q_entry.links[0]})" if q_entry.links else ""
        return (
            "quest_link_click",
            ActionTarget(
                region="quest_tracker",
                match_point=match_point,  # type: ignore[arg-type]
                label=f"{q_entry.title}{link_hint}",
                local_ocr=q_entry.title,
                bbox=q_entry.bbox,
                confidence=0.88,
            ),
        )

    # 7. Auto-battle floating widget while in world
    if "auto_battle_float" in panels and rect_contains(ROIS["auto_battle_float"], x, y, pad=4):
        return (
            "panel_click",
            ActionTarget(region="auto_battle_float", match_point=match_point, label="auto_battle_float", confidence=0.82),  # type: ignore[arg-type]
        )

    # 8. Bottom bar / skill hotbar
    if rect_contains(ROIS["hotbar_skills"], x, y, pad=2):
        return (
            "hotkey_skill",
            ActionTarget(region="bottom_bar", match_point=match_point, label="skill_hotbar", confidence=0.80),  # type: ignore[arg-type]
        )
    if rect_contains(ROIS["bottom_bar"], x, y, pad=2):
        return (
            "panel_click",
            ActionTarget(region="bottom_bar", match_point=match_point, label="bottom_bar", confidence=0.78),  # type: ignore[arg-type]
        )

    # 9. World playfield default
    return (
        "world_walk",
        ActionTarget(region="playfield", match_point=match_point, confidence=0.65),  # type: ignore[arg-type]
    )


def _local_click_ocr(
    img_path: Optional[Path],
    xy: Optional[List[int]],
    ocr: Optional[OCRBackend],
    cache: Dict[Tuple[str, int, int], str],
) -> str:
    if img_path is None or not xy or ocr is None:
        return ""
    bx, by = (int(xy[0]) // 8) * 8, (int(xy[1]) // 8) * 8
    ck = (str(img_path), bx, by)
    if ck in cache:
        return cache[ck]
    img = imread_bgr(img_path)
    if img is None:
        cache[ck] = ""
        return ""
    crop = crop_roi(img, (max(0, xy[0] - 95), max(0, xy[1] - 22), 190, 44))
    lines = ocr.read_lines(crop, scale=1.5, min_score=0.50)
    text = " ".join(ln.text for ln in lines).strip()[:48]
    cache[ck] = text
    return text


def ground_session_steps(
    bundle: SessionBundle,
    frame_states: Dict[int, FrameStateRecord],
    *,
    ocr: Optional[OCRBackend] = None,
    enable_local_ocr: bool = False,
) -> List[EnrichedStepRecord]:
    """Produce L2 `EnrichedStepRecord` list 1:1 aligned with `bundle.steps`."""
    sorted_probe_frames = sorted(
        (fs.t_ms, fs.frame_idx)
        for fs in frame_states.values()
        if fs.source in ("video_gap_probe", "video_verify")
    )
    local_ocr_cache: Dict[Tuple[str, int, int], str] = {}
    enriched: List[EnrichedStepRecord] = []

    steps = bundle.steps
    for idx, step in enumerate(steps):
        pre_idx = _resolve_frame_idx(step.pre_keyframe, step.frame_start)
        post_idx = _resolve_frame_idx(step.post_keyframe, step.frame_end)
        pre_state = frame_states.get(pre_idx)
        post_state = frame_states.get(post_idx)

        # Compute base effect pre -> post
        effect = _compute_effect(pre_state, post_state)
        verify_idx: Optional[int] = None

        # Delayed verification: if post didn't show change yet (cloud RTT), look ahead to next step's pre or probe frame
        if not effect.effective and pre_state is not None:
            lookahead_candidates: List[int] = []
            if idx + 1 < len(steps):
                nxt = steps[idx + 1]
                if 0 <= (nxt.t_start_ms - step.t_end_ms) <= 2500:
                    lookahead_candidates.append(_resolve_frame_idx(nxt.pre_keyframe, nxt.frame_start))
            for pt_ms, pf_idx in sorted_probe_frames:
                if step.t_end_ms < pt_ms <= step.t_end_ms + 3500:
                    lookahead_candidates.append(pf_idx)
                    break

            for cand_idx in lookahead_candidates:
                if cand_idx == post_idx or cand_idx == pre_idx:
                    continue
                cand_state = frame_states.get(cand_idx)
                if cand_state is None:
                    continue
                cand_effect = _compute_effect(pre_state, cand_state)
                # Delayed verification targets discrete UI/dialog/battle/scene/quest transitions delayed by cloud RTT
                discrete_change = (
                    cand_effect.ui_changed
                    or cand_effect.scene_changed
                    or cand_effect.quest_changed
                    or "dialog_advanced" in cand_effect.changes
                    or "level_up" in cand_effect.changes
                )
                if discrete_change:
                    effect = cand_effect
                    verify_idx = cand_idx
                    break

        # Ground action semantics & target
        semantic: SemanticAction = "unknown"
        target = ActionTarget()
        noise_reason: Optional[str] = None
        effective_xy: Optional[List[int]] = step.game_xy

        if step.type == "bookmark":
            semantic = "bookmark"
            target = ActionTarget(region="unknown", match_point="none", label=step.label or "bookmark", confidence=1.0)
        elif step.type == "state":
            semantic = "state_event"
            target = ActionTarget(region="unknown", match_point="none", label=step.label or "state", confidence=1.0)
        elif step.type in ("hotkey", "key_press"):
            combo = "+".join(step.keys).lower() if step.keys else (step.key or "").lower()
            if combo in HOTKEY_PANEL_MAP:
                semantic = "panel_toggle"
                target = ActionTarget(
                    region="unknown",
                    match_point="none",
                    label=HOTKEY_PANEL_MAP[combo],
                    confidence=0.95,
                )
            elif combo in _SKILL_KEYS:
                semantic = "hotkey_skill"
                target = ActionTarget(region="unknown", match_point="none", label=combo, confidence=0.90)
            else:
                semantic = "panel_click" if pre_state and pre_state.ui_mode != "world" else "unknown"
                target = ActionTarget(region="unknown", match_point="none", label=combo, confidence=0.70)
        elif step.in_game is False:
            semantic = "noise_click"
            noise_reason = "out_of_game"
            target = ActionTarget(region="unknown", match_point="start", confidence=0.95)
        elif step.type == "scroll":
            semantic = "panel_click" if pre_state and pre_state.ui_mode != "world" else "unknown"
            target = ActionTarget(region="unknown", match_point="start", label=f"scroll({step.delta})", confidence=0.75)
        else:
            # Mouse click / double_click / drag
            start_sem, start_tgt = _classify_point_target(pre_state, step.game_xy, "start")
            semantic, target = start_sem, start_tgt

            # Dual-point check for `drag`: if release point hits a higher-specificity UI target (e.g. dialog option!)
            if step.type == "drag" and step.end_game_xy is not None:
                end_sem, end_tgt = _classify_point_target(pre_state, step.end_game_xy, "end")
                specificity = {
                    "dialog_select": 6,
                    "quest_link_click": 5,
                    "bag_item_use": 5,
                    "battle_cmd": 4,
                    "minimap_click": 4,
                    "panel_click": 3,
                    "dialog_advance": 2,
                    "world_walk": 1,
                    "unknown": 0,
                }
                if specificity.get(end_sem, 0) > specificity.get(start_sem, 0):
                    semantic, target = end_sem, end_tgt
                    effective_xy = step.end_game_xy

            # Upgrade playfield click to `npc_interact` when it opened dialog or triggered battle
            if semantic == "world_walk" and (
                "dialog_opened" in effect.changes or "entered_battle" in effect.changes
            ):
                semantic = "npc_interact"
                post_check = frame_states.get(verify_idx) if verify_idx is not None else post_state
                if post_check and post_check.dialog and post_check.dialog.speaker:
                    target = target.model_copy(
                        update={"label": post_check.dialog.speaker, "confidence": 0.90}
                    )

            # Optional local click OCR for unlabeled UI/NPC clicks
            if (
                enable_local_ocr
                and ocr is not None
                and not target.label
                and semantic in ("npc_interact", "panel_click", "battle_cmd", "dialog_advance")
            ):
                pre_img_path = bundle.resolve_asset(step.pre_keyframe)
                local_txt = _local_click_ocr(pre_img_path, effective_xy, ocr, local_ocr_cache)
                if local_txt:
                    target = target.model_copy(update={"local_ocr": local_txt, "label": local_txt})

        # Noise detection for clearly redundant ineffective clicks
        if (
            noise_reason is None
            and not effect.effective
            and semantic == "world_walk"
            and idx > 0
            and enriched[-1].semantic_action == "world_walk"
            and (step.t_start_ms - steps[idx - 1].t_end_ms) <= 550
            and _xy_dist(step.game_xy, steps[idx - 1].game_xy) <= 24.0
        ):
            semantic = "noise_click"
            noise_reason = "duplicate_rapid_click"

        enriched.append(
            EnrichedStepRecord(
                step_idx=step.step_idx,
                raw_type=step.type,
                t_start_ms=step.t_start_ms,
                t_end_ms=step.t_end_ms,
                summary=step.summary,
                semantic_action=semantic,
                pre_frame_idx=pre_idx if pre_state is not None else None,
                post_frame_idx=post_idx if post_state is not None else None,
                verify_frame_idx=verify_idx,
                target=target,
                effect=effect,
                noise_reason=noise_reason,
            )
        )

    return enriched
