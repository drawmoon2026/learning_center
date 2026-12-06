"""L3 Episode Segmenter: fold 2,000+ raw steps & passive gaps into semantic workflow episodes.

Includes:
- Temporal mode clustering to denoise single-frame OCR quest title typos.
- Confirmed multi-quest active chapter rule (clicked > changed > first entry > carry-over on occlusion).
- Passive gap classification (`auto_battle` / `auto_walk` / `wait_or_cutscene`) from sparse video probes.
- Automatic `needs_vlm_review` flagging for low-confidence or unknown modal episodes.
"""
from __future__ import annotations

import math
from collections import Counter
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

from learning_center.loader import SessionBundle
from learning_center.parser.schema import (
    EnrichedStepRecord,
    EpisodeKind,
    EpisodeRecord,
    FrameStateRecord,
    LocationState,
)
from learning_center.schema import StepRecord

_NON_QUEST_TITLE_NOISE = frozenset(
    {
        "任务追踪",
        "战斗",
        "保护",
        "法术",
        "道具",
        "防御",
        "逃跑",
        "召唤",
        "人物属性",
        "梦幻精灵",
        "等级",
        "确认",
        "取消",
        "地图",
        "决战",
    }
)
_BODY_FRAGMENT_PREFIXES = (
    "使用",
    "更用",
    "找到",
    "寻找",
    "前往",
    "快速",
    "共速",
    "再与",
    "就可以",
    "将",
    "已的",
    "下任",
    "任务指",
    "提祖师",
    "注沉船",
    "每质",
    "打开",
    "认识",
    "请",
)


def _clean_quest_title(raw: str) -> str:
    txt = (raw or "").strip()
    txt = txt.strip("◆·•[]【】()（）:：。， ")
    if len(txt) < 2 or len(txt) > 10:
        return ""
    if txt in _NON_QUEST_TITLE_NOISE:
        return ""
    # Reject lines with digits, parentheses, ASCII hotkeys (e.g. ALT+Q), or sentence punctuation
    if any(ch.isdigit() or ch in ("(", ")", "（", "）", "。", "，", "、", "+", ":") for ch in txt):
        return ""
    if any(txt.startswith(pref) for pref in _BODY_FRAGMENT_PREFIXES):
        return ""
    han = sum(1 for c in txt if "\u4e00" <= c <= "\u9fff")
    if han < 2 or (han / max(1, len(txt))) < 0.7:
        return ""
    if txt.startswith("导-"):
        txt = "引导-" + txt[2:]
    return txt


def build_quest_title_normalizer(
    frame_states: Dict[int, FrameStateRecord],
) -> Dict[str, str]:
    """Temporal mode clustering: map noisy OCR variants to their canonical quest title."""
    counts: Counter[str] = Counter()
    visible_frames = 0
    for fs in frame_states.values():
        if not fs.quest_tracker.visible:
            continue
        visible_frames += 1
        for entry in fs.quest_tracker.entries:
            cleaned = _clean_quest_title(entry.title)
            if cleaned:
                counts[cleaned] += 1

    # Process from most frequent / longer titles down so canonical forms become cluster roots
    ordered = sorted(counts.keys(), key=lambda s: (counts[s] * (1.0 + 0.18 * len(s)), len(s)), reverse=True)
    roots: List[str] = []
    root_support: Counter[str] = Counter()
    raw_map: Dict[str, str] = {}

    for title in ordered:
        matched_root: Optional[str] = None
        for root in roots:
            # Substring truncation match (e.g. "的鬼魂" / "人的鬼魂" -> "商人的鬼魂")
            if len(title) >= 2 and (title in root or root in title):
                if len(root) >= len(title):
                    matched_root = root
                    break
            # Fuzzy single/two-char typo match (e.g. "古菱的金莲" / "枯菱的金莲" -> "枯萎的金莲")
            if abs(len(title) - len(root)) <= 2:
                ratio = SequenceMatcher(None, title, root).ratio()
                if ratio >= 0.56:
                    matched_root = root
                    break
        if matched_root is not None:
            raw_map[title] = matched_root
            root_support[matched_root] += counts[title]
        else:
            roots.append(title)
            raw_map[title] = title
            root_support[title] += counts[title]

    # Drop one-off OCR body fragments on long sessions while keeping all titles in short unit tests
    min_support = 1 if visible_frames < 40 else max(8, int(visible_frames * 0.015))
    valid_roots = {r for r, sup in root_support.items() if sup >= min_support}
    return {k: v for k, v in raw_map.items() if v in valid_roots}


def _norm_title(raw: str, title_map: Dict[str, str]) -> str:
    cleaned = _clean_quest_title(raw)
    if not cleaned:
        return ""
    if cleaned in title_map:
        return title_map[cleaned]
    for k, v in title_map.items():
        if cleaned in k or SequenceMatcher(None, cleaned, k).ratio() >= 0.65:
            return v
    return "" if title_map else cleaned


def _step_to_episode_kind(
    estep: EnrichedStepRecord,
    pre_state: Optional[FrameStateRecord],
) -> Optional[EpisodeKind]:
    sa = estep.semantic_action
    if sa == "noise_click":
        return None
    if sa in ("dialog_select", "dialog_advance", "npc_interact"):
        return "npc_dialog"
    if sa in ("world_walk", "minimap_click", "quest_link_click"):
        return "navigate"
    if sa == "battle_cmd":
        return "battle"
    if sa == "bag_item_use":
        return "inventory_op"
    if sa == "panel_toggle":
        lbl = estep.target.label
        if lbl == "minimap":
            return "navigate"
        if lbl == "bag":
            return "inventory_op"
        if lbl == "give_panel":
            return "shop_or_give"
        return "panel_op"
    if sa == "panel_click":
        if estep.target.region in ("bag_panel", "bag_grid"):
            return "inventory_op"
        if pre_state and pre_state.ui_mode in ("shop", "give"):
            return "shop_or_give"
        return "panel_op"
    if sa == "hotkey_skill":
        if pre_state and pre_state.ui_mode == "battle":
            return "battle"
        return "panel_op"
    if pre_state and pre_state.ui_mode == "modal":
        return "unknown_modal"
    if pre_state and pre_state.ui_mode == "battle":
        return "battle"
    if pre_state and pre_state.ui_mode in ("shop", "give"):
        return "shop_or_give"
    if sa in ("bookmark", "state_event"):
        return None
    return "unknown_modal" if (pre_state and pre_state.ui_mode == "unknown") else "panel_op"


def _dist_loc(a: Optional[LocationState], b: Optional[LocationState]) -> float:
    if not a or not b:
        return 0.0
    if a.scene != b.scene:
        return 999.0
    if not a.coords or not b.coords or len(a.coords) < 2 or len(b.coords) < 2:
        return 0.0
    return math.hypot(a.coords[0] - b.coords[0], a.coords[1] - b.coords[1])


def _select_evidence_frames(
    step_objs: List[StepRecord],
    max_frames: int = 4,
) -> List[str]:
    candidates: List[str] = []
    for s in step_objs:
        if s.pre_keyframe and s.pre_keyframe not in candidates:
            candidates.append(s.pre_keyframe)
        if s.post_keyframe and s.post_keyframe not in candidates:
            candidates.append(s.post_keyframe)
    if len(candidates) <= max_frames:
        return candidates
    # Pick evenly spaced indices including first and last
    picks = [0]
    if max_frames > 2:
        step = (len(candidates) - 1) / (max_frames - 1)
        for i in range(1, max_frames - 1):
            picks.append(int(round(i * step)))
    picks.append(len(candidates) - 1)
    return list(dict.fromkeys(candidates[p] for p in picks))


def _summarize_episode(
    ep_id: str,
    kind: EpisodeKind,
    esteps: List[EnrichedStepRecord],
    raw_steps_map: Dict[int, StepRecord],
    frame_states: Dict[int, FrameStateRecord],
    active_quest: str,
    side_quests: List[str],
) -> EpisodeRecord:
    first = esteps[0]
    last = esteps[-1]
    start_state = frame_states.get(first.pre_frame_idx) if first.pre_frame_idx is not None else None
    end_idx = last.verify_frame_idx or last.post_frame_idx or last.pre_frame_idx
    end_state = frame_states.get(end_idx) if end_idx is not None else None
    start_loc = start_state.location if start_state else None
    end_loc = end_state.location if end_state else start_loc

    raw_objs = [raw_steps_map[e.step_idx] for e in esteps if e.step_idx in raw_steps_map]
    evidence = _select_evidence_frames(raw_objs, max_frames=4)
    confs = [e.target.confidence for e in esteps if e.target.confidence > 0]
    avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.5

    payload: Dict[str, object] = {"step_count": len(esteps)}
    title = f"{kind} ({len(esteps)}步)"
    needs_review = False

    if kind == "npc_dialog":
        speakers: Counter[str] = Counter()
        turns: List[Dict[str, object]] = []
        for e in esteps:
            st = frame_states.get(e.pre_frame_idx) if e.pre_frame_idx is not None else None
            spk = (st.dialog.speaker if st and st.dialog else "") or (
                e.target.label if e.semantic_action == "npc_interact" else ""
            )
            if spk:
                speakers[spk] += 1
            if e.semantic_action == "dialog_select":
                turns.append(
                    {
                        "step_idx": e.step_idx,
                        "speaker": spk,
                        "chosen_option": e.target.label,
                        "text": (st.dialog.text[:120] if st and st.dialog else ""),
                    }
                )
            elif e.semantic_action == "npc_interact":
                turns.append({"step_idx": e.step_idx, "speaker": spk, "action": "open_dialog"})
        main_npc = speakers.most_common(1)[0][0] if speakers else "未知NPC"
        chosen = [t["chosen_option"] for t in turns if t.get("chosen_option")]
        payload = {"npc": main_npc, "turns": turns, "chosen_options": chosen}
        if chosen:
            title = f"对话 {main_npc} → {' / '.join(str(c) for c in chosen[:2])}"
        else:
            title = f"对话 {main_npc}（{len(esteps)}步）"
        if main_npc == "未知NPC" and not chosen and len(esteps) >= 3:
            needs_review = True
            payload["reason"] = "unidentified_npc_dialog"

    elif kind == "navigate":
        scenes_crossed: List[str] = []
        methods: Counter[str] = Counter()
        for e in esteps:
            methods[e.semantic_action] += 1
            for fi in (e.pre_frame_idx, e.post_frame_idx, e.verify_frame_idx):
                if fi is not None and fi in frame_states and frame_states[fi].location:
                    sc = frame_states[fi].location.scene
                    if sc and (not scenes_crossed or scenes_crossed[-1] != sc):
                        scenes_crossed.append(sc)
        main_method = methods.most_common(1)[0][0] if methods else "world_walk"
        payload = {
            "method": main_method,
            "scenes_crossed": scenes_crossed,
            "step_count": len(esteps),
        }
        s_txt = f"{start_loc.scene}{start_loc.coords or ''}" if start_loc else "?"
        e_txt = f"{end_loc.scene}{end_loc.coords or ''}" if end_loc else "?"
        if len(scenes_crossed) > 1:
            title = f"跨图移动 {' → '.join(scenes_crossed)}"
        else:
            title = f"寻路移动 {s_txt} → {e_txt}"

    elif kind == "battle":
        payload = {
            "auto_battle": False,
            "manual_steps": [e.step_idx for e in esteps],
            "outcome": "completed",
        }
        sc = start_loc.scene if start_loc else "未知场景"
        title = f"{sc} 战斗操作（{len(esteps)}步）"

    elif kind == "inventory_op":
        cells = [e.target.grid_cell for e in esteps if e.target.grid_cell is not None]
        ocrs = [e.target.local_ocr for e in esteps if e.target.local_ocr]
        payload = {
            "panel": "bag",
            "grid_cells": cells,
            "local_ocrs": ocrs[:8],
            "step_count": len(esteps),
            "items": [],  # Reserved for future fine-grained item catalog extraction
        }
        title = f"背包操作（{len(cells) or len(esteps)}次交互）"

    elif kind == "panel_op":
        panels = list(dict.fromkeys(e.target.label for e in esteps if e.target.label))
        levels = []
        for e in esteps:
            for fi in (e.pre_frame_idx, e.post_frame_idx):
                st = frame_states.get(fi) if fi is not None else None
                if st and st.char_stats and st.char_stats.level is not None:
                    levels.append(st.char_stats.level)
        payload = {
            "panels": panels[:5],
            "level_before": levels[0] if levels else None,
            "level_after": levels[-1] if levels else None,
            "step_count": len(esteps),
            "details": {},  # Reserved for future fine-grained attribute/skill extraction
        }
        panel_label = "/".join(panels[:2]) if panels else "界面面板"
        lvl_note = f" (Lv.{levels[-1]})" if levels else ""
        title = f"面板操作 {panel_label}{lvl_note}"

    elif kind == "shop_or_give":
        payload = {"step_count": len(esteps)}
        title = f"商店/给予交互（{len(esteps)}步）"

    elif kind == "unknown_modal":
        payload = {"step_count": len(esteps), "reason": "unrecognized_modal_or_state"}
        title = f"未知弹窗/界面交互（{len(esteps)}步）"
        needs_review = True

    if avg_conf < 0.55:
        needs_review = True

    return EpisodeRecord(
        episode_id=ep_id,
        kind=kind,
        title=title,
        t_start_ms=first.t_start_ms,
        t_end_ms=last.t_end_ms,
        duration_ms=max(0, last.t_end_ms - first.t_start_ms),
        step_range=[first.step_idx, last.step_idx],
        start_location=start_loc,
        end_location=end_loc,
        active_quest=active_quest,
        side_quests=list(side_quests),
        payload=payload,
        evidence_frames=evidence,
        confidence=avg_conf,
        needs_vlm_review=needs_review,
    )


def _build_passive_gap_episode(
    ep_id: str,
    prev_step: EnrichedStepRecord,
    next_step: EnrichedStepRecord,
    prev_raw: Optional[StepRecord],
    next_raw: Optional[StepRecord],
    gap_probes: List[FrameStateRecord],
    frame_states: Dict[int, FrameStateRecord],
    active_quest: str,
    side_quests: List[str],
) -> EpisodeRecord:
    dur_ms = max(0, next_step.t_start_ms - prev_step.t_end_ms)
    start_state = frame_states.get(prev_step.post_frame_idx or prev_step.pre_frame_idx or -1)
    end_state = frame_states.get(next_step.pre_frame_idx or -1)
    start_loc = start_state.location if start_state else None
    end_loc = end_state.location if end_state else None

    battle_probes = [p for p in gap_probes if p.ui_mode == "battle" or "battle" in p.active_panels]
    auto_battle_flag = any("auto_battle_float" in p.active_panels for p in gap_probes) or (
        start_state is not None and "auto_battle_float" in start_state.active_panels
    )
    triggered_battle = (
        "entered_battle" in prev_step.effect.changes
        or "战斗" in prev_step.target.label
        or (start_state is not None and start_state.ui_mode == "battle")
    )

    scenes_crossed: List[str] = []
    for st in ([start_state] if start_state else []) + gap_probes + ([end_state] if end_state else []):
        if st and st.location and st.location.scene:
            if not scenes_crossed or scenes_crossed[-1] != st.location.scene:
                scenes_crossed.append(st.location.scene)

    moved = _dist_loc(start_loc, end_loc)
    evidence: List[str] = []
    if prev_raw and prev_raw.pre_keyframe:
        evidence.append(prev_raw.pre_keyframe)
    if next_raw and next_raw.pre_keyframe and next_raw.pre_keyframe not in evidence:
        evidence.append(next_raw.pre_keyframe)

    if battle_probes or triggered_battle:
        sc = (start_loc.scene if start_loc else "") or (scenes_crossed[0] if scenes_crossed else "未知场景")
        outcome = "returned_to_world" if (end_state and end_state.ui_mode != "battle") else "in_battle"
        return EpisodeRecord(
            episode_id=ep_id,
            kind="battle",
            title=f"{sc} 自动战斗（{dur_ms / 1000:.1f}s）",
            t_start_ms=prev_step.t_end_ms,
            t_end_ms=next_step.t_start_ms,
            duration_ms=dur_ms,
            step_range=None,
            trigger_step_idx=prev_step.step_idx,
            start_location=start_loc,
            end_location=end_loc,
            active_quest=active_quest,
            side_quests=list(side_quests),
            payload={
                "auto_battle": True,
                "auto_battle_widget": auto_battle_flag,
                "battle_probe_frames": len(battle_probes),
                "total_probe_frames": len(gap_probes),
                "manual_steps": [],
                "outcome": outcome,
            },
            evidence_frames=evidence,
            confidence=0.90 if battle_probes else 0.78,
            needs_vlm_review=False,
        )

    if len(scenes_crossed) > 1 or moved >= 8.0:
        title = (
            f"自动跨图寻路 {' → '.join(scenes_crossed)}（{dur_ms / 1000:.1f}s）"
            if len(scenes_crossed) > 1
            else f"自动寻路 {start_loc.scene if start_loc else ''}（{dur_ms / 1000:.1f}s）"
        )
        return EpisodeRecord(
            episode_id=ep_id,
            kind="navigate",
            title=title,
            t_start_ms=prev_step.t_end_ms,
            t_end_ms=next_step.t_start_ms,
            duration_ms=dur_ms,
            step_range=None,
            trigger_step_idx=prev_step.step_idx,
            start_location=start_loc,
            end_location=end_loc,
            active_quest=active_quest,
            side_quests=list(side_quests),
            payload={
                "method": "auto_walk",
                "scenes_crossed": scenes_crossed,
                "moved_dist": round(moved, 1),
                "probe_frames": len(gap_probes),
            },
            evidence_frames=evidence,
            confidence=0.85,
            needs_vlm_review=False,
        )

    return EpisodeRecord(
        episode_id=ep_id,
        kind="wait_or_cutscene",
        title=f"等待/过场（{dur_ms / 1000:.1f}s）",
        t_start_ms=prev_step.t_end_ms,
        t_end_ms=next_step.t_start_ms,
        duration_ms=dur_ms,
        step_range=None,
        trigger_step_idx=prev_step.step_idx,
        start_location=start_loc,
        end_location=end_loc,
        active_quest=active_quest,
        side_quests=list(side_quests),
        payload={"probe_frames": len(gap_probes)},
        evidence_frames=evidence,
        confidence=0.72,
        needs_vlm_review=(dur_ms >= 30_000 and not gap_probes),
    )


def segment_episodes(
    bundle: SessionBundle,
    frame_states: Dict[int, FrameStateRecord],
    enriched_steps: List[EnrichedStepRecord],
    *,
    gap_sec: float = 5.0,
) -> Tuple[List[EpisodeRecord], List[EnrichedStepRecord]]:
    """Segment L2 enriched steps + passive gaps into L3 `EpisodeRecord`s and backfill `episode_id`."""
    title_map = build_quest_title_normalizer(frame_states)
    raw_steps_map = {s.step_idx: s for s in bundle.steps}
    gap_ms = int(round(gap_sec * 1000))

    probe_list = sorted(
        (fs for fs in frame_states.values() if fs.source == "video_gap_probe"),
        key=lambda f: f.t_ms,
    )

    episodes: List[EpisodeRecord] = []
    updated_steps: List[EnrichedStepRecord] = [s.model_copy() for s in enriched_steps]
    step_to_pos = {s.step_idx: i for i, s in enumerate(updated_steps)}

    active_quest = ""
    side_quests: List[str] = []
    prev_visible_bodies: Dict[str, str] = {}

    cur_kind: Optional[EpisodeKind] = None
    cur_esteps: List[EnrichedStepRecord] = []
    cur_quest: str = ""
    cur_sides: List[str] = []
    cur_npc: str = ""

    def _flush_current() -> None:
        nonlocal cur_kind, cur_esteps, cur_quest, cur_sides, cur_npc
        if cur_kind is None or not cur_esteps:
            cur_kind, cur_esteps, cur_npc = None, [], ""
            return
        ep_id = f"ep_{len(episodes) + 1:03d}"
        ep = _summarize_episode(
            ep_id,
            cur_kind,
            cur_esteps,
            raw_steps_map,
            frame_states,
            cur_quest,
            cur_sides,
        )
        episodes.append(ep)
        for es in cur_esteps:
            updated_steps[step_to_pos[es.step_idx]].episode_id = ep_id
        cur_kind, cur_esteps, cur_npc = None, [], ""

    def _update_active_quest(estep: EnrichedStepRecord, state: Optional[FrameStateRecord]) -> None:
        nonlocal active_quest, side_quests, prev_visible_bodies
        # Priority 1: explicitly clicked a quest entry in quest tracker
        if estep.semantic_action == "quest_link_click" and estep.target.local_ocr:
            clicked_q = _norm_title(estep.target.local_ocr, title_map)
            if clicked_q:
                active_quest = clicked_q

        if state is None or not state.quest_tracker.visible:
            # Occluded by Alt+W / Alt+F / battle -> keep active_quest stable!
            return

        cur_entries: List[Tuple[str, str]] = []
        for entry in state.quest_tracker.entries:
            nt = _norm_title(entry.title, title_map)
            if nt:
                cur_entries.append((nt, entry.body[:36]))

        if not cur_entries:
            return

        # Priority 2: detect which quest newly appeared or materially changed body text (ignore 1-char OCR jitter)
        changed_title: Optional[str] = None
        for idx_q, (nt, body_sig) in enumerate(cur_entries):
            if nt not in prev_visible_bodies:
                # Prefer top-slot newly appearing quests over passive bottom side guides
                if idx_q == 0 or not active_quest:
                    changed_title = nt
                    break
            elif prev_visible_bodies[nt] and body_sig:
                sim = SequenceMatcher(None, prev_visible_bodies[nt], body_sig).ratio()
                if sim < 0.65 and idx_q == 0:
                    changed_title = nt
                    break

        if estep.semantic_action != "quest_link_click":
            if changed_title:
                active_quest = changed_title
            elif not active_quest or active_quest not in [t for t, _ in cur_entries]:
                # Priority 3: fallback to first entry in quest tracker
                active_quest = cur_entries[0][0]

        side_quests = [t for t, _ in cur_entries if t != active_quest]
        prev_visible_bodies = {t: b for t, b in cur_entries}

    prev_estep: Optional[EnrichedStepRecord] = None
    for estep in updated_steps:
        pre_state = frame_states.get(estep.pre_frame_idx) if estep.pre_frame_idx is not None else None

        # Check for long passive gap BEFORE processing this step
        if prev_estep is not None and (estep.t_start_ms - prev_estep.t_end_ms) >= gap_ms:
            _flush_current()
            gap_probes = [
                p for p in probe_list if prev_estep.t_end_ms < p.t_ms < estep.t_start_ms
            ]
            ep_id = f"ep_{len(episodes) + 1:03d}"
            gap_ep = _build_passive_gap_episode(
                ep_id,
                prev_estep,
                estep,
                raw_steps_map.get(prev_estep.step_idx),
                raw_steps_map.get(estep.step_idx),
                gap_probes,
                frame_states,
                active_quest,
                side_quests,
            )
            episodes.append(gap_ep)

        _update_active_quest(estep, pre_state)
        kind = _step_to_episode_kind(estep, pre_state)
        prev_estep = estep

        if kind is None:
            # Noise/bookmark/state step: keep current episode unbroken if close
            continue

        step_npc = ""
        if kind == "npc_dialog" and pre_state and pre_state.dialog and pre_state.dialog.speaker:
            step_npc = pre_state.dialog.speaker

        should_split = (
            cur_kind is None
            or kind != cur_kind
            or (cur_quest and active_quest and cur_quest != active_quest)
            or (kind == "npc_dialog" and cur_npc and step_npc and cur_npc != step_npc)
        )
        if should_split:
            _flush_current()
            cur_kind = kind
            cur_quest = active_quest
            cur_sides = list(side_quests)
            cur_npc = step_npc
        else:
            if not cur_npc and step_npc:
                cur_npc = step_npc
            if not cur_quest and active_quest:
                cur_quest = active_quest

        cur_esteps.append(estep)

    _flush_current()
    return (episodes, updated_steps)
