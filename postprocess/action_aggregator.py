"""Aggregate raw `events.jsonl` into high-level human-readable interaction steps (`steps.jsonl`).

Raw mouse trajectories and modifier transitions remain intact in `events.jsonl` for behavioral learning,
while `steps.jsonl` extracts clean semantic actions (`click`, `double_click`, `drag`, `scroll`, `hotkey`,
`key_press`, `bookmark`, `state`) for questline / daily workflow analysis.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from learning_center.schema import InputEvent, StepRecord

MODIFIER_KEYS = frozenset({"ctrl", "alt", "shift", "meta"})
STATE_EVENTS = frozenset({"pause", "resume", "window_lost", "window_restored", "roi_update"})


def load_events(events_path: Path) -> List[InputEvent]:
    events: List[InputEvent] = []
    if not events_path.exists():
        return events
    for line in events_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        events.append(InputEvent.model_validate(json.loads(text)))
    return events


def _xy_dist(a: Optional[List[int]], b: Optional[List[int]]) -> float:
    if not a or not b or len(a) < 2 or len(b) < 2:
        return 0.0
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _best_xy(ev: InputEvent) -> Optional[List[int]]:
    return ev.game_xy if ev.game_xy is not None else ev.wuying_xy


def _format_summary(step: StepRecord) -> str:
    if step.type == "click":
        coord = f"({step.game_xy[0]}, {step.game_xy[1]})" if step.game_xy else "(unknown)"
        return f"{step.button or 'left'} click @ {coord}"
    if step.type == "double_click":
        coord = f"({step.game_xy[0]}, {step.game_xy[1]})" if step.game_xy else "(unknown)"
        return f"{step.button or 'left'} double-click @ {coord}"
    if step.type == "drag":
        s = f"({step.game_xy[0]}, {step.game_xy[1]})" if step.game_xy else "(?)"
        e = f"({step.end_game_xy[0]}, {step.end_game_xy[1]})" if step.end_game_xy else "(?)"
        return f"{step.button or 'left'} drag {s} -> {e}"
    if step.type == "scroll":
        direction = "up" if (step.delta or 0) > 0 else "down"
        coord = f" @ ({step.game_xy[0]}, {step.game_xy[1]})" if step.game_xy else ""
        return f"scroll {direction} ({step.delta:+d}){coord}"
    if step.type == "hotkey":
        return "hotkey " + "+".join(step.keys)
    if step.type == "key_press":
        return f"key {step.key}"
    if step.type == "bookmark":
        return f"bookmark: {step.label or 'mark'}"
    return f"state: {step.label or ''}".strip()


def aggregate_events(
    events: List[InputEvent],
    *,
    drag_threshold_px: float = 28.0,
    drag_min_duration_ms: int = 120,
    double_click_ms: int = 380,
    double_click_dist_px: float = 10.0,
    scroll_merge_ms: int = 400,
) -> List[StepRecord]:
    """Convert raw `InputEvent` stream into ordered high-level `StepRecord` list."""
    raw_steps: List[StepRecord] = []
    open_buttons: Dict[str, InputEvent] = {}
    open_keys: Dict[str, InputEvent] = {}

    for ev in events:
        if ev.type == "mouse_move":
            continue

        if ev.type == "mouse_down" and ev.button:
            open_buttons[ev.button] = ev
            continue

        if ev.type == "mouse_up" and ev.button:
            down = open_buttons.pop(ev.button, None)
            if down is None:
                # Unpaired mouse_up (e.g. recording started while button held) -> emit simple click
                step = StepRecord(
                    step_idx=0,
                    type="click",
                    t_start_ms=ev.t_ms,
                    t_end_ms=ev.t_ms,
                    duration_ms=0,
                    frame_start=ev.frame_idx,
                    frame_end=ev.frame_idx,
                    button=ev.button,
                    game_xy=ev.game_xy,
                    wuying_xy=ev.wuying_xy,
                    in_game=ev.in_game,
                    event_seqs=[ev.seq],
                    pre_keyframe=ev.pre_keyframe,
                    post_keyframe=ev.post_keyframe,
                )
            else:
                dist = _xy_dist(_best_xy(down), _best_xy(ev))
                hold_ms = max(0, ev.t_ms - down.t_ms)
                is_drag = dist >= drag_threshold_px and hold_ms >= drag_min_duration_ms
                step = StepRecord(
                    step_idx=0,
                    type="drag" if is_drag else "click",
                    t_start_ms=down.t_ms,
                    t_end_ms=ev.t_ms,
                    duration_ms=hold_ms,
                    frame_start=down.frame_idx,
                    frame_end=ev.frame_idx,
                    button=ev.button,
                    game_xy=down.game_xy,
                    end_game_xy=ev.game_xy if is_drag else None,
                    wuying_xy=down.wuying_xy,
                    in_game=down.in_game,
                    event_seqs=[down.seq, ev.seq],
                    pre_keyframe=down.pre_keyframe or ev.pre_keyframe,
                    post_keyframe=ev.post_keyframe or down.post_keyframe,
                )
            raw_steps.append(step)
            continue

        if ev.type == "mouse_wheel":
            delta = int(ev.delta or 0)
            if (
                raw_steps
                and raw_steps[-1].type == "scroll"
                and (ev.t_ms - raw_steps[-1].t_end_ms) <= scroll_merge_ms
                and ((raw_steps[-1].delta or 0) * delta > 0)
            ):
                prev = raw_steps[-1]
                raw_steps[-1] = prev.model_copy(
                    update={
                        "t_end_ms": ev.t_ms,
                        "duration_ms": max(0, ev.t_ms - prev.t_start_ms),
                        "frame_end": ev.frame_idx,
                        "delta": (prev.delta or 0) + delta,
                        "count": prev.count + 1,
                        "event_seqs": [*prev.event_seqs, ev.seq],
                    }
                )
            else:
                raw_steps.append(
                    StepRecord(
                        step_idx=0,
                        type="scroll",
                        t_start_ms=ev.t_ms,
                        t_end_ms=ev.t_ms,
                        duration_ms=0,
                        frame_start=ev.frame_idx,
                        frame_end=ev.frame_idx,
                        game_xy=ev.game_xy,
                        wuying_xy=ev.wuying_xy,
                        in_game=ev.in_game,
                        delta=delta,
                        event_seqs=[ev.seq],
                    )
                )
            continue

        if ev.type == "key_down" and ev.key:
            if ev.key in MODIFIER_KEYS:
                continue
            open_keys[ev.key] = ev
            continue

        if ev.type == "key_up" and ev.key:
            if ev.key in MODIFIER_KEYS:
                continue
            down = open_keys.pop(ev.key, None)
            if down is None:
                continue
            mods = [m for m in down.mods if m != ev.key]
            is_hotkey = bool(mods)
            raw_steps.append(
                StepRecord(
                    step_idx=0,
                    type="hotkey" if is_hotkey else "key_press",
                    t_start_ms=down.t_ms,
                    t_end_ms=ev.t_ms,
                    duration_ms=max(0, ev.t_ms - down.t_ms),
                    frame_start=down.frame_idx,
                    frame_end=ev.frame_idx,
                    key=down.key,
                    keys=[*mods, down.key] if is_hotkey and down.key else ([down.key] if down.key else []),
                    event_seqs=[down.seq, ev.seq],
                    pre_keyframe=down.pre_keyframe,
                    post_keyframe=down.post_keyframe,
                )
            )
            continue

        if ev.type == "bookmark":
            raw_steps.append(
                StepRecord(
                    step_idx=0,
                    type="bookmark",
                    t_start_ms=ev.t_ms,
                    t_end_ms=ev.t_ms,
                    duration_ms=0,
                    frame_start=ev.frame_idx,
                    frame_end=ev.frame_idx,
                    label=ev.label or "bookmark",
                    event_seqs=[ev.seq],
                    pre_keyframe=ev.pre_keyframe,
                )
            )
            continue

        if ev.type in STATE_EVENTS:
            label = ev.type if not ev.label else f"{ev.type}:{ev.label}"
            if ev.type == "roi_update" and ev.roi:
                label = f"roi_update:{ev.roi}"
            raw_steps.append(
                StepRecord(
                    step_idx=0,
                    type="state",
                    t_start_ms=ev.t_ms,
                    t_end_ms=ev.t_ms,
                    duration_ms=0,
                    frame_start=ev.frame_idx,
                    frame_end=ev.frame_idx,
                    label=label,
                    event_seqs=[ev.seq],
                )
            )

    # Flush any unclosed key_down (e.g. session stopped while a key was held)
    for down in sorted(open_keys.values(), key=lambda e: e.seq):
        mods = [m for m in down.mods if m != down.key]
        is_hotkey = bool(mods)
        raw_steps.append(
            StepRecord(
                step_idx=0,
                type="hotkey" if is_hotkey else "key_press",
                t_start_ms=down.t_ms,
                t_end_ms=down.t_ms,
                duration_ms=0,
                frame_start=down.frame_idx,
                frame_end=down.frame_idx,
                key=down.key,
                keys=[*mods, down.key] if is_hotkey and down.key else ([down.key] if down.key else []),
                event_seqs=[down.seq],
                pre_keyframe=down.pre_keyframe,
                post_keyframe=down.post_keyframe,
            )
        )

    raw_steps.sort(key=lambda s: (s.t_start_ms, s.event_seqs[0] if s.event_seqs else 0))

    # Merge rapid same-button nearby clicks into double_click
    merged: List[StepRecord] = []
    for step in raw_steps:
        if (
            step.type == "click"
            and merged
            and merged[-1].type == "click"
            and merged[-1].button == step.button
            and (step.t_start_ms - merged[-1].t_end_ms) <= double_click_ms
            and _xy_dist(merged[-1].game_xy or merged[-1].wuying_xy, step.game_xy or step.wuying_xy)
            <= double_click_dist_px
        ):
            prev = merged[-1]
            merged[-1] = prev.model_copy(
                update={
                    "type": "double_click",
                    "t_end_ms": step.t_end_ms,
                    "duration_ms": max(0, step.t_end_ms - prev.t_start_ms),
                    "frame_end": step.frame_end,
                    "count": 2,
                    "event_seqs": [*prev.event_seqs, *step.event_seqs],
                    "post_keyframe": step.post_keyframe or prev.post_keyframe,
                }
            )
        else:
            merged.append(step)

    final_steps: List[StepRecord] = []
    for idx, step in enumerate(merged, 1):
        updated = step.model_copy(update={"step_idx": idx})
        updated = updated.model_copy(update={"summary": _format_summary(updated)})
        final_steps.append(updated)
    return final_steps


def write_steps_jsonl(steps: List[StepRecord], out_path: Path) -> Path:
    lines = [json.dumps(s.model_dump(exclude_none=True), ensure_ascii=False) for s in steps]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path
