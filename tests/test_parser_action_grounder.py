"""Offline unit tests for L2 ActionGrounder: drag dual-check, delayed verification, and noise filtering."""
from __future__ import annotations

from pathlib import Path

from learning_center.loader import SessionBundle
from learning_center.parser.action_grounder import ground_session_steps
from learning_center.parser.schema import (
    DialogOption,
    DialogState,
    FrameStateRecord,
    LocationState,
    QuestEntry,
    QuestTrackerState,
)
from learning_center.schema import FrameRecord, SessionMeta, StepRecord


def _dummy_bundle(tmp_path: Path, steps: list[StepRecord]) -> SessionBundle:
    meta = SessionMeta(
        session_id="test_grounder",
        task_tag="test",
        started_at_iso="2026-12-06T12:00:00+08:00",
        window_title="黄金款Plus",
    )
    frames = [FrameRecord(frame_idx=i, t_ms=i * 100, wall_ts=1700000000.0 + i) for i in range(50)]
    return SessionBundle(session_dir=tmp_path, meta=meta, frames=frames, events=[], steps=steps)


def test_drag_ending_on_dialog_option_reclassified_as_dialog_select(tmp_path: Path):
    step = StepRecord(
        step_idx=7,
        type="drag",
        t_start_ms=14165,
        t_end_ms=14956,
        duration_ms=791,
        frame_start=10,
        frame_end=12,
        button="left",
        game_xy=[376, 378],
        end_game_xy=[227, 447],
        in_game=True,
        pre_keyframe="keyframes/f_000010.webp",
        post_keyframe="keyframes/f_000012.webp",
    )
    states = {
        10: FrameStateRecord(
            frame_idx=10,
            t_ms=14100,
            ui_mode="dialog",
            active_panels=["dialog"],
            location=LocationState(scene="建邺城", coords=[203, 24], confidence=1.0),
            dialog=DialogState(
                speaker="人族使者",
                text="欢迎来到梦幻西游",
                options=[
                    DialogOption(idx=0, text="主线任务", bbox=[200, 440, 80, 18]),
                    DialogOption(idx=1, text="我点错了", bbox=[200, 490, 80, 18]),
                ],
            ),
        ),
        12: FrameStateRecord(
            frame_idx=12,
            t_ms=15200,
            ui_mode="world",
            location=LocationState(scene="建邺城", coords=[203, 24], confidence=1.0),
        ),
    }

    enriched = ground_session_steps(_dummy_bundle(tmp_path, [step]), states)
    assert len(enriched) == 1
    es = enriched[0]
    assert es.semantic_action == "dialog_select"
    assert es.target.match_point == "end"
    assert es.target.region == "dialog_option"
    assert es.target.label == "主线任务"
    assert es.effect.effective and "dialog_closed" in es.effect.changes


def test_delayed_verification_recovers_cloud_rtt_lag(tmp_path: Path):
    # Step 1: Alt+E post frame (12) still shows world, but Step 2 pre frame (15) 900ms later shows bag!
    steps = [
        StepRecord(
            step_idx=1,
            type="hotkey",
            t_start_ms=1000,
            t_end_ms=1050,
            duration_ms=50,
            frame_start=10,
            frame_end=12,
            key="e",
            keys=["alt", "e"],
            pre_keyframe="keyframes/f_000010.webp",
            post_keyframe="keyframes/f_000012.webp",
        ),
        StepRecord(
            step_idx=2,
            type="click",
            t_start_ms=1900,
            t_end_ms=1960,
            duration_ms=60,
            frame_start=15,
            frame_end=17,
            button="right",
            game_xy=[560, 300],
            in_game=True,
            pre_keyframe="keyframes/f_000015.webp",
            post_keyframe="keyframes/f_000017.webp",
        ),
    ]
    states = {
        10: FrameStateRecord(frame_idx=10, t_ms=1000, ui_mode="world"),
        12: FrameStateRecord(frame_idx=12, t_ms=1150, ui_mode="world"),
        15: FrameStateRecord(frame_idx=15, t_ms=1900, ui_mode="bag", active_panels=["bag"]),
        17: FrameStateRecord(frame_idx=17, t_ms=2250, ui_mode="bag", active_panels=["bag"]),
    }

    enriched = ground_session_steps(_dummy_bundle(tmp_path, steps), states)
    assert enriched[0].semantic_action == "panel_toggle"
    assert enriched[0].target.label == "bag"
    assert enriched[0].verify_frame_idx == 15
    assert enriched[0].effect.effective and "panel_opened:bag" in enriched[0].effect.changes

    assert enriched[1].semantic_action == "bag_item_use"
    assert enriched[1].target.region == "bag_grid"
    assert enriched[1].target.grid_cell == [0, 1]


def test_quest_link_npc_interact_and_noise_filtering(tmp_path: Path):
    steps = [
        StepRecord(
            step_idx=1,
            type="click",
            t_start_ms=1000,
            t_end_ms=1050,
            duration_ms=50,
            frame_start=1,
            frame_end=2,
            button="left",
            game_xy=[930, 160],
            in_game=True,
            pre_keyframe="keyframes/f_000001.webp",
            post_keyframe="keyframes/f_000002.webp",
        ),
        StepRecord(
            step_idx=2,
            type="click",
            t_start_ms=2000,
            t_end_ms=2050,
            duration_ms=50,
            frame_start=3,
            frame_end=4,
            button="left",
            game_xy=[400, 350],
            in_game=True,
            pre_keyframe="keyframes/f_000003.webp",
            post_keyframe="keyframes/f_000004.webp",
        ),
        StepRecord(
            step_idx=3,
            type="click",
            t_start_ms=2300,
            t_end_ms=2350,
            duration_ms=50,
            frame_start=4,
            frame_end=5,
            button="left",
            game_xy=[405, 352],
            in_game=True,
            pre_keyframe="keyframes/f_000004.webp",
            post_keyframe="keyframes/f_000005.webp",
        ),
        StepRecord(
            step_idx=4,
            type="click",
            t_start_ms=3000,
            t_end_ms=3050,
            duration_ms=50,
            frame_start=6,
            frame_end=7,
            button="left",
            game_xy=[420, 300],
            in_game=True,
            pre_keyframe="keyframes/f_000006.webp",
            post_keyframe="keyframes/f_000007.webp",
        ),
    ]
    states = {
        1: FrameStateRecord(
            frame_idx=1,
            t_ms=1000,
            ui_mode="world",
            location=LocationState(scene="建邺城", coords=[186, 18], confidence=1.0),
            quest_tracker=QuestTrackerState(
                visible=True,
                entries=[QuestEntry(title="新手试炼", body="找人族使者", links=["人族使者"], bbox=[862, 134, 150, 52])],
            ),
        ),
        2: FrameStateRecord(
            frame_idx=2,
            t_ms=1350,
            ui_mode="world",
            location=LocationState(scene="建邺城", coords=[195, 22], confidence=1.0),
        ),
        3: FrameStateRecord(frame_idx=3, t_ms=2000, ui_mode="world", location=LocationState(scene="建邺城", coords=[195, 22])),
        4: FrameStateRecord(frame_idx=4, t_ms=2300, ui_mode="world", location=LocationState(scene="建邺城", coords=[195, 22])),
        5: FrameStateRecord(frame_idx=5, t_ms=2650, ui_mode="world", location=LocationState(scene="建邺城", coords=[195, 22])),
        6: FrameStateRecord(frame_idx=6, t_ms=3000, ui_mode="world", location=LocationState(scene="建邺城", coords=[203, 24])),
        7: FrameStateRecord(
            frame_idx=7,
            t_ms=3350,
            ui_mode="dialog",
            active_panels=["dialog"],
            dialog=DialogState(speaker="人族使者", text="你好"),
        ),
    }

    enriched = ground_session_steps(_dummy_bundle(tmp_path, steps), states)
    assert enriched[0].semantic_action == "quest_link_click"
    assert "新手试炼" in enriched[0].target.label
    assert enriched[0].effect.moved_dist > 5.0

    assert enriched[1].semantic_action == "world_walk"
    assert enriched[2].semantic_action == "noise_click"
    assert enriched[2].noise_reason == "duplicate_rapid_click"

    assert enriched[3].semantic_action == "npc_interact"
    assert enriched[3].target.label == "人族使者"
