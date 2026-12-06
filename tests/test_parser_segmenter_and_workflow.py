"""Offline unit tests for L3 EpisodeSegmenter and L4 WorkflowBuilder."""
from __future__ import annotations

from pathlib import Path

from learning_center.loader import SessionBundle
from learning_center.parser.action_grounder import ground_session_steps
from learning_center.parser.episode_segmenter import build_quest_title_normalizer, segment_episodes
from learning_center.parser.schema import (
    CharStatsState,
    DialogOption,
    DialogState,
    FrameStateRecord,
    LocationState,
    ParseStats,
    QuestEntry,
    QuestTrackerState,
)
from learning_center.parser.workflow_builder import build_workflow_report
from learning_center.schema import FrameRecord, SessionMeta, SessionStats, StepRecord


def test_temporal_mode_denoising_merges_noisy_quest_titles():
    states = {}
    noisy_titles = [
        "商人的鬼魂",
        "商人的鬼魂",
        "商人的鬼魂",
        "人的鬼魂",
        "的鬼魂",
        "枯萎的金莲",
        "枯萎的金莲",
        "枯萎的金莲",
        "古菱的金莲",
        "萎的金莲",
    ]
    for i, t in enumerate(noisy_titles):
        states[i] = FrameStateRecord(
            frame_idx=i,
            t_ms=i * 1000,
            quest_tracker=QuestTrackerState(visible=True, entries=[QuestEntry(title=t)]),
        )
    norm = build_quest_title_normalizer(states)
    assert norm["人的鬼魂"] == "商人的鬼魂"
    assert norm["的鬼魂"] == "商人的鬼魂"
    assert norm["古菱的金莲"] == "枯萎的金莲"
    assert norm["萎的金莲"] == "枯萎的金莲"


def test_multi_quest_chapters_occlusion_stability_and_passive_auto_battle(tmp_path: Path):
    steps = [
        # Step 1: Dialog triggering battle in 东海海底 during 商人的鬼魂
        StepRecord(
            step_idx=1,
            type="click",
            t_start_ms=10_000,
            t_end_ms=10_100,
            duration_ms=100,
            frame_start=1,
            frame_end=2,
            button="left",
            game_xy=[250, 415],
            in_game=True,
            pre_keyframe="keyframes/f_000001.webp",
            post_keyframe="keyframes/f_000002.webp",
        ),
        # 40s gap -> auto battle!
        # Step 2: Open Alt+W char panel (occludes quest tracker -> must NOT split chapter!)
        StepRecord(
            step_idx=2,
            type="hotkey",
            t_start_ms=50_000,
            t_end_ms=50_080,
            duration_ms=80,
            frame_start=10,
            frame_end=11,
            key="w",
            keys=["alt", "w"],
            pre_keyframe="keyframes/f_000010.webp",
            post_keyframe="keyframes/f_000011.webp",
        ),
        # Step 3: Walk in 长安城 -> new quest 长安城奇遇 + side quest 引导-学习技能
        StepRecord(
            step_idx=3,
            type="click",
            t_start_ms=53_000,
            t_end_ms=53_080,
            duration_ms=80,
            frame_start=12,
            frame_end=13,
            button="left",
            game_xy=[400, 300],
            in_game=True,
            pre_keyframe="keyframes/f_000012.webp",
            post_keyframe="keyframes/f_000013.webp",
        ),
    ]
    states = {
        1: FrameStateRecord(
            frame_idx=1,
            t_ms=10_000,
            ui_mode="dialog",
            active_panels=["dialog", "auto_battle_float"],
            location=LocationState(scene="东海海底", coords=[65, 8], confidence=1.0),
            quest_tracker=QuestTrackerState(
                visible=True,
                entries=[QuestEntry(title="商人的鬼魂", badge="战斗", body="挑战宝箱怪")],
            ),
            dialog=DialogState(
                speaker="宝箱怪",
                text="都是我的财宝",
                options=[DialogOption(idx=0, text="我看你是魔怔了！（战斗）", bbox=[200, 408, 220, 22])],
            ),
        ),
        2: FrameStateRecord(
            frame_idx=2,
            t_ms=10_500,
            ui_mode="battle",
            active_panels=["battle", "auto_battle_float"],
            location=LocationState(scene="东海海底", coords=[65, 8], confidence=1.0),
            quest_tracker=QuestTrackerState(visible=False, occluded_by="battle"),
        ),
        # Video gap probe during 40s battle
        5: FrameStateRecord(
            frame_idx=5,
            t_ms=25_000,
            source="video_gap_probe",
            ui_mode="battle",
            active_panels=["battle", "auto_battle_float"],
            location=LocationState(scene="东海海底", coords=[65, 8], confidence=1.0),
            quest_tracker=QuestTrackerState(visible=False, occluded_by="battle"),
        ),
        10: FrameStateRecord(
            frame_idx=10,
            t_ms=50_000,
            ui_mode="world",
            location=LocationState(scene="东海海底", coords=[65, 8], confidence=1.0),
            quest_tracker=QuestTrackerState(
                visible=True,
                entries=[QuestEntry(title="商人的鬼魂", body="回去看看")],
            ),
        ),
        11: FrameStateRecord(
            frame_idx=11,
            t_ms=50_400,
            ui_mode="char_panel",
            active_panels=["char_panel"],
            location=LocationState(scene="东海海底", coords=[65, 8], confidence=1.0),
            quest_tracker=QuestTrackerState(visible=False, occluded_by="char_panel"),
            char_stats=CharStatsState(level=29),
        ),
        12: FrameStateRecord(
            frame_idx=12,
            t_ms=53_000,
            ui_mode="world",
            location=LocationState(scene="长安城", coords=[312, 143], confidence=1.0),
            quest_tracker=QuestTrackerState(
                visible=True,
                entries=[
                    QuestEntry(title="长安城奇遇", body="前往国子监"),
                    QuestEntry(title="引导-学习技能", body="前往菩提祖师处"),
                ],
            ),
            char_stats=CharStatsState(level=30),
        ),
        13: FrameStateRecord(
            frame_idx=13,
            t_ms=53_500,
            ui_mode="world",
            location=LocationState(scene="长安城", coords=[330, 150], confidence=1.0),
            quest_tracker=QuestTrackerState(
                visible=True,
                entries=[
                    QuestEntry(title="长安城奇遇", body="前往国子监"),
                    QuestEntry(title="引导-学习技能", body="前往菩提祖师处"),
                ],
            ),
        ),
    }

    meta = SessionMeta(
        session_id="test_seg",
        task_tag="新号升级路线",
        started_at_iso="2026-12-06T12:00:00+08:00",
        window_title="黄金款Plus",
        stats=SessionStats(duration_ms=60_000),
    )
    bundle = SessionBundle(
        session_dir=tmp_path,
        meta=meta,
        frames=[FrameRecord(frame_idx=i, t_ms=i * 1000, wall_ts=1700000000.0 + i) for i in range(15)],
        events=[],
        steps=steps,
    )

    enriched = ground_session_steps(bundle, states)
    episodes, enriched = segment_episodes(bundle, states, enriched, gap_sec=5.0)
    report, episodes = build_workflow_report(bundle, states, episodes, ParseStats(total_steps=len(enriched)))

    kinds = [ep.kind for ep in episodes]
    assert kinds == ["npc_dialog", "battle", "panel_op", "navigate"]

    # Passive battle episode properly constructed from 40s gap
    battle_ep = episodes[1]
    assert battle_ep.step_range is None
    assert battle_ep.trigger_step_idx == 1
    assert battle_ep.payload["auto_battle"] is True
    assert battle_ep.duration_ms == 39_900

    # Chapters cleanly split into 商人的鬼魂 and 长安城奇遇 (occlusion did NOT create bogus chapter!)
    assert [ch.quest_title for ch in report.chapters] == ["商人的鬼魂", "长安城奇遇"]
    assert "引导-学习技能" in report.chapters[1].side_quests

    # Discovered entities aggregated cleanly
    assert [m.level for m in report.discovered_entities.level_milestones] == [29, 30]
    assert any(n.npc == "宝箱怪" and "我看你是魔怔了！（战斗）" in n.chosen_options for n in report.discovered_entities.npcs_interacted)
    assert any(t.from_scene == "东海海底" and t.to_scene == "长安城" for t in report.discovered_entities.scene_transitions)
