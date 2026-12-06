"""Offline tests for aggregating raw events.jsonl into semantic steps."""
from __future__ import annotations

from learning_center.postprocess.action_aggregator import aggregate_events
from learning_center.schema import InputEvent


def test_aggregate_click_double_click_drag_scroll_hotkey_and_bookmark():
    events = [
        # Noise mouse move (ignored in steps)
        InputEvent(seq=0, t_ms=10, frame_idx=0, type="mouse_move", game_xy=[100, 100], in_game=True),
        # Rapid double-click at ~(494, 340)
        InputEvent(
            seq=1, t_ms=100, frame_idx=1, type="mouse_down", button="left",
            game_xy=[494, 340], in_game=True, pre_keyframe="keyframes/000001_pre.png",
        ),
        InputEvent(
            seq=2, t_ms=150, frame_idx=2, type="mouse_up", button="left",
            game_xy=[495, 340], in_game=True, post_keyframe="keyframes/000002_post.png",
        ),
        InputEvent(
            seq=3, t_ms=260, frame_idx=4, type="mouse_down", button="left",
            game_xy=[496, 341], in_game=True, pre_keyframe="keyframes/000003_pre.png",
        ),
        InputEvent(
            seq=4, t_ms=310, frame_idx=5, type="mouse_up", button="left",
            game_xy=[496, 341], in_game=True, post_keyframe="keyframes/000004_post.png",
        ),
        # Drag from (200, 200) -> (350, 220)
        InputEvent(
            seq=5, t_ms=1000, frame_idx=15, type="mouse_down", button="left",
            game_xy=[200, 200], in_game=True, pre_keyframe="keyframes/000005_pre.png",
        ),
        InputEvent(
            seq=6, t_ms=1300, frame_idx=20, type="mouse_up", button="left",
            game_xy=[350, 220], in_game=True, post_keyframe="keyframes/000006_post.png",
        ),
        # Two consecutive scroll downs -> merged into 1 scroll step
        InputEvent(seq=7, t_ms=1500, frame_idx=22, type="mouse_wheel", delta=-1, game_xy=[500, 400], in_game=True),
        InputEvent(seq=8, t_ms=1620, frame_idx=24, type="mouse_wheel", delta=-1, game_xy=[500, 400], in_game=True),
        # Hotkey Alt+E (bag)
        InputEvent(seq=9, t_ms=2000, frame_idx=30, type="key_down", key="alt", mods=["alt"]),
        InputEvent(
            seq=10, t_ms=2040, frame_idx=30, type="key_down", key="e", mods=["alt"],
            pre_keyframe="keyframes/000010_pre.png", post_keyframe="keyframes/000010_post.png",
        ),
        InputEvent(seq=11, t_ms=2110, frame_idx=31, type="key_up", key="e", mods=["alt"]),
        InputEvent(seq=12, t_ms=2150, frame_idx=32, type="key_up", key="alt", mods=[]),
        # Single key F9
        InputEvent(
            seq=13, t_ms=2500, frame_idx=37, type="key_down", key="f9", mods=[],
            pre_keyframe="keyframes/000013_pre.png", post_keyframe="keyframes/000013_post.png",
        ),
        InputEvent(seq=14, t_ms=2560, frame_idx=38, type="key_up", key="f9", mods=[]),
        # Bookmark
        InputEvent(
            seq=15, t_ms=3000, frame_idx=45, type="bookmark", label="bookmark_01",
            pre_keyframe="keyframes/000015_pre.png",
        ),
    ]

    steps = aggregate_events(events)
    assert [s.type for s in steps] == [
        "double_click",
        "drag",
        "scroll",
        "hotkey",
        "key_press",
        "bookmark",
    ]
    assert steps[0].pre_keyframe == "keyframes/000001_pre.png"
    assert steps[0].post_keyframe == "keyframes/000004_post.png"
    assert steps[0].count == 2

    assert steps[1].game_xy == [200, 200]
    assert steps[1].end_game_xy == [350, 220]

    assert steps[2].delta == -2 and steps[2].count == 2
    assert steps[3].keys == ["alt", "e"]
    assert steps[4].key == "f9"
    assert steps[5].label == "bookmark_01"


def test_fast_micro_slip_is_click_not_drag():
    """Fast hand-slip (20px in 50ms) should classify as click, not drag."""
    events = [
        InputEvent(seq=1, t_ms=100, frame_idx=1, type="mouse_down", button="left", game_xy=[400, 300], in_game=True),
        InputEvent(seq=2, t_ms=150, frame_idx=2, type="mouse_up", button="left", game_xy=[420, 300], in_game=True),
    ]
    steps = aggregate_events(events)
    assert len(steps) == 1
    assert steps[0].type == "click"
