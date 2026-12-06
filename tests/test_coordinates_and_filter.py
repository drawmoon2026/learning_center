"""Offline tests for Wuying->game coordinate mapping, ROI cropping, and host input filtering."""
from __future__ import annotations

import numpy as np

from learning_center.recorder.host_input_hook import (
    HostEventFilter,
    RawHookEvent,
    WM_KEYDOWN,
    WM_KEYUP,
    WM_LBUTTONDOWN,
    WM_LBUTTONUP,
    WM_MOUSEMOVE,
    WM_MOUSEWHEEL,
    WindowProbeResult,
    map_wuying_to_game,
    vk_to_name,
)
from learning_center.recorder.wuying_capture import (
    FrameRingBuffer,
    GameRoiTracker,
    WuyingFrameCapture,
    crop_bgr_with_padding,
)


def _probe(
    *,
    target_hwnd: int = 1001,
    fg_hwnd: int = 1001,
    point_root_hwnd: int | None = 1001,
    visible: bool = True,
    iconic: bool = False,
    client_size=(1920, 1009),
    wuying_xy=(500, 300),
) -> WindowProbeResult:
    return WindowProbeResult(
        target_visible=visible,
        target_iconic=iconic,
        foreground_hwnd=fg_hwnd,
        point_root_hwnd=point_root_hwnd,
        client_size=client_size,
        wuying_xy=wuying_xy,
    )


def test_map_wuying_to_game_offset_scale_and_bounds():
    roi = (348, 116, 1024, 768)
    xy, in_game = map_wuying_to_game((348 + 494, 116 + 340), roi)
    assert xy == (494, 340)
    assert in_game is True

    # Outside game client ROI (on Wuying desktop margin)
    xy_out, in_game_out = map_wuying_to_game((100, 50), roi)
    assert xy_out == (-248, -66)
    assert in_game_out is False

    # Scaled ROI (e.g., 512x384 window scaled to 1024x768)
    xy_scaled, in_scaled = map_wuying_to_game((100 + 256, 50 + 192), (100, 50, 512, 384))
    assert xy_scaled == (512, 384)
    assert in_scaled is True

    # Missing ROI
    assert map_wuying_to_game((500, 500), None) == (None, False)


def test_crop_bgr_with_padding_handles_in_bounds_and_partial_oob():
    img = np.full((200, 300, 3), 120, dtype=np.uint8)
    crop = crop_bgr_with_padding(img, (10, 20, 100, 80))
    assert crop.shape == (80, 100, 3)
    assert int(crop[0, 0, 0]) == 120

    # Partially out of bounds
    oob = crop_bgr_with_padding(img, (-10, 150, 60, 80))
    assert oob.shape == (80, 60, 3)
    assert int(oob[0, 0, 0]) == 0
    assert int(oob[0, 15, 0]) == 120
    assert int(oob[70, 15, 0]) == 0


def test_filter_drops_other_windows_occluded_and_paused_events():
    start_ns = 1_000_000_000
    flt = HostEventFilter(
        target_hwnd=1001,
        start_mono_ns=start_ns,
        get_game_roi=lambda: (348, 116, 1024, 768),
    )

    # 1) Keyboard typed in another app (fg_hwnd != 1001) -> strictly dropped
    ev, hk = flt.process(
        RawHookEvent(kind="key", msg=WM_KEYDOWN, mono_ns=start_ns + 10_000_000, vk=ord("E")),
        _probe(fg_hwnd=9999),
    )
    assert ev is None and hk is None

    # 2) Mouse over occluded window (point_root_hwnd != 1001) -> strictly dropped
    ev, hk = flt.process(
        RawHookEvent(kind="mouse", msg=WM_LBUTTONDOWN, mono_ns=start_ns + 20_000_000),
        _probe(fg_hwnd=1001, point_root_hwnd=8888, wuying_xy=(400, 200)),
    )
    assert ev is None and hk is None

    # 3) Mouse inside target Wuying window -> recorded with dual coordinates
    ev, hk = flt.process(
        RawHookEvent(kind="mouse", msg=WM_LBUTTONDOWN, mono_ns=start_ns + 30_000_000),
        _probe(wuying_xy=(348 + 120, 116 + 240)),
    )
    assert ev is not None
    assert ev.type == "mouse_down"
    assert ev.button == "left"
    assert ev.wuying_xy == (468, 356)
    assert ev.game_xy == (120, 240)
    assert ev.in_game is True

    # 4) Paused state drops normal clicks/keys, but control hotkey still triggers
    flt.paused = True
    ev, hk = flt.process(
        RawHookEvent(kind="mouse", msg=WM_LBUTTONUP, mono_ns=start_ns + 40_000_000),
        _probe(wuying_xy=(348 + 120, 116 + 240)),
    )
    assert ev is None and hk is None

    # Press Ctrl + Shift + F9 (pause toggle) even while paused and unfocused
    _, hk1 = flt.process(
        RawHookEvent(kind="key", msg=WM_KEYDOWN, mono_ns=start_ns + 50_000_000, vk=0xA2),
        _probe(fg_hwnd=9999),
    )
    _, hk2 = flt.process(
        RawHookEvent(kind="key", msg=WM_KEYDOWN, mono_ns=start_ns + 55_000_000, vk=0xA0),
        _probe(fg_hwnd=9999),
    )
    ev3, hk3 = flt.process(
        RawHookEvent(kind="key", msg=WM_KEYDOWN, mono_ns=start_ns + 60_000_000, vk=0x78),  # F9
        _probe(fg_hwnd=9999),
    )
    assert hk1 is None and hk2 is None
    assert ev3 is None and hk3 == "pause"


def test_mouse_move_throttling_and_wheel_delta():
    start_ns = 0
    flt = HostEventFilter(
        target_hwnd=1001,
        start_mono_ns=start_ns,
        get_game_roi=lambda: (0, 0, 1024, 768),
        move_min_interval_ms=20,
        move_min_dist_px=2,
    )

    e1, _ = flt.process(
        RawHookEvent(kind="mouse", msg=WM_MOUSEMOVE, mono_ns=10_000_000),
        _probe(wuying_xy=(100, 100)),
    )
    # Too soon (5ms later) -> dropped
    e2, _ = flt.process(
        RawHookEvent(kind="mouse", msg=WM_MOUSEMOVE, mono_ns=15_000_000),
        _probe(wuying_xy=(120, 100)),
    )
    # After 25ms but only 1px move -> dropped
    e3, _ = flt.process(
        RawHookEvent(kind="mouse", msg=WM_MOUSEMOVE, mono_ns=35_000_000),
        _probe(wuying_xy=(101, 100)),
    )
    # After 30ms and 10px move -> accepted
    e4, _ = flt.process(
        RawHookEvent(kind="mouse", msg=WM_MOUSEMOVE, mono_ns=40_000_000),
        _probe(wuying_xy=(110, 100)),
    )
    assert e1 is not None and e2 is None and e3 is None and e4 is not None
    assert flt.dropped_moves == 2

    # Wheel scroll down (-120 in high word = 0xFF88 << 16)
    e_wheel, _ = flt.process(
        RawHookEvent(kind="mouse", msg=WM_MOUSEWHEEL, mono_ns=50_000_000, mouse_data=(0xFF88 << 16)),
        _probe(wuying_xy=(110, 100)),
    )
    assert e_wheel is not None
    assert e_wheel.type == "mouse_wheel"
    assert e_wheel.delta == -1
    assert vk_to_name(0x70) == "f1"
    assert vk_to_name(0x09) == "tab"


def test_wuying_capture_preserves_empty_ring_buffer_instance():
    """Regression: empty FrameRingBuffer has len==0 (falsy); must not be replaced by a new buffer."""
    shared_ring = FrameRingBuffer(maxlen=16)
    assert len(shared_ring) == 0
    cap = WuyingFrameCapture(
        {"hwnd": 1234, "pid": 5678, "title": "黄金款Plus", "width": 1920, "height": 1009},
        ring_buffer=shared_ring,
    )
    assert cap.ring_buffer is shared_ring


def test_game_roi_tracker_uses_fast_local_search_without_full_scan(tmp_path):
    """After initial anchor lock, small window shifts are tracked via fast local patch (<2ms)."""
    import cv2

    rng = np.random.default_rng(42)
    tpl = rng.integers(0, 255, size=(24, 24, 3), dtype=np.uint8)
    tpl_path = tmp_path / "anchor.png"
    ok, buf = cv2.imencode(".png", tpl)
    assert ok
    tpl_path.write_bytes(buf.tobytes())

    frame1 = np.zeros((300, 400, 3), dtype=np.uint8)
    frame1[40:64, 50:74] = tpl
    tracker = GameRoiTracker(
        template_path=tpl_path,
        client_offset=(0, 50),
        client_size=(200, 150),
        local_search_radius=32,
    )
    roi1, conf1 = tracker.locate(frame1, allow_full_search=True)
    assert roi1 == (50, 90, 200, 150) and conf1 is not None and conf1 > 0.99

    # Move anchor by (+10, +8) within local_search_radius -> must succeed even with allow_full_search=False
    frame2 = np.zeros((300, 400, 3), dtype=np.uint8)
    frame2[48:72, 60:84] = tpl
    roi2, conf2 = tracker.locate(frame2, allow_full_search=False)
    assert roi2 == (60, 98, 200, 150) and conf2 is not None and conf2 > 0.99


def test_ring_buffer_causal_post_never_picks_earlier_frame():
    """nearest_at_or_after must never select a frame earlier than the event timestamp."""
    from learning_center.recorder.wuying_capture import BufferedFrame

    buf = FrameRingBuffer(maxlen=10)
    dummy = np.zeros((16, 16, 3), dtype=np.uint8)
    buf.push(BufferedFrame(frame_idx=0, t_ms=100, wall_ts=1.0, bgr=dummy, roi=None, captured_t_ms=95))
    buf.push(BufferedFrame(frame_idx=1, t_ms=200, wall_ts=1.1, bgr=dummy, roi=None, captured_t_ms=195))

    # Event happened at t=500ms; only older frames exist -> must return None (no causal inversion)
    assert buf.nearest_at_or_after(target_t_ms=850, min_t_ms=500) is None

    # Once a frame at t=700ms arrives -> selects frame 2 (>= 500ms)
    buf.push(BufferedFrame(frame_idx=2, t_ms=700, wall_ts=1.7, bgr=dummy, roi=None, captured_t_ms=690))
    picked = buf.nearest_at_or_after(target_t_ms=850, min_t_ms=500)
    assert picked is not None and picked.frame_idx == 2 and picked.captured_t_ms == 690
