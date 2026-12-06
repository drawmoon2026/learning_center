"""Schema definitions and constants for learning_center sessions (schema_version=1)."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field

SCHEMA_VERSION = 1

DEFAULT_FPS = 15
DEFAULT_GAME_SIZE: Tuple[int, int] = (1024, 768)
DEFAULT_POST_KEYFRAME_DELAY_MS = 350
DEFAULT_MOUSE_MOVE_MIN_INTERVAL_MS = 20
DEFAULT_MOUSE_MOVE_MIN_DIST_PX = 2
DEFAULT_RING_BUFFER_FRAMES = 30
DEFAULT_KEYFRAME_FORMAT: Literal["webp", "png"] = "webp"
DEFAULT_KEYFRAME_QUALITY = 90

CropMode = Literal["game", "wuying"]
KeyframeFormat = Literal["webp", "png"]
EventType = Literal[
    "mouse_move",
    "mouse_down",
    "mouse_up",
    "mouse_wheel",
    "key_down",
    "key_up",
    "bookmark",
    "roi_update",
    "pause",
    "resume",
    "window_lost",
    "window_restored",
]
StepType = Literal[
    "click",
    "double_click",
    "drag",
    "scroll",
    "hotkey",
    "key_press",
    "bookmark",
    "state",
]


class SessionStats(BaseModel):
    duration_ms: int = 0
    frame_count: int = 0
    event_count: int = 0
    keyframe_count: int = 0
    dropped_moves: int = 0
    dropped_frames: int = 0
    bookmark_count: int = 0


class SessionMeta(BaseModel):
    schema_version: int = SCHEMA_VERSION
    session_id: str
    task_tag: str
    note: str = ""
    started_at_iso: str
    ended_at_iso: Optional[str] = None
    window_title: str
    window_hwnd: Optional[int] = None
    window_client_size: List[int] = Field(default_factory=lambda: [0, 0])
    crop_mode: CropMode = "game"
    video_size: List[int] = Field(default_factory=lambda: [1024, 768])
    fps: int = DEFAULT_FPS
    video_codec: str = "h264"
    keyframe_format: KeyframeFormat = DEFAULT_KEYFRAME_FORMAT
    keyframe_quality: int = DEFAULT_KEYFRAME_QUALITY
    post_keyframe_delay_ms: int = DEFAULT_POST_KEYFRAME_DELAY_MS
    initial_game_roi: Optional[List[int]] = None
    anchor_confidence: Optional[float] = None
    hotkeys: Dict[str, str] = Field(
        default_factory=lambda: {
            "pause": "ctrl+shift+f9",
            "bookmark": "ctrl+shift+f8",
            "stop": "ctrl+shift+f10",
        }
    )
    stats: SessionStats = Field(default_factory=SessionStats)


class FrameRecord(BaseModel):
    frame_idx: int
    t_ms: int
    wall_ts: float
    captured_t_ms: Optional[int] = None
    roi: Optional[List[int]] = None


class InputEvent(BaseModel):
    seq: int
    t_ms: int
    frame_idx: int
    type: EventType
    wuying_xy: Optional[List[int]] = None
    game_xy: Optional[List[int]] = None
    in_game: Optional[bool] = None
    button: Optional[str] = None
    delta: Optional[int] = None
    vk: Optional[int] = None
    key: Optional[str] = None
    mods: List[str] = Field(default_factory=list)
    label: Optional[str] = None
    roi: Optional[List[int]] = None
    pre_keyframe: Optional[str] = None
    post_keyframe: Optional[str] = None
    extra: Optional[Dict[str, Any]] = None


class StepRecord(BaseModel):
    step_idx: int
    type: StepType
    t_start_ms: int
    t_end_ms: int
    duration_ms: int
    frame_start: int
    frame_end: int
    button: Optional[str] = None
    game_xy: Optional[List[int]] = None
    end_game_xy: Optional[List[int]] = None
    wuying_xy: Optional[List[int]] = None
    in_game: Optional[bool] = None
    key: Optional[str] = None
    keys: List[str] = Field(default_factory=list)
    delta: Optional[int] = None
    count: int = 1
    label: Optional[str] = None
    event_seqs: List[int] = Field(default_factory=list)
    pre_keyframe: Optional[str] = None
    post_keyframe: Optional[str] = None
    summary: str = ""
