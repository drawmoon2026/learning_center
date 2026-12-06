"""Pydantic schema definitions for `learning_center.parser` (`parser_schema_version = 1`)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from learning_center.schema import StepType

PARSER_SCHEMA_VERSION = 1

PARSER_SCHEMAS_DIR = Path(__file__).resolve().parents[1] / "schemas" / "parser"

FrameSource = Literal["keyframe", "video_gap_probe", "video_verify"]
UIMode = Literal[
    "world",
    "dialog",
    "battle",
    "minimap",
    "bag",
    "char_panel",
    "shop",
    "give",
    "modal",
    "loading",
    "unknown",
]
SemanticAction = Literal[
    "quest_link_click",
    "dialog_select",
    "dialog_advance",
    "npc_interact",
    "world_walk",
    "minimap_click",
    "bag_item_use",
    "panel_toggle",
    "panel_click",
    "battle_cmd",
    "hotkey_skill",
    "bookmark",
    "state_event",
    "noise_click",
    "unknown",
]
TargetRegion = Literal[
    "quest_tracker",
    "dialog_option",
    "dialog_panel",
    "minimap",
    "bag_grid",
    "bag_panel",
    "char_panel",
    "battle_menu",
    "auto_battle_float",
    "bottom_bar",
    "playfield",
    "unknown",
]
EpisodeKind = Literal[
    "navigate",
    "npc_dialog",
    "battle",
    "inventory_op",
    "panel_op",
    "shop_or_give",
    "wait_or_cutscene",
    "unknown_modal",
]


class LocationState(BaseModel):
    scene: str
    raw_scene: str = ""
    coords: Optional[List[int]] = None
    confidence: float = 0.0


class QuestEntry(BaseModel):
    title: str
    badge: Optional[str] = None
    body: str = ""
    links: List[str] = Field(default_factory=list)
    bbox: Optional[List[int]] = None  # [x, y, w, h]


class QuestTrackerState(BaseModel):
    visible: bool = False
    occluded_by: Optional[str] = None
    entries: List[QuestEntry] = Field(default_factory=list)


class DialogOption(BaseModel):
    idx: int
    text: str
    bbox: Optional[List[int]] = None  # [x, y, w, h]


class DialogState(BaseModel):
    speaker: str = ""
    text: str = ""
    options: List[DialogOption] = Field(default_factory=list)


class CharStatsState(BaseModel):
    level: Optional[int] = None
    hp_pct: Optional[float] = None
    mp_pct: Optional[float] = None


class FrameStateRecord(BaseModel):
    """L1: Objective single-frame visual/OCR observation keyed by `frame_idx`."""

    frame_idx: int
    t_ms: int
    captured_t_ms: Optional[int] = None
    source: FrameSource = "keyframe"
    location: Optional[LocationState] = None
    ui_mode: UIMode = "unknown"
    active_panels: List[str] = Field(default_factory=list)
    quest_tracker: QuestTrackerState = Field(default_factory=QuestTrackerState)
    dialog: Optional[DialogState] = None
    char_stats: Optional[CharStatsState] = None
    roi_hashes: Dict[str, str] = Field(default_factory=dict)


class ActionTarget(BaseModel):
    region: TargetRegion = "unknown"
    match_point: Literal["start", "end", "none"] = "none"
    label: str = ""
    local_ocr: str = ""
    grid_cell: Optional[List[int]] = None  # [row, col]
    bbox: Optional[List[int]] = None
    confidence: float = 0.0


class ActionEffect(BaseModel):
    effective: bool = False
    changes: List[str] = Field(default_factory=list)
    scene_changed: bool = False
    quest_changed: bool = False
    ui_changed: bool = False
    moved_dist: float = 0.0


class EnrichedStepRecord(BaseModel):
    """L2: 1:1 enriched action record linked to `steps.jsonl` and L1 `frame_states.jsonl`."""

    step_idx: int
    episode_id: Optional[str] = None
    raw_type: StepType
    t_start_ms: int
    t_end_ms: int
    summary: str = ""
    semantic_action: SemanticAction = "unknown"
    pre_frame_idx: Optional[int] = None
    post_frame_idx: Optional[int] = None
    verify_frame_idx: Optional[int] = None
    target: ActionTarget = Field(default_factory=ActionTarget)
    effect: ActionEffect = Field(default_factory=ActionEffect)
    noise_reason: Optional[str] = None


class EpisodeRecord(BaseModel):
    """L3: Semantic workflow episode folded from steps and/or passive gaps."""

    episode_id: str
    chapter_id: str = ""
    kind: EpisodeKind
    title: str
    t_start_ms: int
    t_end_ms: int
    duration_ms: int
    step_range: Optional[List[int]] = None  # [first_step_idx, last_step_idx]
    trigger_step_idx: Optional[int] = None
    start_location: Optional[LocationState] = None
    end_location: Optional[LocationState] = None
    active_quest: str = ""
    side_quests: List[str] = Field(default_factory=list)
    payload: Dict[str, Any] = Field(default_factory=dict)
    evidence_frames: List[str] = Field(default_factory=list)
    confidence: float = 0.0
    needs_vlm_review: bool = False
    vlm_note: Optional[str] = None


class ChapterRecord(BaseModel):
    chapter_id: str
    quest_title: str
    side_quests: List[str] = Field(default_factory=list)
    t_start_ms: int
    t_end_ms: int
    duration_ms: int
    level_range: Optional[List[int]] = None
    scenes: List[str] = Field(default_factory=list)
    episode_ids: List[str] = Field(default_factory=list)
    summary: str = ""


class SceneVisitSummary(BaseModel):
    scene: str
    visit_count: int = 1
    duration_ms: int = 0
    first_coords: Optional[List[int]] = None
    last_coords: Optional[List[int]] = None


class SceneTransition(BaseModel):
    from_scene: str
    to_scene: str
    count: int = 1
    sample_t_ms: Optional[int] = None


class NpcInteractionSummary(BaseModel):
    npc: str
    scenes: List[str] = Field(default_factory=list)
    sample_coords: Optional[List[int]] = None
    chosen_options: List[str] = Field(default_factory=list)
    interaction_count: int = 1


class LevelMilestone(BaseModel):
    t_ms: int
    level: int
    scene: str = ""
    frame_idx: Optional[int] = None


class DiscoveredEntities(BaseModel):
    scenes_visited: List[SceneVisitSummary] = Field(default_factory=list)
    scene_transitions: List[SceneTransition] = Field(default_factory=list)
    npcs_interacted: List[NpcInteractionSummary] = Field(default_factory=list)
    level_milestones: List[LevelMilestone] = Field(default_factory=list)


class ReviewQueueItem(BaseModel):
    episode_id: str
    chapter_id: str = ""
    kind: EpisodeKind
    reason: str
    t_start_ms: int
    t_end_ms: int
    evidence_frames: List[str] = Field(default_factory=list)


class ParseStats(BaseModel):
    total_steps: int = 0
    effective_steps: int = 0
    noise_steps: int = 0
    frame_states_count: int = 0
    keyframe_states_count: int = 0
    gap_probe_states_count: int = 0
    verify_probe_states_count: int = 0
    episodes_count: int = 0
    chapters_count: int = 0
    review_queue_count: int = 0
    ocr_calls: int = 0
    cache_hits: int = 0
    elapsed_ms: int = 0


class ParseMeta(BaseModel):
    parser_schema_version: int = PARSER_SCHEMA_VERSION
    session_id: str
    task_tag: str
    parsed_at_iso: str
    reuse_cache: bool = True
    probe_gaps: bool = True
    gap_sec: float = 5.0
    gap_step_sec: float = 4.0
    with_vlm: bool = False
    stats: ParseStats = Field(default_factory=ParseStats)


class WorkflowReport(BaseModel):
    """L4: Top-level parsed workflow report (`workflow.json`)."""

    parser_schema_version: int = PARSER_SCHEMA_VERSION
    session_id: str
    task_tag: str
    duration_ms: int = 0
    stats: ParseStats = Field(default_factory=ParseStats)
    chapters: List[ChapterRecord] = Field(default_factory=list)
    discovered_entities: DiscoveredEntities = Field(default_factory=DiscoveredEntities)
    review_queue: List[ReviewQueueItem] = Field(default_factory=list)


def build_parser_json_schemas() -> Dict[str, Dict[str, Any]]:
    """Build deterministic JSON Schema documents for `learning_center.parser` models."""
    models = {
        "parse_meta.schema.json": ParseMeta,
        "frame_state.schema.json": FrameStateRecord,
        "enriched_step.schema.json": EnrichedStepRecord,
        "episode.schema.json": EpisodeRecord,
        "workflow_report.schema.json": WorkflowReport,
    }
    return {filename: cls.model_json_schema() for filename, cls in models.items()}


def export_parser_json_schemas(out_dir: str | Path = PARSER_SCHEMAS_DIR) -> List[Path]:
    """Write machine-readable JSON Schema files for `learning_center.parser`."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for filename, schema_obj in build_parser_json_schemas().items():
        path = target_dir / filename
        path.write_text(json.dumps(schema_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written
