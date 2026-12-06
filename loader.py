"""Standardized read/validate/export API for downstream consumers of `learning_center` sessions.

Downstream questline analyzers, VLM pipelines, and future behavioral-cloning trainers should load
sessions through this module rather than manually parsing JSONL files.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from learning_center.postprocess.action_aggregator import aggregate_events, load_events
from learning_center.schema import (
    FrameRecord,
    InputEvent,
    SCHEMA_VERSION,
    SessionMeta,
    StepRecord,
)

SCHEMAS_DIR = Path(__file__).resolve().parent / "schemas"
_FRAME_KEYFRAME_RE = re.compile(r"(?:^|/)f_(\d+)\.(?:webp|png)$", re.IGNORECASE)


@dataclass(frozen=True)
class ActionSample:
    """One semantic step paired with resolved pre/post keyframe paths and exact monotonic timestamps."""

    step: StepRecord
    pre_image: Optional[Path]
    post_image: Optional[Path]
    pre_t_ms: Optional[int] = None
    post_t_ms: Optional[int] = None


@dataclass
class ValidationReport:
    session_dir: Path
    ok: bool
    schema_version: Optional[int] = None
    frame_count: int = 0
    event_count: int = 0
    step_count: int = 0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class SessionBundle:
    """Validated in-memory handle to a recorded learning_center session."""

    session_dir: Path
    meta: SessionMeta
    frames: List[FrameRecord]
    events: List[InputEvent]
    steps: List[StepRecord]
    _frame_t_ms_map: Dict[int, int] = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        self._frame_t_ms_map = {f.frame_idx: f.t_ms for f in self.frames}

    @property
    def video_path(self) -> Path:
        return self.session_dir / "video.mp4"

    def frame_t_ms(self, frame_idx: int) -> Optional[int]:
        """Return the monotonic `t_ms` timestamp for a given `frame_idx`, or None."""
        return self._frame_t_ms_map.get(int(frame_idx))

    def keyframe_t_ms(self, rel_path: Optional[str]) -> Optional[int]:
        """Return the monotonic `t_ms` for a `keyframes/f_<frame_idx>.<ext>` keyframe path."""
        if not rel_path:
            return None
        m = _FRAME_KEYFRAME_RE.search(rel_path.replace("\\", "/"))
        if not m:
            return None
        return self._frame_t_ms_map.get(int(m.group(1)))

    def resolve_asset(self, rel_path: Optional[str]) -> Optional[Path]:
        """Resolve a relative session asset path while blocking path traversal."""
        if not rel_path:
            return None
        root = self.session_dir.resolve()
        candidate = (root / rel_path).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError(f"Asset path escapes session directory: {rel_path!r}")
        return candidate if candidate.is_file() else None

    def iter_action_samples(
        self,
        *,
        include_types: Optional[Tuple[str, ...]] = None,
    ) -> Iterator[ActionSample]:
        """Yield `(step, pre_image, post_image, pre_t_ms, post_t_ms)` for questline analysis or dataset building."""
        allowed = set(include_types) if include_types is not None else None
        for step in self.steps:
            if allowed is not None and step.type not in allowed:
                continue
            pre_img = self.resolve_asset(step.pre_keyframe)
            post_img = self.resolve_asset(step.post_keyframe)
            yield ActionSample(
                step=step,
                pre_image=pre_img,
                post_image=post_img,
                pre_t_ms=self.keyframe_t_ms(step.pre_keyframe) if pre_img is not None else None,
                post_t_ms=self.keyframe_t_ms(step.post_keyframe) if post_img is not None else None,
            )


def _load_jsonl(path: Path, model_cls):
    items = []
    if not path.is_file():
        return items
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        items.append(model_cls.model_validate(json.loads(text)))
    return items


def load_session(session_dir: str | Path, *, require_steps_file: bool = False) -> SessionBundle:
    """Load and validate a `learning_center` session directory (`schema_version == 1`)."""
    root = Path(session_dir).resolve()
    meta_path = root / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing meta.json in session directory: {root}")

    meta = SessionMeta.model_validate(json.loads(meta_path.read_text(encoding="utf-8")))
    if meta.schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported session schema_version={meta.schema_version} (expected {SCHEMA_VERSION})"
        )

    frames: List[FrameRecord] = _load_jsonl(root / "frames.jsonl", FrameRecord)
    events: List[InputEvent] = load_events(root / "events.jsonl")

    steps_path = root / "steps.jsonl"
    if steps_path.is_file():
        steps: List[StepRecord] = _load_jsonl(steps_path, StepRecord)
    elif require_steps_file:
        raise FileNotFoundError(f"Missing steps.jsonl in session directory: {root}")
    else:
        steps = aggregate_events(events)

    return SessionBundle(
        session_dir=root,
        meta=meta,
        frames=frames,
        events=events,
        steps=steps,
    )


def validate_session(session_dir: str | Path, *, check_video: bool = True) -> ValidationReport:
    """Run strict contract validation against `OUTPUT_SPEC.md` (`schema_version == 1`)."""
    root = Path(session_dir).resolve()
    report = ValidationReport(session_dir=root, ok=False)

    if not root.is_dir():
        report.errors.append(f"会话目录不存在: {root}")
        return report

    for req in ("meta.json", "frames.jsonl", "events.jsonl", "video.mp4"):
        if not (root / req).is_file():
            report.errors.append(f"缺少必需文件: {req}")

    if report.errors:
        return report

    try:
        bundle = load_session(root, require_steps_file=False)
    except Exception as exc:
        report.errors.append(f"数据结构校验失败: {exc}")
        return report

    report.schema_version = bundle.meta.schema_version
    report.frame_count = len(bundle.frames)
    report.event_count = len(bundle.events)
    report.step_count = len(bundle.steps)

    # Check frame monotonicity
    prev_idx = -1
    prev_t = -1
    for f in bundle.frames:
        if f.frame_idx <= prev_idx:
            report.errors.append(f"frames.jsonl frame_idx 非严格递增: {prev_idx} -> {f.frame_idx}")
            break
        if f.t_ms < prev_t:
            report.errors.append(f"frames.jsonl t_ms 回退: {prev_t} -> {f.t_ms}")
            break
        prev_idx, prev_t = f.frame_idx, f.t_ms

    # Check event seq monotonicity & keyframe existence
    prev_seq = -1
    for ev in bundle.events:
        if ev.seq <= prev_seq:
            report.errors.append(f"events.jsonl seq 非严格递增: {prev_seq} -> {ev.seq}")
            break
        prev_seq = ev.seq
        for rel in (ev.pre_keyframe, ev.post_keyframe):
            if not rel:
                continue
            try:
                resolved = bundle.resolve_asset(rel)
            except ValueError as exc:
                report.errors.append(str(exc))
                continue
            if resolved is None:
                report.errors.append(f"引用的关键帧缺失: {rel} (event seq={ev.seq})")

    if bundle.meta.stats.frame_count and bundle.meta.stats.frame_count != len(bundle.frames):
        report.warnings.append(
            f"meta.stats.frame_count({bundle.meta.stats.frame_count}) != frames.jsonl 行数({len(bundle.frames)})"
        )

    if not (root / "steps.jsonl").is_file():
        report.warnings.append("尚未生成 steps.jsonl（可运行 digest 子命令生成）")

    if check_video:
        video_path = bundle.video_path
        if video_path.stat().st_size == 0:
            report.errors.append("video.mp4 文件为空")
        else:
            try:
                import av

                with av.open(str(video_path)) as container:
                    decoded = sum(1 for _ in container.decode(video=0))
                if decoded != len(bundle.frames):
                    report.warnings.append(
                        f"video.mp4 解码帧数({decoded}) != frames.jsonl 行数({len(bundle.frames)})"
                    )
            except Exception as exc:
                report.errors.append(f"video.mp4 解码校验失败: {exc}")

    report.ok = len(report.errors) == 0
    return report


def build_json_schemas() -> Dict[str, Dict[str, object]]:
    """Build deterministic JSON Schema documents from Pydantic models in `learning_center.schema`."""
    models = {
        "session_meta.schema.json": SessionMeta,
        "frame_record.schema.json": FrameRecord,
        "input_event.schema.json": InputEvent,
        "step_record.schema.json": StepRecord,
    }
    return {filename: cls.model_json_schema() for filename, cls in models.items()}


def export_json_schemas(out_dir: str | Path = SCHEMAS_DIR) -> List[Path]:
    """Write machine-readable JSON Schema files for external generators and validators."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for filename, schema_obj in build_json_schemas().items():
        path = target_dir / filename
        path.write_text(json.dumps(schema_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written
