"""End-to-end offline parsing pipeline, loader, and strict validator for `learning_center.parser`."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from learning_center.loader import load_session
from learning_center.parser.action_grounder import ground_session_steps
from learning_center.parser.episode_segmenter import segment_episodes
from learning_center.parser.report_renderer import (
    render_parsed_report_html,
    render_workflow_markdown,
)
from learning_center.parser.schema import (
    EnrichedStepRecord,
    EpisodeRecord,
    FrameStateRecord,
    PARSER_SCHEMA_VERSION,
    ParseMeta,
    ParseStats,
    WorkflowReport,
)
from learning_center.parser.state_extractor import (
    FrameStateExtractor,
    extract_session_frame_states,
)
from learning_center.parser.vlm_enricher import (
    AnthropicVLMEnricher,
    DEFAULT_MAX_VLM_ITEMS,
    VLMEnricher,
    apply_vlm_enrichment,
)
from learning_center.parser.workflow_builder import build_workflow_report

PARSED_SUBDIR = "parsed"


@dataclass
class ParsedSessionBundle:
    session_dir: Path
    parsed_dir: Path
    parse_meta: ParseMeta
    frame_states: List[FrameStateRecord]
    enriched_steps: List[EnrichedStepRecord]
    episodes: List[EpisodeRecord]
    workflow: WorkflowReport


@dataclass
class ParsedValidationReport:
    session_dir: Path
    parsed_dir: Path
    ok: bool
    parser_schema_version: Optional[int] = None
    frame_states_count: int = 0
    enriched_steps_count: int = 0
    episodes_count: int = 0
    chapters_count: int = 0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _write_jsonl(path: Path, models: List) -> None:
    lines = [json.dumps(m.model_dump(exclude_none=True), ensure_ascii=False) for m in models]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _read_jsonl(path: Path, model_cls):
    items = []
    if not path.is_file():
        return items
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        items.append(model_cls.model_validate(json.loads(text)))
    return items


def _load_cached_frame_states(parsed_dir: Path) -> Dict[int, FrameStateRecord]:
    meta_path = parsed_dir / "parse_meta.json"
    states_path = parsed_dir / "frame_states.jsonl"
    if not meta_path.is_file() or not states_path.is_file():
        return {}
    try:
        meta = ParseMeta.model_validate(json.loads(meta_path.read_text(encoding="utf-8")))
        if meta.parser_schema_version != PARSER_SCHEMA_VERSION:
            return {}
        loaded: List[FrameStateRecord] = _read_jsonl(states_path, FrameStateRecord)
        return {fs.frame_idx: fs for fs in loaded}
    except Exception:
        return {}


def parse_session(
    session_dir: str | Path,
    *,
    reuse_cache: bool = True,
    probe_gaps: bool = True,
    gap_sec: float = 5.0,
    gap_step_sec: float = 4.0,
    enable_local_ocr: bool = False,
    with_vlm: bool = False,
    vlm_enricher: Optional[VLMEnricher] = None,
    max_vlm_items: int = DEFAULT_MAX_VLM_ITEMS,
    write_html: bool = True,
    extractor: Optional[FrameStateExtractor] = None,
    workers: int = 0,
) -> WorkflowReport:
    """Run the 4-layer offline parsing pipeline on a recorded `learning_center` session."""
    t0 = time.perf_counter()
    bundle = load_session(session_dir, require_steps_file=False)
    parsed_dir = bundle.session_dir / PARSED_SUBDIR
    parsed_dir.mkdir(parents=True, exist_ok=True)

    cached = _load_cached_frame_states(parsed_dir) if reuse_cache else {}

    # L1: Frame States
    ext = extractor or FrameStateExtractor()
    frame_states_map, ext_stats = extract_session_frame_states(
        bundle,
        extractor=extractor,
        cached_states=cached,
        probe_gaps=probe_gaps,
        gap_sec=gap_sec,
        gap_step_sec=gap_step_sec,
        workers=workers,
    )

    # L2: Action Grounding
    enriched_steps = ground_session_steps(
        bundle,
        frame_states_map,
        ocr=ext.ocr if enable_local_ocr else None,
        enable_local_ocr=enable_local_ocr,
    )

    # L3: Episode Segmentation
    episodes, enriched_steps = segment_episodes(
        bundle,
        frame_states_map,
        enriched_steps,
        gap_sec=gap_sec,
    )

    # Optional VLM Enrichment (default OFF, consumes only `needs_vlm_review` items)
    active_enricher = vlm_enricher
    if active_enricher is None and with_vlm:
        candidate = AnthropicVLMEnricher()
        if candidate.available:
            active_enricher = candidate
    if active_enricher is not None:
        apply_vlm_enrichment(bundle, episodes, active_enricher, max_items=max_vlm_items)

    # L4: Workflow Report
    ordered_states = [frame_states_map[k] for k in sorted(frame_states_map.keys())]
    effective_cnt = sum(1 for s in enriched_steps if s.effect.effective)
    noise_cnt = sum(1 for s in enriched_steps if s.noise_reason is not None)
    kf_cnt = sum(1 for s in ordered_states if s.source == "keyframe")
    gap_cnt = sum(1 for s in ordered_states if s.source == "video_gap_probe")
    ver_cnt = sum(1 for s in ordered_states if s.source == "video_verify")

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    stats = ParseStats(
        total_steps=len(enriched_steps),
        effective_steps=effective_cnt,
        noise_steps=noise_cnt,
        frame_states_count=len(ordered_states),
        keyframe_states_count=kf_cnt,
        gap_probe_states_count=gap_cnt,
        verify_probe_states_count=ver_cnt,
        ocr_calls=ext_stats.ocr_calls,
        cache_hits=ext_stats.cache_hits,
        elapsed_ms=elapsed_ms,
    )

    workflow, episodes = build_workflow_report(bundle, frame_states_map, episodes, stats)
    parse_meta = ParseMeta(
        parser_schema_version=PARSER_SCHEMA_VERSION,
        session_id=bundle.meta.session_id,
        task_tag=bundle.meta.task_tag,
        parsed_at_iso=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        reuse_cache=reuse_cache,
        probe_gaps=probe_gaps,
        gap_sec=gap_sec,
        gap_step_sec=gap_step_sec,
        with_vlm=bool(active_enricher is not None),
        stats=workflow.stats,
    )

    # Persist all outputs strictly inside `<session_dir>/parsed/`
    (parsed_dir / "parse_meta.json").write_text(
        json.dumps(parse_meta.model_dump(exclude_none=True), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_jsonl(parsed_dir / "frame_states.jsonl", ordered_states)
    _write_jsonl(parsed_dir / "enriched_steps.jsonl", enriched_steps)
    _write_jsonl(parsed_dir / "episodes.jsonl", episodes)
    (parsed_dir / "workflow.json").write_text(
        json.dumps(workflow.model_dump(exclude_none=True), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (parsed_dir / "workflow.md").write_text(
        render_workflow_markdown(workflow, episodes),
        encoding="utf-8",
    )
    if write_html:
        (parsed_dir / "report.html").write_text(
            render_parsed_report_html(workflow, episodes, bundle.session_dir),
            encoding="utf-8",
        )

    return workflow


def load_parsed_session(session_dir: str | Path) -> ParsedSessionBundle:
    """Load and validate a parsed session directory (`<session_dir>/parsed/`)."""
    root = Path(session_dir).resolve()
    parsed_dir = root / PARSED_SUBDIR
    meta_path = parsed_dir / "parse_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing parsed/parse_meta.json in session directory: {root}")

    parse_meta = ParseMeta.model_validate(json.loads(meta_path.read_text(encoding="utf-8")))
    if parse_meta.parser_schema_version != PARSER_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported parser_schema_version={parse_meta.parser_schema_version} "
            f"(expected {PARSER_SCHEMA_VERSION})"
        )

    frame_states = _read_jsonl(parsed_dir / "frame_states.jsonl", FrameStateRecord)
    enriched_steps = _read_jsonl(parsed_dir / "enriched_steps.jsonl", EnrichedStepRecord)
    episodes = _read_jsonl(parsed_dir / "episodes.jsonl", EpisodeRecord)
    workflow = WorkflowReport.model_validate(
        json.loads((parsed_dir / "workflow.json").read_text(encoding="utf-8"))
    )

    return ParsedSessionBundle(
        session_dir=root,
        parsed_dir=parsed_dir,
        parse_meta=parse_meta,
        frame_states=frame_states,
        enriched_steps=enriched_steps,
        episodes=episodes,
        workflow=workflow,
    )


def validate_parsed_session(session_dir: str | Path) -> ParsedValidationReport:
    """Run strict contract validation against `PARSER_SPEC.md` (`parser_schema_version == 1`)."""
    root = Path(session_dir).resolve()
    parsed_dir = root / PARSED_SUBDIR
    report = ParsedValidationReport(session_dir=root, parsed_dir=parsed_dir, ok=False)

    if not parsed_dir.is_dir():
        report.errors.append(f"解析输出目录不存在: {parsed_dir}")
        return report

    required_files = (
        "parse_meta.json",
        "frame_states.jsonl",
        "enriched_steps.jsonl",
        "episodes.jsonl",
        "workflow.json",
        "workflow.md",
    )
    for req in required_files:
        if not (parsed_dir / req).is_file():
            report.errors.append(f"缺少解析产物文件: parsed/{req}")
    if report.errors:
        return report

    try:
        parsed = load_parsed_session(root)
    except Exception as exc:
        report.errors.append(f"解析产物校验失败: {exc}")
        return report

    report.parser_schema_version = parsed.parse_meta.parser_schema_version
    report.frame_states_count = len(parsed.frame_states)
    report.enriched_steps_count = len(parsed.enriched_steps)
    report.episodes_count = len(parsed.episodes)
    report.chapters_count = len(parsed.workflow.chapters)

    # Check frame_idx strict monotonicity
    prev_idx = -1
    for fs in parsed.frame_states:
        if fs.frame_idx <= prev_idx:
            report.errors.append(f"frame_states.jsonl frame_idx 非严格递增: {prev_idx} -> {fs.frame_idx}")
            break
        prev_idx = fs.frame_idx

    # Check 1:1 alignment with raw session steps
    try:
        raw_bundle = load_session(root, require_steps_file=False)
        if len(parsed.enriched_steps) != len(raw_bundle.steps):
            report.errors.append(
                f"enriched_steps.jsonl 数量({len(parsed.enriched_steps)}) != steps.jsonl({len(raw_bundle.steps)})"
            )
    except Exception as exc:
        report.warnings.append(f"无法读取原始会话做步骤数比对: {exc}")

    # Check chapter & evidence asset integrity (including path traversal guard)
    chapter_ids = {c.chapter_id for c in parsed.workflow.chapters}
    for ep in parsed.episodes:
        if ep.chapter_id and ep.chapter_id not in chapter_ids:
            report.errors.append(f"episode {ep.episode_id} 引用了不存在的章节 {ep.chapter_id}")
        for rel in ep.evidence_frames:
            cand = (root / rel).resolve()
            if not cand.is_relative_to(root):
                report.errors.append(f"evidence_frame 路径穿越越界: {rel!r} (episode={ep.episode_id})")
            elif not cand.is_file():
                report.warnings.append(f"引用的证据帧不存在: {rel} (episode={ep.episode_id})")

    if not (parsed_dir / "report.html").is_file():
        report.warnings.append("未生成 parsed/report.html（可能启用了 --no-html）")

    report.ok = len(report.errors) == 0
    return report
