"""Offline keyframe recovery & WebP deduplication migration from `video.mp4` in a single sequential pass."""
from __future__ import annotations

import bisect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set

import cv2

from learning_center.postprocess.action_aggregator import load_events
from learning_center.postprocess.timeline_report import build_session_digest
from learning_center.schema import (
    DEFAULT_KEYFRAME_FORMAT,
    DEFAULT_KEYFRAME_QUALITY,
    DEFAULT_POST_KEYFRAME_DELAY_MS,
    FrameRecord,
    InputEvent,
    KeyframeFormat,
    SessionMeta,
)

MODIFIER_NAMES = frozenset({"ctrl", "alt", "shift", "meta"})


@dataclass
class BackfillResult:
    session_dir: Path
    written_keyframes: int
    existing_keyframes: int
    removed_legacy_files: int
    updated_events: int
    total_video_frames_scanned: int


def _load_frames(frames_path: Path) -> List[FrameRecord]:
    frames: List[FrameRecord] = []
    for line in frames_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text:
            frames.append(FrameRecord.model_validate(json.loads(text)))
    return frames


def _pos_at_or_before(ts_list: List[int], target_t_ms: int) -> int:
    idx = bisect.bisect_right(ts_list, target_t_ms) - 1
    return max(0, min(len(ts_list) - 1, idx))


def _pos_nearest_at_or_after(ts_list: List[int], target_t_ms: int, min_t_ms: int) -> Optional[int]:
    """Return index of frame nearest to `target_t_ms` whose timestamp is >= `min_t_ms`, or None."""
    lo = bisect.bisect_left(ts_list, min_t_ms)
    if lo >= len(ts_list):
        return None
    idx = bisect.bisect_left(ts_list, target_t_ms, lo=lo)
    if idx <= lo:
        return lo
    if idx >= len(ts_list):
        return len(ts_list) - 1
    before = idx - 1
    if abs(ts_list[before] - target_t_ms) <= abs(ts_list[idx] - target_t_ms):
        return before
    return idx


def backfill_session_keyframes(
    session_dir: str | Path,
    *,
    keyframe_format: KeyframeFormat = DEFAULT_KEYFRAME_FORMAT,
    quality: int = DEFAULT_KEYFRAME_QUALITY,
    migrate_existing: bool = False,
    rebuild_digest: bool = True,
) -> BackfillResult:
    """Backfill missing keyframes (or migrate legacy PNG keyframes to deduplicated WebP) from `video.mp4`."""
    root = Path(session_dir).resolve()
    meta_path = root / "meta.json"
    frames_path = root / "frames.jsonl"
    events_path = root / "events.jsonl"
    video_path = root / "video.mp4"

    for p in (meta_path, frames_path, events_path, video_path):
        if not p.is_file():
            raise FileNotFoundError(f"缺少必需文件: {p}")

    meta = SessionMeta.model_validate(json.loads(meta_path.read_text(encoding="utf-8")))
    frames = _load_frames(frames_path)
    events = load_events(events_path)

    if not frames:
        raise ValueError("frames.jsonl 为空，无法从 video.mp4 提取关键帧")

    kf_dir = root / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)

    ext = "webp" if keyframe_format == "webp" else "png"
    encode_ext = f".{ext}"
    encode_params = (
        [cv2.IMWRITE_WEBP_QUALITY, max(1, min(100, int(quality)))]
        if ext == "webp"
        else [cv2.IMWRITE_PNG_COMPRESSION, 1]
    )

    ts_list = [f.t_ms for f in frames]
    delay_ms = int(meta.post_keyframe_delay_ms or DEFAULT_POST_KEYFRAME_DELAY_MS)

    needed_by_video_pos: Dict[int, Set[str]] = {}
    referenced_rels: Set[str] = set()
    existing_count = 0
    updated_events = 0
    new_events: List[InputEvent] = []

    for ev in events:
        wants_pre = (
            ev.type == "mouse_down"
            or ev.type == "bookmark"
            or (ev.type == "key_down" and (ev.key or "") not in MODIFIER_NAMES)
        )
        wants_post = ev.type == "mouse_up" or (
            ev.type == "key_down" and (ev.key or "") not in MODIFIER_NAMES
        )

        pre_rel = ev.pre_keyframe
        post_rel = ev.post_keyframe
        changed = False

        if wants_pre:
            pre_pos = _pos_at_or_before(ts_list, ev.t_ms)
            canonical_pre = f"keyframes/f_{frames[pre_pos].frame_idx:06d}.{ext}"
            if migrate_existing or not pre_rel:
                if pre_rel != canonical_pre:
                    pre_rel = canonical_pre
                    changed = True
            referenced_rels.add(pre_rel)
            if (root / pre_rel).is_file():
                existing_count += 1
            else:
                needed_by_video_pos.setdefault(pre_pos, set()).add(pre_rel)

        if wants_post:
            post_pos = _pos_nearest_at_or_after(ts_list, ev.t_ms + delay_ms, min_t_ms=ev.t_ms)
            if post_pos is not None:
                canonical_post = f"keyframes/f_{frames[post_pos].frame_idx:06d}.{ext}"
                if migrate_existing or not post_rel:
                    if post_rel != canonical_post:
                        post_rel = canonical_post
                        changed = True
                referenced_rels.add(post_rel)
                if (root / post_rel).is_file():
                    existing_count += 1
                else:
                    needed_by_video_pos.setdefault(post_pos, set()).add(post_rel)
            elif migrate_existing and post_rel is not None:
                post_rel = None
                changed = True

        if changed:
            updated_events += 1
            ev = ev.model_copy(update={"pre_keyframe": pre_rel, "post_keyframe": post_rel})
        new_events.append(ev)

    written_count = 0
    scanned = 0
    if needed_by_video_pos:
        import av

        max_pos = max(needed_by_video_pos.keys())
        with av.open(str(video_path)) as container:
            for pos, vframe in enumerate(container.decode(video=0)):
                scanned = pos + 1
                targets = needed_by_video_pos.get(pos)
                if targets:
                    bgr = vframe.to_ndarray(format="bgr24")
                    ok, encoded = cv2.imencode(encode_ext, bgr, encode_params)
                    if ok:
                        raw_bytes = encoded.tobytes()
                        for rel in targets:
                            (root / rel).write_bytes(raw_bytes)
                            written_count += 1
                if pos >= max_pos:
                    break

    if updated_events > 0:
        lines = [json.dumps(ev.model_dump(exclude_none=True), ensure_ascii=False) for ev in new_events]
        events_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    # Clean up unreferenced legacy files when migrating formats (e.g. old PNG -> deduplicated WebP)
    removed_legacy = 0
    if migrate_existing:
        referenced_names = {Path(rel).name for rel in referenced_rels}
        for candidate in list(kf_dir.iterdir()):
            if (
                candidate.is_file()
                and candidate.suffix.lower() in (".png", ".webp")
                and candidate.name not in referenced_names
            ):
                candidate.unlink()
                removed_legacy += 1

    total_kf_on_disk = sum(
        1 for p in kf_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".webp")
    )
    meta.keyframe_format = keyframe_format
    meta.keyframe_quality = int(quality)
    meta.stats.keyframe_count = total_kf_on_disk
    meta_path.write_text(json.dumps(meta.model_dump(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if rebuild_digest:
        build_session_digest(root)

    return BackfillResult(
        session_dir=root,
        written_keyframes=written_count,
        existing_keyframes=existing_count,
        removed_legacy_files=removed_legacy,
        updated_events=updated_events,
        total_video_frames_scanned=scanned,
    )
