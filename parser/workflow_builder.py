"""L4 Workflow Builder: group episodes into quest chapters and aggregate discovered entities."""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

from learning_center.loader import SessionBundle
from learning_center.parser.schema import (
    ChapterRecord,
    DiscoveredEntities,
    EpisodeRecord,
    FrameStateRecord,
    LevelMilestone,
    NpcInteractionSummary,
    ParseStats,
    ReviewQueueItem,
    SceneTransition,
    SceneVisitSummary,
    WorkflowReport,
)


def _extract_level_milestones(
    frame_states: Dict[int, FrameStateRecord],
) -> List[LevelMilestone]:
    milestones: List[LevelMilestone] = []
    last_level: Optional[int] = None
    for fs in sorted(frame_states.values(), key=lambda f: f.frame_idx):
        lvl = fs.char_stats.level if fs.char_stats else None
        if lvl is None:
            continue
        if last_level is None or lvl > last_level:
            milestones.append(
                LevelMilestone(
                    t_ms=fs.t_ms,
                    level=lvl,
                    scene=fs.location.scene if fs.location else "",
                    frame_idx=fs.frame_idx,
                )
            )
            last_level = lvl
    return milestones


def _discover_scenes_and_transitions(
    frame_states: Dict[int, FrameStateRecord],
) -> Tuple[List[SceneVisitSummary], List[SceneTransition]]:
    ordered = sorted(frame_states.values(), key=lambda f: f.frame_idx)
    visit_stats: Dict[str, SceneVisitSummary] = {}
    transitions: Dict[Tuple[str, str], SceneTransition] = {}

    prev_scene: Optional[str] = None
    prev_t_ms: Optional[int] = None

    for fs in ordered:
        if not fs.location or not fs.location.scene:
            continue
        sc = fs.location.scene
        if sc not in visit_stats:
            visit_stats[sc] = SceneVisitSummary(
                scene=sc,
                visit_count=1,
                duration_ms=0,
                first_coords=list(fs.location.coords) if fs.location.coords else None,
                last_coords=list(fs.location.coords) if fs.location.coords else None,
            )
        else:
            if fs.location.coords:
                visit_stats[sc].last_coords = list(fs.location.coords)

        if prev_scene is not None and prev_t_ms is not None:
            dt = max(0, fs.t_ms - prev_t_ms)
            if prev_scene == sc:
                visit_stats[sc].duration_ms += dt
            else:
                visit_stats[sc].visit_count += 1
                key = (prev_scene, sc)
                if key not in transitions:
                    transitions[key] = SceneTransition(
                        from_scene=prev_scene,
                        to_scene=sc,
                        count=1,
                        sample_t_ms=fs.t_ms,
                    )
                else:
                    transitions[key].count += 1

        prev_scene = sc
        prev_t_ms = fs.t_ms

    scenes_sorted = sorted(visit_stats.values(), key=lambda s: s.duration_ms, reverse=True)
    trans_sorted = sorted(transitions.values(), key=lambda t: (t.sample_t_ms or 0))
    return (scenes_sorted, trans_sorted)


def _discover_npcs(episodes: List[EpisodeRecord]) -> List[NpcInteractionSummary]:
    npc_map: Dict[str, NpcInteractionSummary] = {}
    for ep in episodes:
        if ep.kind != "npc_dialog":
            continue
        npc = str(ep.payload.get("npc") or "").strip()
        if not npc or npc == "未知NPC":
            continue
        scene = ep.start_location.scene if ep.start_location else ""
        coords = ep.start_location.coords if ep.start_location else None
        chosen = [str(o) for o in (ep.payload.get("chosen_options") or []) if o]

        if npc not in npc_map:
            npc_map[npc] = NpcInteractionSummary(
                npc=npc,
                scenes=[scene] if scene else [],
                sample_coords=list(coords) if coords else None,
                chosen_options=list(dict.fromkeys(chosen)),
                interaction_count=1,
            )
        else:
            rec = npc_map[npc]
            rec.interaction_count += 1
            if scene and scene not in rec.scenes:
                rec.scenes.append(scene)
            if rec.sample_coords is None and coords:
                rec.sample_coords = list(coords)
            for opt in chosen:
                if opt not in rec.chosen_options:
                    rec.chosen_options.append(opt)

    return sorted(npc_map.values(), key=lambda n: (-n.interaction_count, n.npc))


def build_workflow_report(
    bundle: SessionBundle,
    frame_states: Dict[int, FrameStateRecord],
    episodes: List[EpisodeRecord],
    stats: ParseStats,
) -> Tuple[WorkflowReport, List[EpisodeRecord]]:
    """Build L4 `WorkflowReport` and assign `chapter_id` onto each `EpisodeRecord`."""
    updated_eps = [ep.model_copy() for ep in episodes]
    level_milestones = _extract_level_milestones(frame_states)

    # Smooth short chapter blips flanked by the same chapter (e.g. A -> B(brief OCR flicker) -> A)
    changed = True
    while changed:
        changed = False
        # Build contiguous runs first
        runs: List[List[int]] = []
        for i, ep in enumerate(updated_eps):
            q = ep.active_quest or "未标注任务段"
            if not runs or (updated_eps[runs[-1][0]].active_quest or "未标注任务段") != q:
                runs.append([i])
            else:
                runs[-1].append(i)
        for r_idx in range(1, len(runs) - 1):
            prev_q = updated_eps[runs[r_idx - 1][0]].active_quest
            next_q = updated_eps[runs[r_idx + 1][0]].active_quest
            run_indices = runs[r_idx]
            run_dur = updated_eps[run_indices[-1]].t_end_ms - updated_eps[run_indices[0]].t_start_ms
            if prev_q and prev_q == next_q and len(run_indices) <= 3 and run_dur < 25_000:
                for idx_ep in run_indices:
                    updated_eps[idx_ep].active_quest = prev_q
                changed = True
                break

    # Group contiguous episodes with the same `active_quest` into chapters
    chapters: List[ChapterRecord] = []
    grouped: List[List[EpisodeRecord]] = []
    for ep in updated_eps:
        q = ep.active_quest or "未标注任务段"
        if not grouped or (grouped[-1][0].active_quest or "未标注任务段") != q:
            grouped.append([ep])
        else:
            grouped[-1].append(ep)

    for idx, group in enumerate(grouped, 1):
        ch_id = f"ch_{idx:02d}"
        quest_title = group[0].active_quest or "未标注任务段"
        side_set: List[str] = []
        scenes: List[str] = []
        ep_ids: List[str] = []
        kind_counts: Counter[str] = Counter()

        for ep in group:
            ep.chapter_id = ch_id
            ep_ids.append(ep.episode_id)
            kind_counts[ep.kind] += 1
            for sq in ep.side_quests:
                if sq != quest_title and sq not in side_set:
                    side_set.append(sq)
            for loc in (ep.start_location, ep.end_location):
                if loc and loc.scene and loc.scene not in scenes:
                    scenes.append(loc.scene)

        t_start = group[0].t_start_ms
        t_end = group[-1].t_end_ms
        ch_levels = [m.level for m in level_milestones if t_start <= m.t_ms <= t_end]
        lvl_range = [min(ch_levels), max(ch_levels)] if ch_levels else None

        summary_parts = [f"{k}:{v}" for k, v in kind_counts.most_common(4)]
        summary = f"共 {len(group)} 个环节（{', '.join(summary_parts)}）"

        chapters.append(
            ChapterRecord(
                chapter_id=ch_id,
                quest_title=quest_title,
                side_quests=side_set,
                t_start_ms=t_start,
                t_end_ms=t_end,
                duration_ms=max(0, t_end - t_start),
                level_range=lvl_range,
                scenes=scenes,
                episode_ids=ep_ids,
                summary=summary,
            )
        )

    scenes_visited, scene_transitions = _discover_scenes_and_transitions(frame_states)
    npcs = _discover_npcs(updated_eps)

    review_queue: List[ReviewQueueItem] = []
    for ep in updated_eps:
        if ep.needs_vlm_review:
            reason = str(ep.payload.get("reason") or f"low_confidence({ep.confidence:.2f})")
            review_queue.append(
                ReviewQueueItem(
                    episode_id=ep.episode_id,
                    chapter_id=ep.chapter_id,
                    kind=ep.kind,
                    reason=reason,
                    t_start_ms=ep.t_start_ms,
                    t_end_ms=ep.t_end_ms,
                    evidence_frames=list(ep.evidence_frames),
                )
            )

    final_stats = stats.model_copy(
        update={
            "episodes_count": len(updated_eps),
            "chapters_count": len(chapters),
            "review_queue_count": len(review_queue),
        }
    )

    report = WorkflowReport(
        session_id=bundle.meta.session_id,
        task_tag=bundle.meta.task_tag,
        duration_ms=bundle.meta.stats.duration_ms,
        stats=final_stats,
        chapters=chapters,
        discovered_entities=DiscoveredEntities(
            scenes_visited=scenes_visited,
            scene_transitions=scene_transitions,
            npcs_interacted=npcs,
            level_milestones=level_milestones,
        ),
        review_queue=review_queue,
    )
    return (report, updated_eps)
