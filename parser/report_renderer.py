"""L4 Report Renderers: generate `workflow.md` and self-contained collapsible `report.html`."""
from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, List

from learning_center.parser.schema import EpisodeRecord, WorkflowReport

_KIND_LABELS: Dict[str, str] = {
    "navigate": "寻路/跨图",
    "npc_dialog": "NPC对话",
    "battle": "战斗",
    "inventory_op": "背包操作",
    "panel_op": "面板操作",
    "shop_or_give": "商店/给予",
    "wait_or_cutscene": "等待/过场",
    "unknown_modal": "未知弹窗",
}


def _fmt_time(t_ms: int) -> str:
    secs = max(0, int(t_ms)) // 1000
    mins, secs = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _fmt_loc(loc) -> str:
    if loc is None or not loc.scene:
        return "-"
    if loc.coords and len(loc.coords) >= 2:
        return f"{loc.scene}[{loc.coords[0]},{loc.coords[1]}]"
    return loc.scene


def render_workflow_markdown(report: WorkflowReport, episodes: List[EpisodeRecord]) -> str:
    """Render a clean human- and AI-readable Markdown workflow playbook."""
    ep_map = {ep.episode_id: ep for ep in episodes}
    lines: List[str] = [
        f"# 会话任务线解析报告：`{report.session_id}`",
        "",
        f"- **任务标签**：`{report.task_tag}`",
        f"- **录制时长**：`{_fmt_time(report.duration_ms)}`（`{report.duration_ms / 1000:.1f}s`）",
        f"- **汇总统计**：章节 `{report.stats.chapters_count}` · 环节 `{report.stats.episodes_count}` · "
        f"总步骤 `{report.stats.total_steps}`（有效 `{report.stats.effective_steps}` / 噪音 `{report.stats.noise_steps}`）· "
        f"待复核 `{report.stats.review_queue_count}`",
        "",
    ]

    # Discovered Entities Overview
    ent = report.discovered_entities
    if ent.level_milestones:
        lvl_str = " → ".join(
            f"Lv.{m.level}@{_fmt_time(m.t_ms)}({m.scene or '?'})" for m in ent.level_milestones
        )
        lines.append(f"- **等级成长轨迹**：{lvl_str}")
    if ent.scenes_visited:
        top_sc = "、".join(
            f"{s.scene}({s.duration_ms // 1000}s)" for s in ent.scenes_visited[:12]
        )
        lines.append(f"- **经过场景（共 {len(ent.scenes_visited)} 个）**：{top_sc}")
    lines.append("")

    # Chapters
    lines.append("## 一、分章节任务流程")
    lines.append("")
    for ch in report.chapters:
        lvl_txt = (
            f" · 等级 `Lv.{ch.level_range[0]}~{ch.level_range[1]}`"
            if ch.level_range
            else ""
        )
        sides_txt = f" · 并行支线：{', '.join(ch.side_quests)}" if ch.side_quests else ""
        lines.append(
            f"### {ch.chapter_id.upper()} · {ch.quest_title} "
            f"（`{_fmt_time(ch.t_start_ms)} ~ {_fmt_time(ch.t_end_ms)}`{lvl_txt}）"
        )
        lines.append("")
        lines.append(
            f"- **涉及场景**：{(' → '.join(ch.scenes)) if ch.scenes else '-'} · {ch.summary}{sides_txt}"
        )
        lines.append("")
        lines.append("| 环节 | 时间 | 类型 | 摘要 | 地点变化 | 步号/证据 |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
        for ep_id in ch.episode_ids:
            ep = ep_map.get(ep_id)
            if ep is None:
                continue
            klabel = _KIND_LABELS.get(ep.kind, ep.kind)
            loc_str = _fmt_loc(ep.start_location)
            end_str = _fmt_loc(ep.end_location)
            if end_str != loc_str and end_str != "-":
                loc_str = f"{loc_str} → {end_str}"
            step_txt = (
                f"steps {ep.step_range[0]}~{ep.step_range[1]}"
                if ep.step_range
                else f"被动段(由#{ep.trigger_step_idx}触发)"
            )
            ev_txt = ", ".join(f"`{p}`" for p in ep.evidence_frames[:2])
            flag = " [待复核]" if ep.needs_vlm_review else ""
            title_cell = (ep.title + flag).replace("|", "\\|")
            lines.append(
                f"| `{ep.episode_id}` | `{_fmt_time(ep.t_start_ms)}` ({ep.duration_ms / 1000:.1f}s) "
                f"| {klabel} | {title_cell} | {loc_str} | {step_txt} {ev_txt} |"
            )
        lines.append("")

    # NPCs
    if ent.npcs_interacted:
        lines.append("## 二、已识别 NPC 与对话选项清单（只读参考）")
        lines.append("")
        lines.append("| NPC | 出现场景 | 示例坐标 | 交互次数 | 选择过的选项 |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for npc in ent.npcs_interacted:
            sc = ", ".join(npc.scenes) or "-"
            xy = str(npc.sample_coords) if npc.sample_coords else "-"
            opts = " / ".join(npc.chosen_options[:6]).replace("|", "\\|") or "-"
            lines.append(f"| {npc.npc} | {sc} | `{xy}` | {npc.interaction_count} | {opts} |")
        lines.append("")

    # Scene Transitions
    if ent.scene_transitions:
        lines.append("## 三、跨图跳转边清单")
        lines.append("")
        for tr in ent.scene_transitions:
            t_str = _fmt_time(tr.sample_t_ms) if tr.sample_t_ms is not None else "-"
            lines.append(f"- `{tr.from_scene}` → `{tr.to_scene}`（{tr.count} 次，首次 `{t_str}`）")
        lines.append("")

    # Review Queue
    if report.review_queue:
        lines.append(f"## 四、待复核片段队列（共 {len(report.review_queue)} 项）")
        lines.append("")
        for item in report.review_queue:
            evs = ", ".join(f"`{e}`" for e in item.evidence_frames[:2])
            lines.append(
                f"- `{item.episode_id}`（{item.chapter_id} / {item.kind} @ `{_fmt_time(item.t_start_ms)}`）："
                f"{item.reason} {evs}"
            )
        lines.append("")

    return "\n".join(lines)


def _safe_rel_img_src(session_dir: Path, rel_path: str) -> str:
    """Validate relative asset stays inside `session_dir` and build `../<rel>` path from `parsed/`."""
    root = session_dir.resolve()
    cand = (root / rel_path).resolve()
    if not cand.is_relative_to(root) or not cand.is_file():
        return ""
    posix_rel = cand.relative_to(root).as_posix()
    return "../" + posix_rel


def render_parsed_report_html(
    report: WorkflowReport,
    episodes: List[EpisodeRecord],
    session_dir: Path,
) -> str:
    """Render a self-contained collapsible offline HTML report with strict XSS escaping."""
    ep_map = {ep.episode_id: ep for ep in episodes}

    chapter_blocks: List[str] = []
    for ch_idx, ch in enumerate(report.chapters):
        ep_cards: List[str] = []
        for ep_id in ch.episode_ids:
            ep = ep_map.get(ep_id)
            if ep is None:
                continue
            klabel = _KIND_LABELS.get(ep.kind, ep.kind)
            loc_str = _fmt_loc(ep.start_location)
            end_str = _fmt_loc(ep.end_location)
            if end_str != loc_str and end_str != "-":
                loc_str = f"{loc_str} → {end_str}"

            step_meta = (
                f"steps #{ep.step_range[0]}~#{ep.step_range[1]}"
                if ep.step_range
                else f"被动段 (触发 #{ep.trigger_step_idx})"
            )
            review_badge = (
                '<span class="badge badge-warn">待复核</span>' if ep.needs_vlm_review else ""
            )
            vlm_html = (
                f'<div class="vlm-note"><strong>VLM 备注：</strong>{html.escape(ep.vlm_note, quote=True)}</div>'
                if ep.vlm_note
                else ""
            )

            detail_lines: List[str] = []
            if ep.kind == "npc_dialog":
                turns = ep.payload.get("turns") or []
                for turn in turns[:8]:
                    opt = turn.get("chosen_option")
                    spk = turn.get("speaker") or ""
                    if opt:
                        detail_lines.append(
                            f"<li>#{int(turn.get('step_idx', 0))} <b>{html.escape(str(spk), quote=True)}</b>: "
                            f"选择 <code>{html.escape(str(opt), quote=True)}</code></li>"
                        )
            elif ep.kind == "navigate":
                crossed = ep.payload.get("scenes_crossed") or []
                if crossed:
                    detail_lines.append(
                        f"<li>经过场景：{html.escape(' → '.join(str(x) for x in crossed), quote=True)}</li>"
                    )
            elif ep.kind == "battle":
                mode = "自动战斗" if ep.payload.get("auto_battle") else "手动操作"
                detail_lines.append(
                    f"<li>模式：{mode} · 时长：{ep.duration_ms / 1000:.1f}s · "
                    f"结果：{html.escape(str(ep.payload.get('outcome', '-')), quote=True)}</li>"
                )

            details_ul = f'<ul class="ep-details">{"".join(detail_lines)}</ul>' if detail_lines else ""

            img_tags: List[str] = []
            for rel in ep.evidence_frames[:4]:
                src = _safe_rel_img_src(session_dir, rel)
                if not src:
                    continue
                img_tags.append(
                    f'<figure class="thumb">'
                    f'<img loading="lazy" src="{html.escape(src, quote=True)}" alt="{html.escape(rel, quote=True)}" />'
                    f'<figcaption>{html.escape(rel, quote=True)}</figcaption>'
                    f"</figure>"
                )
            gallery = f'<div class="gallery">{"".join(img_tags)}</div>' if img_tags else ""

            ep_cards.append(
                f'<details class="ep-card" data-kind="{html.escape(ep.kind, quote=True)}" '
                f'data-review="{"1" if ep.needs_vlm_review else "0"}">'
                f"<summary>"
                f'<span class="ep-id">{html.escape(ep.episode_id, quote=True)}</span>'
                f'<span class="ep-time">{html.escape(_fmt_time(ep.t_start_ms), quote=True)} ({ep.duration_ms / 1000:.1f}s)</span>'
                f'<span class="badge badge-{html.escape(ep.kind, quote=True)}">{html.escape(klabel, quote=True)}</span>'
                f"{review_badge}"
                f'<span class="ep-title">{html.escape(ep.title, quote=True)}</span>'
                f'<span class="ep-loc">{html.escape(loc_str, quote=True)}</span>'
                f"</summary>"
                f'<div class="ep-body">'
                f'<div class="ep-meta">{html.escape(step_meta, quote=True)} · 置信度 {ep.confidence:.2f}</div>'
                f"{vlm_html}{details_ul}{gallery}"
                f"</div>"
                f"</details>"
            )

        open_attr = " open" if ch_idx < 2 else ""
        lvl_str = f"Lv.{ch.level_range[0]}~{ch.level_range[1]}" if ch.level_range else ""
        sides_str = f" | 并行支线: {', '.join(ch.side_quests)}" if ch.side_quests else ""
        chapter_blocks.append(
            f'<details class="chapter-card"{open_attr}>'
            f"<summary>"
            f'<span class="ch-id">{html.escape(ch.chapter_id.upper(), quote=True)}</span>'
            f'<span class="ch-title">{html.escape(ch.quest_title, quote=True)}</span>'
            f'<span class="ch-meta">{html.escape(_fmt_time(ch.t_start_ms), quote=True)} ~ '
            f'{html.escape(_fmt_time(ch.t_end_ms), quote=True)} · {html.escape(ch.summary, quote=True)}'
            f'{(" · " + html.escape(lvl_str, quote=True)) if lvl_str else ""}'
            f'{html.escape(sides_str, quote=True)}</span>'
            f"</summary>"
            f'<div class="ch-body">{"".join(ep_cards)}</div>'
            f"</details>"
        )

    ent = report.discovered_entities
    npc_rows = "".join(
        f"<tr><td>{html.escape(n.npc, quote=True)}</td>"
        f"<td>{html.escape(', '.join(n.scenes) or '-', quote=True)}</td>"
        f"<td>{html.escape(str(n.sample_coords or '-'), quote=True)}</td>"
        f"<td>{n.interaction_count}</td>"
        f"<td>{html.escape(' / '.join(n.chosen_options[:6]) or '-', quote=True)}</td></tr>"
        for n in ent.npcs_interacted[:50]
    )
    scene_chips = "".join(
        f'<span class="chip">{html.escape(s.scene, quote=True)} ({s.duration_ms // 1000}s)</span>'
        for s in ent.scenes_visited[:30]
    )
    lvl_chips = "".join(
        f'<span class="chip chip-lvl">Lv.{m.level} @ {html.escape(_fmt_time(m.t_ms), quote=True)}</span>'
        for m in ent.level_milestones
    )

    safe_sid = html.escape(report.session_id, quote=True)
    safe_tag = html.escape(report.task_tag, quote=True)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>解析报告 - {safe_sid}</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#e2e8f0; --border:#334155; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,"Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
  header {{ position:sticky; top:0; z-index:10; background:#0b1220ee; backdrop-filter:blur(8px); border-bottom:1px solid var(--border); padding:14px 20px; }}
  h1 {{ margin:0 0 6px; font-size:18px; }}
  .stats {{ display:flex; flex-wrap:wrap; gap:10px; font-size:13px; color:var(--muted); }}
  .stats b {{ color:var(--text); }}
  .filters {{ margin-top:10px; display:flex; flex-wrap:wrap; gap:6px; }}
  .filters button {{ background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:4px 10px; cursor:pointer; font-size:12px; }}
  .filters button.active {{ background:var(--accent); color:#0b1220; border-color:var(--accent); font-weight:600; }}
  main {{ max-width:1280px; margin:16px auto; padding:0 16px 48px; }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 16px; margin-bottom:14px; }}
  .chips {{ display:flex; flex-wrap:wrap; gap:6px; margin-top:6px; }}
  .chip {{ background:#0f172a; border:1px solid var(--border); border-radius:999px; padding:2px 10px; font-size:12px; }}
  .chip-lvl {{ border-color:#22c55e; color:#86efac; }}
  details.chapter-card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; margin-bottom:12px; overflow:hidden; }}
  details.chapter-card > summary {{ cursor:pointer; padding:12px 16px; background:#162033; display:flex; flex-wrap:wrap; align-items:center; gap:10px; font-weight:600; }}
  .ch-id {{ background:#0284c7; color:#fff; border-radius:4px; padding:1px 6px; font-size:12px; }}
  .ch-title {{ font-size:15px; }}
  .ch-meta {{ font-size:12px; color:var(--muted); font-weight:400; }}
  .ch-body {{ padding:10px 14px; display:flex; flex-direction:column; gap:8px; }}
  details.ep-card {{ background:#0f172a; border:1px solid var(--border); border-radius:8px; }}
  details.ep-card > summary {{ cursor:pointer; padding:8px 12px; display:flex; flex-wrap:wrap; align-items:center; gap:8px; font-size:13px; }}
  .ep-id {{ font-family:monospace; color:var(--muted); }}
  .ep-time {{ font-family:monospace; color:#cbd5e1; font-size:12px; }}
  .ep-title {{ font-weight:500; }}
  .ep-loc {{ margin-left:auto; color:var(--muted); font-size:12px; }}
  .ep-body {{ padding:8px 14px 12px; border-top:1px solid #1e293b; font-size:13px; }}
  .ep-meta {{ color:var(--muted); font-size:12px; margin-bottom:6px; }}
  .ep-details {{ margin:6px 0; padding-left:18px; }}
  .vlm-note {{ background:#1e293b; border-left:3px solid #a855f7; padding:6px 10px; margin:6px 0; border-radius:4px; }}
  .badge {{ border-radius:4px; padding:1px 6px; font-size:11px; font-weight:600; }}
  .badge-npc_dialog {{ background:#1d4ed8; color:#dbeafe; }}
  .badge-navigate {{ background:#0f766e; color:#ccfbf1; }}
  .badge-battle {{ background:#b91c1c; color:#fee2e2; }}
  .badge-inventory_op {{ background:#92400e; color:#fef3c7; }}
  .badge-panel_op {{ background:#4338ca; color:#e0e7ff; }}
  .badge-shop_or_give {{ background:#6d28d9; color:#ede9fe; }}
  .badge-wait_or_cutscene {{ background:#334155; color:#cbd5e1; }}
  .badge-unknown_modal, .badge-warn {{ background:#d97706; color:#0b1220; }}
  .gallery {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(260px, 1fr)); gap:8px; margin-top:8px; }}
  figure.thumb {{ margin:0; background:#020617; border:1px solid var(--border); border-radius:6px; overflow:hidden; }}
  figure.thumb img {{ width:100%; display:block; }}
  figure.thumb figcaption {{ padding:4px 8px; font-size:11px; color:var(--muted); font-family:monospace; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; margin-top:8px; }}
  th, td {{ border-bottom:1px solid var(--border); padding:6px 8px; text-align:left; }}
  th {{ color:var(--muted); }}
  .hidden {{ display:none !important; }}
</style>
</head>
<body>
<header>
  <h1>任务线语义解析报告 · {safe_sid} ({safe_tag})</h1>
  <div class="stats">
    <span>时长 <b>{html.escape(_fmt_time(report.duration_ms), quote=True)}</b></span>
    <span>章节 <b>{report.stats.chapters_count}</b></span>
    <span>环节 <b>{report.stats.episodes_count}</b></span>
    <span>总步骤 <b>{report.stats.total_steps}</b>（有效 {report.stats.effective_steps} / 噪音 {report.stats.noise_steps}）</span>
    <span>帧观测 <b>{report.stats.frame_states_count}</b>（补采 {report.stats.gap_probe_states_count}）</span>
    <span>待复核 <b>{report.stats.review_queue_count}</b></span>
  </div>
  <div class="filters">
    <button class="active" data-filter="all">全部环节</button>
    <button data-filter="npc_dialog">NPC对话</button>
    <button data-filter="navigate">寻路/跨图</button>
    <button data-filter="battle">战斗</button>
    <button data-filter="inventory_op">背包操作</button>
    <button data-filter="panel_op">面板操作</button>
    <button data-filter="review">仅看待复核</button>
  </div>
</header>
<main>
  <section class="panel">
    <div><strong>经过场景 ({len(ent.scenes_visited)})</strong></div>
    <div class="chips">{scene_chips or '<span class="chip">无</span>'}</div>
    {f'<div style="margin-top:8px"><strong>等级轨迹</strong></div><div class="chips">{lvl_chips}</div>' if lvl_chips else ''}
  </section>
  <section id="chapters">{"".join(chapter_blocks)}</section>
  {f'<section class="panel"><details><summary><strong>已识别 NPC 清单 ({len(ent.npcs_interacted)})</strong></summary><table><thead><tr><th>NPC</th><th>场景</th><th>坐标</th><th>次数</th><th>选项</th></tr></thead><tbody>{npc_rows}</tbody></table></details></section>' if npc_rows else ''}
</main>
<script>
document.querySelectorAll('.filters button').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const mode = btn.dataset.filter;
    document.querySelectorAll('.ep-card').forEach(card => {{
      const match = mode === 'all' || (mode === 'review' ? card.dataset.review === '1' : card.dataset.kind === mode);
      card.classList.toggle('hidden', !match);
    }});
  }});
}});
</script>
</body>
</html>
"""
