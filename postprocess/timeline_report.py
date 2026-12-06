"""Generate offline `steps.jsonl` and self-contained `timeline.html` for questline / daily workflow review."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import List, Optional, Tuple

from learning_center.postprocess.action_aggregator import (
    aggregate_events,
    load_events,
    write_steps_jsonl,
)
from learning_center.schema import SessionMeta, StepRecord


def _fmt_time(t_ms: int) -> str:
    secs, ms = divmod(max(0, int(t_ms)), 1000)
    mins, secs = divmod(secs, 60)
    return f"{mins:02d}:{secs:02d}.{ms:03d}"


def _badge_class(step: StepRecord) -> str:
    if step.type in ("click", "double_click", "drag"):
        return "badge-mouse"
    if step.type in ("hotkey", "key_press"):
        return "badge-key"
    if step.type == "bookmark":
        return "badge-bookmark"
    if step.type == "scroll":
        return "badge-scroll"
    return "badge-state"


def _filter_group(step: StepRecord) -> str:
    if step.type in ("click", "double_click", "drag", "scroll"):
        return "mouse"
    if step.type in ("hotkey", "key_press"):
        return "key"
    if step.type == "bookmark":
        return "bookmark"
    return "state"


def _render_marker_svg(step: StepRecord, video_w: int, video_h: int, crop_mode: str) -> str:
    xy = step.game_xy if crop_mode == "game" else (step.wuying_xy or step.game_xy)
    if not xy or video_w <= 0 or video_h <= 0:
        return ""
    x, y = xy[0], xy[1]
    if not (0 <= x <= video_w and 0 <= y <= video_h):
        return ""

    parts: List[str] = []
    if step.type == "drag" and step.end_game_xy:
        ex, ey = step.end_game_xy[0], step.end_game_xy[1]
        parts.append(
            f'<line x1="{x}" y1="{y}" x2="{ex}" y2="{ey}" '
            'stroke="#f59e0b" stroke-width="4" stroke-dasharray="10 6" />'
        )
        parts.append(f'<circle cx="{ex}" cy="{ey}" r="10" fill="none" stroke="#f59e0b" stroke-width="3" />')

    color = "#ef4444" if step.button != "right" else "#38bdf8"
    parts.append(f'<circle cx="{x}" cy="{y}" r="18" fill="none" stroke="{color}" stroke-width="3.5" />')
    parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}" />')
    parts.append(
        f'<line x1="{x - 24}" y1="{y}" x2="{x + 24}" y2="{y}" stroke="{color}" stroke-width="1.8" opacity="0.85" />'
    )
    parts.append(
        f'<line x1="{x}" y1="{y - 24}" x2="{x}" y2="{y + 24}" stroke="{color}" stroke-width="1.8" opacity="0.85" />'
    )
    return (
        f'<svg class="overlay" viewBox="0 0 {video_w} {video_h}" preserveAspectRatio="none">'
        + "".join(parts)
        + "</svg>"
    )


def render_timeline_html(meta: SessionMeta, steps: List[StepRecord], session_dir: Path) -> str:
    vw = int(meta.video_size[0]) if len(meta.video_size) >= 2 else 1024
    vh = int(meta.video_size[1]) if len(meta.video_size) >= 2 else 768

    cards: List[str] = []
    for s in steps:
        group = _filter_group(s)
        badge_cls = _badge_class(s)
        time_str = _fmt_time(s.t_start_ms)
        dur_str = f"{s.duration_ms}ms" if s.duration_ms else "-"
        coord_html = ""
        if s.game_xy is not None:
            flag = "" if s.in_game is not False else ' <span class="warn">(游戏区外)</span>'
            coord_html = f'<span class="coord">game=({s.game_xy[0]}, {s.game_xy[1]}){flag}</span>'
            if s.end_game_xy is not None:
                coord_html += f' <span class="coord">→ ({s.end_game_xy[0]}, {s.end_game_xy[1]})</span>'

        pre_exists = bool(s.pre_keyframe and (session_dir / s.pre_keyframe).exists())
        post_exists = bool(s.post_keyframe and (session_dir / s.post_keyframe).exists())

        media_parts: List[str] = []
        if pre_exists and s.pre_keyframe:
            svg = _render_marker_svg(s, vw, vh, meta.crop_mode)
            src = html.escape(s.pre_keyframe, quote=True)
            media_parts.append(
                f'<figure class="shot"><figcaption>动作前 Pre (frame #{s.frame_start})</figcaption>'
                f'<div class="shot-wrap"><img src="{src}" loading="lazy" onclick="openZoom(this.src)" />{svg}</div></figure>'
            )
        if post_exists and s.post_keyframe:
            src = html.escape(s.post_keyframe, quote=True)
            media_parts.append(
                f'<figure class="shot"><figcaption>动作后 Post (+{meta.post_keyframe_delay_ms}ms)</figcaption>'
                f'<div class="shot-wrap"><img src="{src}" loading="lazy" onclick="openZoom(this.src)" /></div></figure>'
            )

        media_html = f'<div class="shots">{"".join(media_parts)}</div>' if media_parts else ""
        cards.append(
            f'<article class="card" data-group="{group}" data-step="{s.step_idx}" data-time="{time_str}">'
            f'<div class="card-head">'
            f'<span class="idx">#{s.step_idx:03d}</span>'
            f'<span class="badge {badge_cls}">{html.escape(s.type.upper())}</span>'
            f'<strong class="summary">{html.escape(s.summary)}</strong>'
            f'{coord_html}'
            f'<span class="meta-right">{time_str} · 耗时 {dur_str}</span>'
            f'</div>'
            f'{media_html}'
            f'</article>'
        )

    title_text = html.escape(f"{meta.task_tag} · {meta.session_id}")
    note_html = f'<p class="note">备注: {html.escape(meta.note)}</p>' if meta.note else ""
    roi_text = html.escape(str(meta.initial_game_roi))
    duration_s = f"{meta.stats.duration_ms / 1000:.1f}s"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>示教时间轴 - {title_text}</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#e2e8f0; --muted:#94a3b8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; background:var(--bg); color:var(--text); }}
  header {{ position:sticky; top:0; z-index:10; background:#0b1220ee; backdrop-filter:blur(8px); border-bottom:1px solid var(--border); padding:14px 20px; }}
  h1 {{ margin:0 0 6px; font-size:18px; }}
  .stats {{ font-size:13px; color:var(--muted); display:flex; flex-wrap:wrap; gap:14px; }}
  .note {{ margin:6px 0 0; font-size:13px; color:#cbd5e1; }}
  .filters {{ margin-top:10px; display:flex; gap:8px; flex-wrap:wrap; align-items:center; }}
  .filters button {{ background:#1e293b; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:5px 12px; cursor:pointer; font-size:12px; }}
  .filters button.active {{ background:#2563eb; border-color:#3b82f6; }}
  .pager {{ margin-left:auto; display:flex; gap:6px; align-items:center; flex-wrap:wrap; font-size:12px; color:var(--muted); }}
  .pager input, .pager select {{ background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:4px 8px; font-size:12px; }}
  .pager input {{ width:76px; }}
  .pager button:disabled {{ opacity:0.4; cursor:not-allowed; }}
  .card.highlight {{ border-color:#38bdf8; box-shadow:0 0 0 2px #38bdf855; }}
  main {{ max-width:1280px; margin:16px auto 64px; padding:0 16px; display:flex; flex-direction:column; gap:12px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }}
  .card.hidden {{ display:none; }}
  .card-head {{ display:flex; align-items:center; flex-wrap:wrap; gap:10px; font-size:14px; }}
  .idx {{ color:var(--muted); font-family:monospace; }}
  .badge {{ font-size:11px; font-weight:700; padding:2px 8px; border-radius:999px; letter-spacing:0.4px; }}
  .badge-mouse {{ background:#7f1d1d; color:#fecaca; }}
  .badge-key {{ background:#1e3a8a; color:#bfdbfe; }}
  .badge-bookmark {{ background:#713f12; color:#fef08a; }}
  .badge-scroll {{ background:#14532d; color:#bbf7d0; }}
  .badge-state {{ background:#334155; color:#cbd5e1; }}
  .coord {{ font-family:monospace; font-size:12px; color:#38bdf8; }}
  .warn {{ color:#fbbf24; }}
  .meta-right {{ margin-left:auto; font-family:monospace; font-size:12px; color:var(--muted); }}
  .shots {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(320px, 1fr)); gap:12px; margin-top:10px; }}
  .shot {{ margin:0; }}
  .shot figcaption {{ font-size:12px; color:var(--muted); margin-bottom:4px; }}
  .shot-wrap {{ position:relative; width:100%; border-radius:6px; overflow:hidden; border:1px solid var(--border); background:#020617; }}
  .shot-wrap img {{ display:block; width:100%; height:auto; cursor:zoom-in; }}
  .overlay {{ position:absolute; inset:0; width:100%; height:100%; pointer-events:none; }}
  #modal {{ position:fixed; inset:0; background:#000000cc; display:none; align-items:center; justify-content:center; z-index:50; cursor:zoom-out; padding:24px; }}
  #modal img {{ max-width:96vw; max-height:94vh; border-radius:8px; border:1px solid #475569; }}
</style>
</head>
<body>
<header>
  <h1>示教任务线时间轴：{title_text}</h1>
  <div class="stats">
    <span>窗口: {html.escape(meta.window_title)}</span>
    <span>视频: {vw}×{vh} @ {meta.fps} FPS ({html.escape(meta.video_codec)}, crop={html.escape(meta.crop_mode)})</span>
    <span>ROI: {roi_text}</span>
    <span>时长: {duration_s}</span>
    <span>视频帧: {meta.stats.frame_count}</span>
    <span>原始事件: {meta.stats.event_count}</span>
    <span>聚合步骤: {len(steps)}</span>
  </div>
  {note_html}
  <div class="filters">
    <button class="active" onclick="setFilter('all', this)">全部 ({len(steps)})</button>
    <button onclick="setFilter('mouse', this)">鼠标交互</button>
    <button onclick="setFilter('key', this)">键盘/快捷键</button>
    <button onclick="setFilter('bookmark', this)">书签节点</button>
    <button onclick="setFilter('state', this)">状态/ROI变更</button>
    <div class="pager">
      <button id="btn-prev" onclick="changePage(-1)">上一页</button>
      <span id="page-info">第 1 / 1 页</span>
      <button id="btn-next" onclick="changePage(1)">下一页</button>
      <select id="page-size" onchange="setPageSize(this.value)">
        <option value="50">50 步/页</option>
        <option value="100" selected>100 步/页</option>
        <option value="200">200 步/页</option>
        <option value="0">全部显示</option>
      </select>
      <input id="jump-step" type="number" min="1" max="{max(1, len(steps))}" placeholder="跳步骤#" onkeydown="if(event.key==='Enter') jumpToStep()" />
      <button onclick="jumpToStep()">跳转</button>
    </div>
  </div>
</header>
<main>
{"".join(cards) if cards else '<div class="card">本会话暂无记录到的交互步骤。</div>'}
</main>
<div id="modal" onclick="this.style.display='none'"><img id="modal-img" src="" /></div>
<script>
let currentGroup = 'all';
let currentPage = 1;
let pageSize = 100;

function getFilteredCards() {{
  return Array.from(document.querySelectorAll('.card[data-group]')).filter(
    el => currentGroup === 'all' || el.dataset.group === currentGroup
  );
}}

function renderPage() {{
  const allCards = Array.from(document.querySelectorAll('.card[data-group]'));
  const filtered = getFilteredCards();
  const effSize = pageSize > 0 ? pageSize : Math.max(1, filtered.length);
  const totalPages = Math.max(1, Math.ceil(filtered.length / effSize));
  if (currentPage > totalPages) currentPage = totalPages;
  if (currentPage < 1) currentPage = 1;
  const start = (currentPage - 1) * effSize;
  const end = start + effSize;
  const visibleSet = new Set(filtered.slice(start, end));

  allCards.forEach(el => el.classList.toggle('hidden', !visibleSet.has(el)));

  const slice = filtered.slice(start, end);
  const span = slice.length ? ` (${{slice[0].dataset.time}} ~ ${{slice[slice.length - 1].dataset.time}})` : '';
  document.getElementById('page-info').textContent = `第 ${{currentPage}} / ${{totalPages}} 页 · 共 ${{filtered.length}} 步${{span}}`;
  document.getElementById('btn-prev').disabled = currentPage <= 1;
  document.getElementById('btn-next').disabled = currentPage >= totalPages;
}}

function setFilter(group, btn) {{
  document.querySelectorAll('.filters > button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  currentGroup = group;
  currentPage = 1;
  renderPage();
  window.scrollTo({{ top: 0, behavior: 'smooth' }});
}}

function changePage(delta) {{
  currentPage += delta;
  renderPage();
  window.scrollTo({{ top: 0, behavior: 'smooth' }});
}}

function setPageSize(val) {{
  pageSize = parseInt(val, 10) || 0;
  currentPage = 1;
  renderPage();
}}

function jumpToStep() {{
  const target = parseInt(document.getElementById('jump-step').value, 10);
  if (!target) return;
  const filtered = getFilteredCards();
  const idx = filtered.findIndex(el => parseInt(el.dataset.step, 10) === target);
  if (idx < 0) return;
  if (pageSize > 0) currentPage = Math.floor(idx / pageSize) + 1;
  renderPage();
  const el = filtered[idx];
  el.classList.add('highlight');
  el.scrollIntoView({{ behavior: 'smooth', block: 'center' }});
  setTimeout(() => el.classList.remove('highlight'), 2200);
}}

function openZoom(src) {{
  document.getElementById('modal-img').src = src;
  document.getElementById('modal').style.display = 'flex';
}}

renderPage();
</script>
</body>
</html>
"""


def build_session_digest(session_dir: Path) -> Tuple[Path, Path]:
    """Read `meta.json` + `events.jsonl` from `session_dir`, writing `steps.jsonl` and `timeline.html`."""
    session_dir = Path(session_dir)
    meta_path = session_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"缺少会话元数据文件: {meta_path}")
    meta = SessionMeta.model_validate(json.loads(meta_path.read_text(encoding="utf-8")))
    events = load_events(session_dir / "events.jsonl")
    steps = aggregate_events(events)

    steps_path = write_steps_jsonl(steps, session_dir / "steps.jsonl")
    html_path = session_dir / "timeline.html"
    html_path.write_text(render_timeline_html(meta, steps, session_dir), encoding="utf-8")
    return steps_path, html_path
