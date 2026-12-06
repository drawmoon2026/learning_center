"""CLI entrypoint for learning_center: list Wuying windows, record gameplay sessions, and digest timelines.

Usage:
  python -m learning_center.recorder.cli list-windows
  python -m learning_center.recorder.cli record --task shimen_demo [--window "黄金款Plus"] [--crop game] [--fps 15]
  python -m learning_center.recorder.cli digest learning_center/sessions/<session_dir>
"""
from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

from learning_center.recorder.host_input_hook import HostEventFilter, Win32HostInputListener
from learning_center.recorder.session_writer import SessionWriter, make_session_dir
from learning_center.recorder.wuying_capture import (
    FrameRingBuffer,
    GameRoiTracker,
    WuyingFrameCapture,
    list_wuying_windows,
    load_fallback_roi_from_machines,
    resolve_wuying_window,
)
from learning_center.schema import (
    DEFAULT_FPS,
    DEFAULT_KEYFRAME_FORMAT,
    DEFAULT_KEYFRAME_QUALITY,
    DEFAULT_POST_KEYFRAME_DELAY_MS,
    SessionMeta,
)

logger = logging.getLogger("learning_center.cli")
DEFAULT_SESSIONS_DIR = Path(__file__).resolve().parents[1] / "sessions"


def _parse_roi_arg(raw: Optional[str]) -> Optional[Tuple[int, int, int, int]]:
    if not raw:
        return None
    parts = [int(p.strip()) for p in raw.split(",")]
    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
        raise ValueError("--roi 必须为 x,y,w,h 且宽高为正整数")
    return (parts[0], parts[1], parts[2], parts[3])


def cmd_list_windows(_args: argparse.Namespace) -> int:
    wins = list_wuying_windows()
    if not wins:
        print("未检测到正在运行的无影云客户端窗口（stream_viewer.exe）。")
        return 0
    print(f"检测到 {len(wins)} 个无影云客户端窗口：")
    for idx, w in enumerate(wins, 1):
        fallback_roi = load_fallback_roi_from_machines(str(w["title"]))
        roi_str = f"预设ROI={fallback_roi}" if fallback_roi else "自动锚点识别"
        state = "已最小化" if w["minimized"] else f"{w['width']}x{w['height']}"
        print(f"  [{idx}] 标题: {w['title']} | HWND={w['hwnd']} | PID={w['pid']} | {state} | {roi_str}")
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    window_title = args.window
    if not window_title:
        wins = list_wuying_windows()
        if len(wins) == 1:
            window_title = str(wins[0]["title"])
            print(f"[auto] 自动选中唯一无影窗口: {window_title}")
        elif not wins:
            print("错误: 未检测到无影云客户端窗口，请先打开无影云桌面。", file=sys.stderr)
            return 2
        else:
            print("检测到多个无影窗口，请使用 --window 指定标题：", file=sys.stderr)
            for w in wins:
                print(f"  - {w['title']}", file=sys.stderr)
            return 2

    window = resolve_wuying_window(window_title, restore=False)
    manual_roi = _parse_roi_arg(args.roi)
    fallback_roi = manual_roi or load_fallback_roi_from_machines(window_title)

    start_mono_ns = time.monotonic_ns()
    ring_buffer = FrameRingBuffer()
    roi_tracker = GameRoiTracker(fallback_roi=fallback_roi)

    stop_event = threading.Event()
    bookmark_counter = [0]
    writer_holder: list[Optional[SessionWriter]] = [None]

    def on_frame(frame):
        w = writer_holder[0]
        if w is not None:
            w.submit_frame(frame)

    def on_roi_changed(new_roi, conf, t_ms):
        w = writer_holder[0]
        if w is not None:
            w.submit_system_event(
                "roi_update", t_ms, roi=new_roi, extra={"confidence": round(conf, 4)}
            )
            print(f"[roi] 检测到游戏窗口移动 -> {new_roi} (conf={conf:.3f})")

    def on_window_state(available: bool, reason: str, t_ms: int):
        w = writer_holder[0]
        if w is not None:
            w.submit_system_event(
                "window_restored" if available else "window_lost",
                t_ms,
                label=reason,
            )
        state_msg = "无影窗口恢复，继续录制" if available else f"无影窗口暂停/不可见 ({reason})"
        print(f"[window] {state_msg}")

    capture = WuyingFrameCapture(
        window,
        crop_mode=args.crop,
        fps=args.fps,
        roi_tracker=roi_tracker,
        ring_buffer=ring_buffer,
        start_mono_ns=start_mono_ns,
        on_frame=on_frame,
        on_roi_changed=on_roi_changed,
        on_window_state=on_window_state,
    )

    video_size, init_roi, init_conf = capture.start(wait_timeout_s=6.0, start_sampler=False)
    session_id, session_dir = make_session_dir(Path(args.out_dir), args.task)
    meta = SessionMeta(
        session_id=session_id,
        task_tag=args.task,
        note=args.note or "",
        started_at_iso=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        window_title=window_title,
        window_hwnd=int(window["hwnd"]),
        window_client_size=list(capture.client_size),
        crop_mode=args.crop,
        video_size=[int(video_size[0]), int(video_size[1])],
        fps=int(args.fps),
        keyframe_format=args.keyframe_format,
        keyframe_quality=int(args.keyframe_quality),
        post_keyframe_delay_ms=int(args.post_delay_ms),
        initial_game_roi=list(init_roi) if init_roi is not None else None,
        anchor_confidence=round(float(init_conf), 4) if init_conf is not None else None,
    )
    writer = SessionWriter(session_dir, meta, ring_buffer)
    writer_holder[0] = writer
    capture.start_sampling()

    event_filter = HostEventFilter(
        target_hwnd=int(window["hwnd"]),
        start_mono_ns=start_mono_ns,
        get_game_roi=lambda: roi_tracker.roi,
    )

    def on_input_event(ev):
        writer.submit_input(ev)

    def on_hotkey(action_name: str, t_ms: int):
        if action_name == "pause":
            event_filter.paused = not event_filter.paused
            capture.set_paused(event_filter.paused)
            writer.submit_system_event("pause" if event_filter.paused else "resume", t_ms)
            print("[paused] 已暂停录制（隐私安全态）" if event_filter.paused else "[resumed] 已恢复录制")
        elif action_name == "bookmark":
            bookmark_counter[0] += 1
            label = f"bookmark_{bookmark_counter[0]:02d}"
            writer.submit_system_event("bookmark", t_ms, label=label, capture_keyframe=True)
            print(f"[bookmark] 已插入书签: {label} @ {t_ms / 1000:.2f}s")
        elif action_name == "stop":
            print("[stop] 收到停止热键，正在安全封口会话...")
            stop_event.set()

    listener = Win32HostInputListener(
        event_filter,
        on_event=on_input_event,
        on_hotkey=on_hotkey,
    )

    def _sigint_handler(_signum, _frame):
        print("\n[stop] 收到 Ctrl+C，正在安全封口会话...")
        stop_event.set()

    prev_sigint = signal.signal(signal.SIGINT, _sigint_handler)

    try:
        listener.start()
        print("=" * 64)
        print(f"开始录制: {session_id}")
        print(f"  输出目录 : {session_dir}")
        print(f"  无影窗口 : {window_title} (HWND={window['hwnd']}, 客户区={capture.client_size[0]}x{capture.client_size[1]})")
        print(f"  视频规格 : {video_size[0]}x{video_size[1]} @ {args.fps} FPS ({meta.video_codec}), crop={args.crop}")
        print(f"  游戏 ROI : {init_roi} (anchor_conf={meta.anchor_confidence})")
        print("  控制热键 : Ctrl+Shift+F9 暂停/继续 | Ctrl+Shift+F8 书签打点 | Ctrl+Shift+F10 停止")
        print("=" * 64)

        while not stop_event.is_set():
            stop_event.wait(0.25)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        listener.stop()
        final_meta = writer.close(dropped_moves=event_filter.dropped_moves)
        capture.stop()

    print(
        f"录制完成: {final_meta.stats.duration_ms / 1000:.1f}s | "
        f"帧={final_meta.stats.frame_count} | 事件={final_meta.stats.event_count} | "
        f"关键图={final_meta.stats.keyframe_count} | 书签={final_meta.stats.bookmark_count}"
    )

    if not args.no_digest:
        from learning_center.postprocess.timeline_report import build_session_digest

        steps_path, html_path = build_session_digest(session_dir)
        print(f"已生成任务线摘要: {steps_path}")
        print(f"已生成可视化时间轴: {html_path}")
    print(f"校验输出合标命令: python -m learning_center.recorder.cli validate \"{session_dir}\"")
    return 0


def cmd_digest(args: argparse.Namespace) -> int:
    from learning_center.postprocess.timeline_report import build_session_digest

    session_dir = Path(args.session_dir).resolve()
    if not session_dir.is_dir():
        print(f"错误: 会话目录不存在: {session_dir}", file=sys.stderr)
        return 2
    steps_path, html_path = build_session_digest(session_dir)
    print(f"已生成步骤流: {steps_path}")
    print(f"已生成时间轴: {html_path}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from learning_center.loader import validate_session

    report = validate_session(Path(args.session_dir), check_video=not args.skip_video)
    status = "PASS" if report.ok else "FAIL"
    print(
        f"[{status}] {report.session_dir} | schema=v{report.schema_version} | "
        f"frames={report.frame_count} | events={report.event_count} | steps={report.step_count}"
    )
    for warn in report.warnings:
        print(f"  [WARN] {warn}")
    for err in report.errors:
        print(f"  [ERR]  {err}", file=sys.stderr)
    return 0 if report.ok else 1


def cmd_export_schema(args: argparse.Namespace) -> int:
    from learning_center.loader import SCHEMAS_DIR, export_json_schemas
    from learning_center.parser.schema import export_parser_json_schemas

    out_dir = Path(args.out) if args.out else SCHEMAS_DIR
    written = export_json_schemas(out_dir)
    written.extend(export_parser_json_schemas(out_dir / "parser"))
    for path in written:
        print(f"已导出 JSON Schema: {path}")
    return 0


def cmd_parse(args: argparse.Namespace) -> int:
    from learning_center.parser.pipeline import parse_session

    session_dir = Path(args.session_dir).resolve()
    if not session_dir.is_dir():
        print(f"错误: 会话目录不存在: {session_dir}", file=sys.stderr)
        return 2
    wf = parse_session(
        session_dir,
        reuse_cache=not args.no_cache,
        probe_gaps=not args.no_probe_gaps,
        gap_sec=float(args.gap_sec),
        gap_step_sec=float(args.gap_step_sec),
        enable_local_ocr=bool(args.local_ocr),
        with_vlm=bool(args.with_vlm),
        max_vlm_items=int(args.max_vlm_items),
        write_html=not args.no_html,
        workers=int(args.workers),
    )
    st = wf.stats
    print(
        f"解析完成: {wf.session_id} | 耗时={st.elapsed_ms / 1000:.2f}s | "
        f"章节={st.chapters_count} | 环节={st.episodes_count} | "
        f"步骤={st.total_steps}(有效={st.effective_steps},噪音={st.noise_steps}) | "
        f"帧状态={st.frame_states_count}(补采={st.gap_probe_states_count}) | "
        f"OCR调用={st.ocr_calls} | 缓存命中={st.cache_hits} | 待复核={st.review_queue_count}"
    )
    print(f"  工作流摘要: {session_dir / 'parsed' / 'workflow.md'}")
    if not args.no_html:
        print(f"  可视化报告: {session_dir / 'parsed' / 'report.html'}")
    return 0


def cmd_validate_parsed(args: argparse.Namespace) -> int:
    from learning_center.parser.pipeline import validate_parsed_session

    report = validate_parsed_session(Path(args.session_dir))
    status = "PASS" if report.ok else "FAIL"
    print(
        f"[{status}] {report.parsed_dir} | parser_schema=v{report.parser_schema_version} | "
        f"frames={report.frame_states_count} | steps={report.enriched_steps_count} | "
        f"episodes={report.episodes_count} | chapters={report.chapters_count}"
    )
    for warn in report.warnings:
        print(f"  [WARN] {warn}")
    for err in report.errors:
        print(f"  [ERR]  {err}", file=sys.stderr)
    return 0 if report.ok else 1


def cmd_backfill_keyframes(args: argparse.Namespace) -> int:
    from learning_center.postprocess.keyframe_backfill import backfill_session_keyframes

    session_dir = Path(args.session_dir).resolve()
    res = backfill_session_keyframes(
        session_dir,
        keyframe_format=args.format,
        quality=int(args.quality),
        migrate_existing=bool(args.migrate_existing),
        rebuild_digest=not args.no_digest,
    )
    print(
        f"关键帧处理完成: 新写入={res.written_keyframes} | 复用已有={res.existing_keyframes} | "
        f"清理旧图={res.removed_legacy_files} | 更新事件={res.updated_events} | "
        f"扫描视频帧={res.total_video_frames_scanned}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m learning_center.recorder.cli",
        description="HAF learning_center — 宿主机无影云画面与键鼠同步录制工具",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-windows", help="列出宿主机当前可见的无影云客户端窗口")
    p_list.set_defaults(func=cmd_list_windows)

    p_rec = sub.add_parser("record", help="开始录制无影云客户端画面与键鼠操作")
    p_rec.add_argument("--window", default="", help="无影窗口精确标题（仅开 1 个无影窗时可省略）")
    p_rec.add_argument("--task", required=True, help="任务线/日常标签，例如 zhua_gui、shanhe、日常押镖")
    p_rec.add_argument("--crop", choices=["game", "wuying"], default="game", help="录制裁剪模式（默认 game=1024x768 纯游戏区）")
    p_rec.add_argument("--roi", default="", help="手动指定游戏 ROI（x,y,w,h），不填则自动锚点定位")
    p_rec.add_argument("--fps", type=int, default=DEFAULT_FPS, help=f"视频采样帧率（默认 {DEFAULT_FPS}）")
    p_rec.add_argument(
        "--keyframe-format",
        choices=["webp", "png"],
        default=DEFAULT_KEYFRAME_FORMAT,
        help=f"关键帧图片格式（默认 {DEFAULT_KEYFRAME_FORMAT}）",
    )
    p_rec.add_argument(
        "--keyframe-quality",
        type=int,
        default=DEFAULT_KEYFRAME_QUALITY,
        help=f"WebP 关键帧质量 1-100（默认 {DEFAULT_KEYFRAME_QUALITY}）",
    )
    p_rec.add_argument("--post-delay-ms", type=int, default=DEFAULT_POST_KEYFRAME_DELAY_MS, help="动作后结果关键帧延迟毫秒")
    p_rec.add_argument("--note", default="", help="会话备注")
    p_rec.add_argument("--out-dir", default=str(DEFAULT_SESSIONS_DIR), help="会话输出根目录")
    p_rec.add_argument("--no-digest", action="store_true", help="停止后不自动生成 steps.jsonl 和 timeline.html")
    p_rec.set_defaults(func=cmd_record)

    p_dig = sub.add_parser("digest", help="离线聚合指定会话目录，生成 steps.jsonl 与 timeline.html")
    p_dig.add_argument("session_dir", help="会话目录路径")
    p_dig.set_defaults(func=cmd_digest)

    p_val = sub.add_parser("validate", help="按 OUTPUT_SPEC 校验会话目录完整性")
    p_val.add_argument("session_dir", help="会话目录路径")
    p_val.add_argument("--skip-video", action="store_true", help="跳过 video.mp4 解码帧数核验")
    p_val.set_defaults(func=cmd_validate)

    p_sch = sub.add_parser("export-schema", help="导出 Pydantic JSON Schema 至 schemas/ 目录")
    p_sch.add_argument("--out", default="", help="输出目录（默认 learning_center/schemas）")
    p_sch.set_defaults(func=cmd_export_schema)

    p_parse = sub.add_parser("parse", help="离线运行四层语义解析流水线并在 <session_dir>/parsed/ 输出结构化报告")
    p_parse.add_argument("session_dir", help="会话目录路径")
    p_parse.add_argument("--no-cache", action="store_true", help="忽略已有 parsed/frame_states.jsonl 缓存全量重算")
    p_parse.add_argument("--no-probe-gaps", action="store_true", help="不对长空档稀疏补抽 video.mp4 帧")
    p_parse.add_argument("--gap-sec", type=float, default=5.0, help="长空档判定秒数（默认 5.0）")
    p_parse.add_argument("--gap-step-sec", type=float, default=4.0, help="长空档稀疏抽帧步长秒数（默认 4.0）")
    p_parse.add_argument("--local-ocr", action="store_true", help="对未命名交互点击开启局部小窗 OCR")
    p_parse.add_argument("--with-vlm", action="store_true", help="对 review_queue 片段启用可选 VLM 精标")
    p_parse.add_argument("--max-vlm-items", type=int, default=50, help="单会话 VLM 精标上限（默认 50）")
    p_parse.add_argument("--no-html", action="store_true", help="跳过生成 parsed/report.html")
    p_parse.add_argument("--workers", type=int, default=0, help="L1 并行进程数（0=自动，1=单进程）")
    p_parse.set_defaults(func=cmd_parse)

    p_vp = sub.add_parser("validate-parsed", help="按 PARSER_SPEC 校验 <session_dir>/parsed/ 产物完整性")
    p_vp.add_argument("session_dir", help="会话目录路径")
    p_vp.set_defaults(func=cmd_validate_parsed)

    p_bf = sub.add_parser("backfill-keyframes", help="从 video.mp4 离线补齐或迁移压缩 pre/post 关键帧并重建时间轴")
    p_bf.add_argument("session_dir", help="会话目录路径")
    p_bf.add_argument("--format", choices=["webp", "png"], default=DEFAULT_KEYFRAME_FORMAT, help="目标关键帧格式（默认 webp）")
    p_bf.add_argument("--quality", type=int, default=DEFAULT_KEYFRAME_QUALITY, help="WebP 质量（默认 90）")
    p_bf.add_argument("--migrate-existing", action="store_true", help="将已有旧关键帧迁移为按帧号去重的目标格式并清理旧文件")
    p_bf.add_argument("--no-digest", action="store_true", help="补齐后不重新生成 steps.jsonl 和 timeline.html")
    p_bf.set_defaults(func=cmd_backfill_keyframes)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
