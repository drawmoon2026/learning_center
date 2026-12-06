"""Standalone CLI entrypoint: `python -m learning_center.parser <session_dir>`."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

from learning_center.parser.pipeline import parse_session, validate_parsed_session
from learning_center.parser.vlm_enricher import DEFAULT_MAX_VLM_ITEMS


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(
        prog="python -m learning_center.parser",
        description="HAF learning_center 离线四层语义解析工具（PARSER_SPEC v1）",
    )
    parser.add_argument("session_dir", help="会话目录路径")
    parser.add_argument("--no-cache", action="store_true", help="忽略已有 frame_states.jsonl 缓存全量重算")
    parser.add_argument("--no-probe-gaps", action="store_true", help="不对长空档稀疏补抽 video.mp4 帧")
    parser.add_argument("--gap-sec", type=float, default=5.0, help="判定被动长空档的阈值秒数（默认 5.0）")
    parser.add_argument("--gap-step-sec", type=float, default=4.0, help="长空档稀疏抽帧步长秒数（默认 4.0）")
    parser.add_argument("--local-ocr", action="store_true", help="对未命名交互点击开启局部小窗 OCR")
    parser.add_argument("--with-vlm", action="store_true", help="对 review_queue 片段启用可选 VLM 精标")
    parser.add_argument("--max-vlm-items", type=int, default=DEFAULT_MAX_VLM_ITEMS, help="单会话 VLM 精标上限")
    parser.add_argument("--no-html", action="store_true", help="跳过生成 parsed/report.html")
    parser.add_argument("--validate-only", action="store_true", help="仅校验已有 parsed/ 产物合标性")
    args = parser.parse_args(argv)

    session_dir = Path(args.session_dir).resolve()
    if not session_dir.is_dir():
        print(f"错误: 会话目录不存在: {session_dir}", file=sys.stderr)
        return 2

    if args.validate_only:
        rep = validate_parsed_session(session_dir)
        status = "PASS" if rep.ok else "FAIL"
        print(
            f"[{status}] {rep.parsed_dir} | parser_schema=v{rep.parser_schema_version} | "
            f"frames={rep.frame_states_count} | steps={rep.enriched_steps_count} | "
            f"episodes={rep.episodes_count} | chapters={rep.chapters_count}"
        )
        for w in rep.warnings:
            print(f"  [WARN] {w}")
        for e in rep.errors:
            print(f"  [ERR]  {e}", file=sys.stderr)
        return 0 if rep.ok else 1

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


if __name__ == "__main__":
    raise SystemExit(main())
