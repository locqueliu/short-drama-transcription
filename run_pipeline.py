from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import List, Optional

# Ensure UTF-8 and unbuffered line output on Windows PowerShell / background tasks
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)

from src.config import CACHE_DIR, GEMINI_MODEL, MAX_CONCURRENCY, OUTPUT_DIR
from src.media_prep import discover_raw_videos
from src.pipeline import ShortDramaPipeline


def parse_episode_spec(spec: Optional[str]) -> Optional[List[int]]:
    if not spec or spec.strip().lower() == "all":
        return None
    nums: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            for n in range(int(a), int(b) + 1):
                nums.add(n)
        elif part:
            nums.add(int(part))
    return sorted(nums)


def main() -> None:
    parser = argparse.ArgumentParser(description="纯视频高并发短剧多模态中间态转录流水线 (Zero-Prior IR v2)")
    parser.add_argument("--video-dir", type=str, required=True, help="包含 第XX集.mp4 裸视频文件的目录")
    parser.add_argument("--episodes", type=str, default="1-5", help="集数范围，如 '1-5', '1,3,8', 或 'all'")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["local-prep", "scout-and-bible", "refresh-acoustic", "deep-and-compile", "all"],
        help="执行阶段",
    )
    parser.add_argument("--concurrency", type=int, default=MAX_CONCURRENCY, help="API 最大并发线程数")
    parser.add_argument("--model", type=str, default=GEMINI_MODEL, help="使用的多模态推理模型")
    parser.add_argument("--output-dir", type=str, default="", help="输出目录（默认自动按剧名分目录）")
    parser.add_argument("--cache-dir", type=str, default="", help="缓存目录（默认自动按剧名分目录）")
    args = parser.parse_args()

    video_dir = Path(args.video_dir)
    import re
    slug = re.sub(r'[<>:"/\\|?*]+', "_", video_dir.name).strip()
    out_dir = Path(args.output_dir) if args.output_dir else (OUTPUT_DIR / slug)
    c_dir = Path(args.cache_dir) if args.cache_dir else (CACHE_DIR / slug)

    ep_nums = parse_episode_spec(args.episodes)
    episodes = discover_raw_videos(video_dir, ep_nums)
    if not episodes:
        raise SystemExit(f"未在 {video_dir} 下找到匹配的集数 MP4 视频文件！")

    print(f"=== 短剧纯视频转录流水线 | 剧集: {video_dir.name} | 目标集数: {[e.episode_num for e in episodes]} | 模型: {args.model} | 并发: {args.concurrency} ===")
    pipe = ShortDramaPipeline(
        video_dir=video_dir,
        output_dir=out_dir,
        cache_dir=c_dir,
        concurrency=args.concurrency,
        model=args.model,
    )

    if args.stage in ("local-prep", "all"):
        pipe.run_local_prep(episodes)

    if args.stage in ("scout-and-bible", "all"):
        bible, _ = pipe.run_scout_and_bible(episodes)
        if args.stage == "all" and bible.proper_noun_glossary:
            hotwords = "、".join(bible.proper_noun_glossary[:60])
            print(f"[Hotwords Refresh] 使用视觉确认的专有名词热词刷新本地声学参考轨: {hotwords}")
            pipe.run_local_prep(episodes, hotwords=hotwords)

    if args.stage == "refresh-acoustic":
        import json
        from src.schemas import SeriesBible
        bible = SeriesBible.model_validate_json((out_dir / "series_bible.json").read_text(encoding="utf-8"))
        hotwords = ", ".join(bible.proper_noun_glossary[:60])
        pipe.run_local_prep(episodes, hotwords=hotwords)

    if args.stage in ("deep-and-compile", "all"):
        pipe.run_deep_and_compile(episodes)


if __name__ == "__main__":
    main()
