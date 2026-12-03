from __future__ import annotations
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional
import yaml

from .acoustic import LocalAcousticExtractor, format_acoustic_slice
from .config import (
    CACHE_DIR,
    DEEP_FPS,
    DEEP_WINDOW_OVERLAP_SEC,
    DEEP_WINDOW_SEC,
    GEMINI_MODEL,
    MAX_CONCURRENCY,
    OUTPUT_DIR,
    SCOUT_FPS,
    ZOOM_FPS,
)
from .llm_client import GeminiClient, VideoAttachment
from .media_prep import (
    EpisodeVideoInfo,
    build_character_roster_card,
    detect_recap_overlap,
    discover_raw_videos,
    encode_watermarked_video_clip,
    format_mmss,
    parse_timecode_sec,
)
from .schemas import (
    EpisodeIR,
    EpisodeScoutReport,
    SeriesBible,
    WindowBreakdownResult,
)


def compute_windows(
    duration_sec: float,
    win_sec: float = DEEP_WINDOW_SEC,
    overlap_sec: float = DEEP_WINDOW_OVERLAP_SEC,
) -> List[tuple[int, float, float]]:
    if duration_sec <= win_sec + 22.0:
        return [(0, 0.0, round(duration_sec, 2))]
    # Split cleanly into balanced ~90-105s segments with overlap so inline MP4 stays ~4-6 MB
    n_wins = max(2, int(round(duration_sec / win_sec)))
    eff_step = (duration_sec - overlap_sec) / n_wins
    windows: List[tuple[int, float, float]] = []
    for i in range(n_wins):
        s = round(max(0.0, i * eff_step), 2)
        e = round(duration_sec if i == n_wins - 1 else min(duration_sec, s + eff_step + overlap_sec), 2)
        windows.append((i, s, e))
    return windows


class ShortDramaPipeline:
    def __init__(
        self,
        video_dir: Path,
        output_dir: Path = OUTPUT_DIR,
        cache_dir: Path = CACHE_DIR,
        concurrency: int = MAX_CONCURRENCY,
        model: str = GEMINI_MODEL,
    ) -> None:
        self.video_dir = video_dir
        self.output_dir = output_dir
        self.cache_dir = cache_dir
        self.concurrency = concurrency
        self.model = model
        self.client = GeminiClient(default_model=model)
        self.acoustic_extractor = LocalAcousticExtractor(model_size="medium")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Stage 0: Pure Local Deterministic Prep (Sandbox-safe, zero network)
    # ------------------------------------------------------------------
    def run_local_prep(self, episodes: List[EpisodeVideoInfo], hotwords: Optional[str] = None) -> Dict[int, dict]:
        print(f"[Stage 0] 开始压制带硬烙时间码水印的原生音画视频流，共 {len(episodes)} 集...")
        prep_meta_path = self.cache_dir / "native_prep_meta.json"
        prep_meta: Dict[str, dict] = {}
        if prep_meta_path.exists():
            prep_meta = json.loads(prep_meta_path.read_text(encoding="utf-8"))

        all_disk_videos = {v.episode_num: v for v in discover_raw_videos(self.video_dir)}

        def _prep_watermarked_videos(v: EpisodeVideoInfo) -> tuple[int, dict]:
            ep_key = f"ep_{v.episode_num:02d}"
            prev_v = all_disk_videos.get(v.episode_num - 1)
            if prev_v is not None:
                overlap_info = detect_recap_overlap(prev_v.path, prev_v.duration_sec, v.path, v.duration_sec)
            else:
                overlap_info = {"has_overlap": False, "overlap_end_sec": 0.0, "confidence": 0.0}

            # 1. Full-episode 540p watermarked MP4 for Scout pass (~6-8 MB)
            scout_mp4 = encode_watermarked_video_clip(
                v.path,
                self.cache_dir / ep_key / "scout_wm.mp4",
                0.0,
                v.duration_sec,
                width=540,
                height=960,
                crf=28,
                audio_bitrate="48k",
            )

            # 2. Balanced ~95s 540p high-clarity watermarked MP4 chunks for 2.0 FPS Deep pass (~4-5 MB each)
            wins = compute_windows(v.duration_sec)
            win_records = []
            for w_idx, w_s, w_e in wins:
                w_mp4 = encode_watermarked_video_clip(
                    v.path,
                    self.cache_dir / ep_key / f"deep_wm_{w_idx:02d}.mp4",
                    w_s,
                    w_e,
                    width=540,
                    height=960,
                    crf=25,
                    audio_bitrate="64k",
                )
                win_records.append({
                    "window_index": w_idx,
                    "start_sec": w_s,
                    "end_sec": w_e,
                    "video_clip": str(w_mp4),
                    "size_mb": round(w_mp4.stat().st_size / (1024 * 1024), 2),
                })

            return v.episode_num, {
                "episode_num": v.episode_num,
                "video_path": str(v.path),
                "duration_sec": round(v.duration_sec, 2),
                "overlap": overlap_info,
                "scout_video": str(scout_mp4),
                "scout_size_mb": round(scout_mp4.stat().st_size / (1024 * 1024), 2),
                "windows": win_records,
            }

        with ThreadPoolExecutor(max_workers=min(5, len(episodes) or 1)) as pool:
            futs = [pool.submit(_prep_watermarked_videos, v) for v in episodes]
            for fut in as_completed(futs):
                ep_num, info = fut.result()
                prep_meta[str(ep_num)] = info
                ov = info["overlap"]
                print(
                    f"  [Watermarked MP4] 第{ep_num:02d}集 ({info['duration_sec']}s): "
                    f"Scout={info['scout_size_mb']}MB, Deep分片={len(info['windows'])}段, "
                    f"片头回叠={ov['overlap_end_sec']}s"
                )

        # Reuse existing acoustic cache if already generated, otherwise compute
        for v in episodes:
            ac_path = self.cache_dir / f"ep_{v.episode_num:02d}" / "acoustic.json"
            ac = self.acoustic_extractor.analyze_episode_audio(
                v.path,
                ac_path,
                hotwords_prompt=hotwords,
                force_recompute=bool(hotwords),
            )
            prep_meta[str(v.episode_num)]["acoustic_path"] = str(ac_path)
            print(f"  [Acoustic Track] 第{v.episode_num:02d}集: 已就绪 ({len(ac['utterances'])} 段基频参考)")

        prep_meta_path.write_text(json.dumps(prep_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {int(k): v for k, v in prep_meta.items()}

    # ------------------------------------------------------------------
    # Pass 1: Native Audio+Video Scout Pass + Global Series Bible + Roster
    # ------------------------------------------------------------------
    def run_scout_and_bible(self, episodes: List[EpisodeVideoInfo]) -> tuple[SeriesBible, Optional[Path]]:
        prep_meta = json.loads((self.cache_dir / "native_prep_meta.json").read_text(encoding="utf-8"))
        scout_dir = self.cache_dir / "scout_reports"
        scout_dir.mkdir(parents=True, exist_ok=True)

        def _scout_one(v: EpisodeVideoInfo) -> EpisodeScoutReport:
            out_file = scout_dir / f"scout_ep_{v.episode_num:02d}.json"
            if out_file.exists():
                return EpisodeScoutReport.model_validate_json(out_file.read_text(encoding="utf-8"))

            meta = prep_meta[str(v.episode_num)]
            scout_mp4 = Path(meta["scout_video"])
            prompt = (
                f"你正在对竖屏短剧《{self.video_dir.name}》【第 {v.episode_num:02d} 集】（总长 {v.duration_sec:.1f} 秒）进行第 1 遍原生音画侦察扫描。\n"
                "视频左上角硬烙了精确到 0.1 秒的黄字时间码水印 `MM:SS.d`，且包含完整原片音轨。\n\n"
                "请结合【画面视觉 + 原生音轨】提取以下结构化侦察档案：\n"
                "1. **人物出场名牌花字或屏幕大字（`title_cards`）**：若画面中有人物名牌、时间地点字幕（如 `Three Years Ago` / `三年前`），精确抄录并记录左上角秒数；若原片无花字则填 `[]`。\n"
                "2. **标准专有名词词表（`proper_nouns_from_subtitles`）**：从画面字幕或原生对白中提取所有人名、狼族/家族/阵营名、头衔（如 Alpha, Lycan King, Luna 等）与地名（保留原语种拼写）。\n"
                "3. **出场人物音画特征（`characters`）**：记录每位主要角色（含关键画外音/旁白角色、重要狼形态对应角色）的称呼、**嗓音音色特征（`voice_timbre`）**、外貌穿搭特征，并挑选一处该角色**正脸最清晰无遮挡的秒数（注意换算为纯秒数，如 `01:20.5` 填 `80.5`）**填入 `best_face_sec`（若未露人类正脸则填 null）。\n"
                "4. **场景与首尾快照**：用中文清晰描述本集场景地点、开场前5秒音画、核心剧情3句话梗概、以及片尾卡点悬念。\n"
                f"注意：`episode_num` 填 {v.episode_num}。"
            )
            t0 = time.time()
            report, usage, used_m = self.client.generate_structured(
                prompt=prompt,
                schema_cls=EpisodeScoutReport,
                media=[VideoAttachment(path=scout_mp4, fps=SCOUT_FPS)],
                model=self.model,
                high_resolution=True,
            )
            out_file.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            print(
                f"  [Pass 1 Scout] 第{v.episode_num:02d}集完成 ({time.time()-t0:.1f}s, model={used_m}, tokens={usage.get('totalTokenCount')}) "
                f"-> 花字={len(report.title_cards)}个, 专名={report.proper_nouns_from_subtitles}"
            )
            return report

        print(f"[Pass 1] 启动双密钥原生音画并发侦察（并发度={self.concurrency}，首选模型={self.model}）...")
        reports: List[EpisodeScoutReport] = []
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futs = {pool.submit(_scout_one, v): v.episode_num for v in episodes}
            for fut in as_completed(futs):
                reports.append(fut.result())
        reports.sort(key=lambda r: r.episode_num)

        bible_json_path = self.output_dir / "series_bible.json"
        bible_yaml_path = self.output_dir / "series_bible.yaml"

        if bible_json_path.exists():
            bible = SeriesBible.model_validate_json(bible_json_path.read_text(encoding="utf-8"))
            print("[Pass 1] 已加载现成的 series_bible.json")
        else:
            print("[Pass 1] 正在全局合成《世界观与音画人物圣经 (Series Bible)》...")
            reports_dump = json.dumps([r.model_dump() for r in reports], ensure_ascii=False, indent=2)
            bible_prompt = (
                f"你是顶级影视剧本统筹。以下是基于原生音画从短剧《{self.video_dir.name}》提取的分集侦察报告（含专名、各集人物嗓音音色与外貌特征、清晰正脸时间码及分集首尾剧情）：\n\n"
                f"```json\n{reports_dump}\n```\n\n"
                "请站在全局上帝视角进行跨集人物对齐，输出统一的 `SeriesBible`（描述性字段用中文，外文人名采用 `EnglishName（中文身份简称）` 或保留准确英文原名）：\n"
                "1. **跨集人物合并与统一编号（`characters`）**：\n"
                "   - 将同一角色在不同集数的不同称呼、穿搭、画外音与露脸状态合并为唯一全局 ID（`C01`, `C02`, `C03`... 女主男主排最前）。\n"
                "   - 提炼每位角色的 `voice_signature`（嗓音辨识特征）与 `visual_anchor`（面部与穿搭特征）。\n"
                "   - 在 `reference_frames` 中为每位露过正脸的角色挑选 1~2 个最清晰的正脸时间码（严禁选未露正脸的时刻）。\n"
                "   - 普通一次性群演（如司仪、路人宾客）不占 `Cxx`，后续单集用 `LOCAL_司仪` 等即可。\n"
                "2. **标准场景库（`locations`）**：统一编号 `LOC_01`, `LOC_02`...，写清空间关系（如二楼回廊俯瞰一楼宴会厅）。\n"
                "3. **标准专有名词表（`proper_noun_glossary`）**：汇总所有经画面硬字幕/花字确认的标准专名。\n"
                "4. **分集连续性导航表（`episode_map`）**：用统一后的标准人物名与角色ID总结每集标题、剧情与结尾卡点。"
            )
            bible, usage, used_m = self.client.generate_structured(
                prompt=bible_prompt,
                schema_cls=SeriesBible,
                media=None,
                model=self.model,
                high_resolution=False,
            )
            bible_json_path.write_text(bible.model_dump_json(indent=2), encoding="utf-8")
            bible_yaml_path.write_text(
                yaml.safe_dump(bible.model_dump(), allow_unicode=True, sort_keys=False, width=110),
                encoding="utf-8",
            )
            print(
                f"[Pass 1] SeriesBible 合成完成 (model={used_m}, tokens={usage.get('totalTokenCount')})："
                f"锁定 {len(bible.characters)} 位核心角色、{len(bible.locations)} 个标准场景。"
            )

        video_map = {v.episode_num: v for v in discover_raw_videos(self.video_dir)}
        roster_path = self.output_dir / "character_roster.jpg"
        built_roster = build_character_roster_card(bible.characters, video_map, roster_path)
        if built_roster:
            print(f"[Pass 1] 已生成高清角色视觉定妆对照卡 -> {built_roster}")
        return bible, built_roster

    # ------------------------------------------------------------------
    # Pass 2 & Pass 3: 2.0 FPS High-Res Native Video+Audio Breakdown + Stitch
    # ------------------------------------------------------------------
    def run_deep_and_compile(self, episodes: List[EpisodeVideoInfo]) -> List[EpisodeIR]:
        prep_meta = json.loads((self.cache_dir / "native_prep_meta.json").read_text(encoding="utf-8"))
        bible = SeriesBible.model_validate_json((self.output_dir / "series_bible.json").read_text(encoding="utf-8"))
        roster_path = self.output_dir / "character_roster.jpg"
        has_roster = roster_path.exists()

        bible_compact = json.dumps(
            {
                "drama_title": bible.drama_title,
                "proper_noun_glossary": bible.proper_noun_glossary,
                "characters": [
                    {
                        "id": c.id,
                        "name": c.canonical_name,
                        "aliases": c.aliases_and_titles,
                        "gender": c.gender,
                        "voice_signature": c.voice_signature,
                        "visual_anchor": c.visual_anchor,
                        "persona": c.persona_brief,
                    }
                    for c in bible.characters
                ],
                "locations": [loc.model_dump() for loc in bible.locations],
                "key_props": [p.model_dump() for p in bible.key_props],
            },
            ensure_ascii=False,
            indent=2,
        )
        ep_map_lookup = {e.episode_num: e for e in bible.episode_map}

        win_tasks = []
        for v in episodes:
            ep_out_json = self.output_dir / "episodes" / f"ep_{v.episode_num:02d}.json"
            if ep_out_json.exists():
                continue
            meta = prep_meta[str(v.episode_num)]
            for w in meta["windows"]:
                win_tasks.append((v, meta, w))

        def _process_window(task: tuple) -> tuple[int, int, WindowBreakdownResult]:
            v, meta, w = task
            ep_num = v.episode_num
            w_idx = w["window_index"]
            w_s, w_e = w["start_sec"], w["end_sec"]
            win_cache = self.cache_dir / f"ep_{ep_num:02d}" / f"native_win_{w_idx:02d}.json"
            if win_cache.exists():
                return ep_num, w_idx, WindowBreakdownResult.model_validate_json(win_cache.read_text(encoding="utf-8"))

            ac_data = json.loads(Path(meta["acoustic_path"]).read_text(encoding="utf-8"))
            ac_text = format_acoustic_slice(ac_data, w_s, w_e)

            prev_ep = ep_map_lookup.get(ep_num - 1)
            curr_ep = ep_map_lookup.get(ep_num)
            next_ep = ep_map_lookup.get(ep_num + 1)

            overlap_sec = meta["overlap"]["overlap_end_sec"]
            overlap_note = (
                f"【物理波形实测事实】：本集片头 `00:00.0 - {format_mmss(overlap_sec)}`（前 {overlap_sec} 秒）与上一集片尾音画完全重合（分集回叠），请将该区间内事件的 `is_recap_overlap` 标记为 `true`！"
                if overlap_sec > 0 and w_s < overlap_sec
                else "本片段无片头分集回叠（`is_recap_overlap` 均填 `false`）。"
            )

            media_items: List = []
            if has_roster:
                media_items.append(roster_path)
            media_items.append(VideoAttachment(path=Path(w["video_clip"]), fps=DEEP_FPS))

            prompt = (
                f"你正在对竖屏短剧【第 {ep_num:02d} 集】分段 `{format_mmss(w_s)} - {format_mmss(w_e)}`（`{w_s}s - {w_e}s`）执行 **2.0 FPS 高清原生音画精拆**。\n"
                "第 1 个媒体是《全局角色视觉定妆对照卡》（标有 `[C01]`、`[C02]` 等头像与 ID）；第 2 个媒体是**左上角硬烙了 `MM:SS.d` 黄字时间码水印的原生有声视频流**。\n\n"
                "### 一、全局实体圣经（必须严格使用其中的角色 ID `Cxx` 与场景 ID `LOC_xx`）\n"
                f"```json\n{bible_compact}\n```\n\n"
                "### 二、前后集上下文导航\n"
                f"- 上一集结尾：{prev_ep.ending_hook if prev_ep else '（本集为开篇第1集）'}\n"
                f"- 本集全局定位：{curr_ep.summary if curr_ep else ''}\n"
                f"- 下一集预告：{next_ep.summary if next_ep else '（后续待展开）'}\n"
                f"- {overlap_note}\n\n"
                "### 三、辅助声学物理测量参考（人声起止毫秒 + 声带基频 Hz）\n"
                f"{ac_text}\n\n"
                "### 四、原生音画精拆四大铁律\n"
                "1. **零漂移时间码**：所有事件时间码 `t` 必须直接读取视频左上角黄字水印 `MM:SS.d`（严禁心算盲猜！）。\n"
                "2. **音画互补定台词（支持中/英双语短剧）**：\n"
                "   - 若原片为中文短剧：结合画面硬字幕标准字形与原生音轨语气词完整逐字记录。\n"
                "   - 若原片为英文/外语无字幕短剧：发挥你原生听音能力结合辅助声学参考轨，逐句精准听写**英文原声台词**，并在同一条 `content` 末尾附上精准中文翻译，格式如：`\"How dare a wolfless rogue touch my daughter! 【译：一个没狼魂的野种也敢碰我女儿！】\"`；动作、表情、运镜、节拍分析统一使用高信息密度中文描述！\n"
                "3. **三重锁定说话人（严防反应镜头张冠李戴）**：结合【人物口型是否张合 + 你亲耳听到的角色嗓音音色 + 空间视线交叉剪辑】精准判定 `actor_or_speaker_id`。当镜头拍听者闭嘴反应而声音来自画外另一人或旁白时，`event_type` 必须标为 `offscreen_speech` 或 `inner_os`！\n"
                "4. **纯视觉与特效细节全收录**：如狼人变身特效、发光眼睛颜色、打斗伤口、信物道具、微表情眼神交锋、屏幕文字（`onscreen_text`）均须独立成条记录。若遇到极快闪切（<0.4s）或极小文字需要 5 FPS 放大复核，填入 `uncertain_spans`（`start_time`/`end_time` 填 `MM:SS.d`）；否则填 `[]`。\n"
                f"注意：`window_index`={w_idx}, `start_sec`={w_s}, `end_sec`={w_e}。"
            )

            t0 = time.time()
            res, usage, used_m = self.client.generate_structured(
                prompt=prompt,
                schema_cls=WindowBreakdownResult,
                media=media_items,
                model=self.model,
                high_resolution=True,
            )
            win_cache.write_text(res.model_dump_json(indent=2), encoding="utf-8")
            print(
                f"  [Pass 2 Native-2FPS] 第{ep_num:02d}集 分段#{w_idx} [{format_mmss(w_s)}-{format_mmss(w_e)}] 完成 "
                f"({time.time()-t0:.1f}s, model={used_m}, beats={len(res.beats)}, uncertain={len(res.uncertain_spans)}, tokens={usage.get('totalTokenCount')})"
            )
            return ep_num, w_idx, res

        if win_tasks:
            print(f"[Pass 2] 启动 2.0 FPS 原生音画并发精拆，共 {len(win_tasks)} 个视频分段（并发度={self.concurrency}）...")
            with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
                futs = [pool.submit(_process_window, t) for t in win_tasks]
                for fut in as_completed(futs):
                    fut.result()

        ep_out_dir = self.output_dir / "episodes"
        ep_out_dir.mkdir(parents=True, exist_ok=True)

        def _compile_episode(v: EpisodeVideoInfo) -> EpisodeIR:
            ep_num = v.episode_num
            ep_json_path = ep_out_dir / f"ep_{ep_num:02d}.json"
            ep_yaml_path = ep_out_dir / f"ep_{ep_num:02d}.yaml"
            if ep_json_path.exists():
                return EpisodeIR.model_validate_json(ep_json_path.read_text(encoding="utf-8"))

            meta = prep_meta[str(ep_num)]
            win_results: List[WindowBreakdownResult] = []
            for w in meta["windows"]:
                w_idx = w["window_index"]
                win_cache = self.cache_dir / f"ep_{ep_num:02d}" / f"native_win_{w_idx:02d}.json"
                win_results.append(WindowBreakdownResult.model_validate_json(win_cache.read_text(encoding="utf-8")))

            all_uncertain = [sp for wr in win_results for sp in wr.uncertain_spans]
            microscope_notes: List[str] = []
            for u_idx, sp in enumerate(all_uncertain[:2]):
                sp_s = parse_timecode_sec(sp.start_time, max_dur=v.duration_sec)
                sp_e = parse_timecode_sec(sp.end_time, max_dur=v.duration_sec)
                z_s = max(0.0, sp_s - 0.8)
                z_e = min(v.duration_sec, max(z_s + 2.0, min(sp_e + 0.8, z_s + 10.0)))
                z_mp4 = encode_watermarked_video_clip(
                    v.path,
                    self.cache_dir / f"ep_{ep_num:02d}" / f"zoom_wm_{u_idx}_{z_s:.1f}_{z_e:.1f}.mp4",
                    z_s,
                    z_e,
                    width=720,
                    height=1280,
                    crf=23,
                    audio_bitrate="64k",
                )
                z_media = ([roster_path] if has_roster else []) + [VideoAttachment(path=z_mp4, fps=ZOOM_FPS)]
                z_prompt = (
                    f"这是短剧第 {ep_num:02d} 集 `{format_mmss(z_s)} - {format_mmss(z_e)}` 的 **720p · 5.0 FPS 超清原生有声显微镜视频切片**。\n"
                    f"此前 2 FPS 扫描在此处标记了存疑点：「{sp.reason}」。\n"
                    f"全局角色表：\n```json\n{bible_compact}\n```\n"
                    "请结合左上角 0.1s 水印时间码与原声，逐帧看清该片段内的微小动作、画面文字特写与准确说话人，给出核实结论："
                )
                note_txt, _, used_m = self.client.generate_raw(
                    prompt=z_prompt, media=z_media, model=self.model, high_resolution=True
                )
                microscope_notes.append(f"### 区间 [{format_mmss(z_s)}-{format_mmss(z_e)}] 5FPS 显微镜核实报告\n{note_txt}")
                print(f"  [Pass 3 Zoom-5FPS] 第{ep_num:02d}集 区间 [{format_mmss(z_s)}-{format_mmss(z_e)}] 复核完成 ({used_m})")

            ep_info = ep_map_lookup.get(ep_num)
            wins_json = json.dumps([wr.model_dump() for wr in win_results], ensure_ascii=False, indent=2)
            micro_section = "\n\n".join(microscope_notes) if microscope_notes else "（无存疑区间，2.0 FPS 原生音画已完整覆盖）"

            stitch_prompt = (
                f"请将【第 {ep_num:02d} 集】（总时长 `{meta['duration_sec']}s`，片头物理回叠 `{meta['overlap']['overlap_end_sec']}s`）的分段原生音画精拆结果与显微镜报告，无缝整合为最终的完整单集结构化脚本 `EpisodeIR`。\n\n"
                "### 全局实体圣经\n"
                f"```json\n{bible_compact}\n```\n\n"
                f"### 本集标题参考：{ep_info.working_title if ep_info else f'第{ep_num:02d}集'}\n\n"
                "### 分段拆解数据（相邻分段交界处有 2.5 秒重叠）\n"
                f"```json\n{wins_json}\n```\n\n"
                "### 5 FPS 超清显微镜补充核实报告\n"
                f"{micro_section}\n\n"
                "### 缝合与质检要求：\n"
                "1. 消除相邻分段 2.5 秒交界处的重复事件，顺滑衔接跨段场次，将全集 `beat_id` 顺序编号为 `B01`, `B02`...，绝不遗漏任何一句台词、语气或关键视觉细节。\n"
                "2. 若有 5 FPS 显微镜报告，以显微镜核实的细节与时间码为准修正对应事件。\n"
                "3. 确保所有事件时间码单调递增且不超过本集总时长；`schema_version` 填 `short_drama_ir_v2`，"
                f"`episode_id` 填 `EP{ep_num:02d}`，`episode_num` 填 `{ep_num}`，`duration_sec` 填 `{meta['duration_sec']}`，`recap_overlap_sec` 填 `{meta['overlap']['overlap_end_sec']}`。"
            )

            t0 = time.time()
            ep_ir, usage, used_m = self.client.generate_structured(
                prompt=stitch_prompt,
                schema_cls=EpisodeIR,
                media=None,
                model=self.model,
                high_resolution=False,
            )
            ep_json_path.write_text(ep_ir.model_dump_json(indent=2), encoding="utf-8")
            ep_yaml_path.write_text(
                yaml.safe_dump(ep_ir.model_dump(), allow_unicode=True, sort_keys=False, width=110),
                encoding="utf-8",
            )
            print(
                f"  [Pass 3 Stitch] 第{ep_num:02d}集《{ep_ir.episode_meta.title}》落盘完成 "
                f"({time.time()-t0:.1f}s, model={used_m}, beats={len(ep_ir.beats)}, events={sum(len(b.events) for b in ep_ir.beats)})"
            )
            return ep_ir

        print("[Pass 3] 正在执行 5 FPS 显微镜复核与单集无缝整合...")
        compiled_irs: List[EpisodeIR] = []
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futs = [pool.submit(_compile_episode, v) for v in episodes]
            for fut in as_completed(futs):
                compiled_irs.append(fut.result())
        compiled_irs.sort(key=lambda x: x.episode_meta.episode_num)

        overview_data = {
            "schema_version": "short_drama_overview_v2",
            "drama_title": bible.drama_title,
            "genre_tags": bible.genre_tags,
            "episodes_processed": len(compiled_irs),
            "proper_noun_glossary": bible.proper_noun_glossary,
            "characters": [
                {
                    "id": c.id,
                    "name": c.canonical_name,
                    "aliases_and_titles": c.aliases_and_titles,
                    "gender": c.gender,
                    "voice_signature": c.voice_signature,
                    "visual_anchor": c.visual_anchor,
                    "persona_brief": c.persona_brief,
                }
                for c in bible.characters
            ],
            "locations": [loc.model_dump() for loc in bible.locations],
            "key_props": [p.model_dump() for p in bible.key_props],
            "episode_arcs": [
                {
                    "episode_id": ir.episode_meta.episode_id,
                    "title": ir.episode_meta.title,
                    "duration_sec": ir.episode_meta.duration_sec,
                    "recap_overlap_sec": ir.episode_meta.recap_overlap_sec,
                    "pacing_pattern": ir.episode_meta.pacing_pattern,
                    "core_arc": ir.episode_meta.core_arc,
                    "primary_twist_time": ir.episode_meta.primary_twist_time,
                    "cliffhanger_time": ir.episode_meta.cliffhanger_time,
                    "beat_deltas": [
                        {
                            "beat_id": b.beat_id,
                            "time": b.time_range,
                            "func": b.narrative_func,
                            "plot_delta": b.plot_state_delta,
                            "relation_deltas": [rd.model_dump() for rd in b.relation_deltas],
                        }
                        for b in ir.beats
                    ],
                    "continuity_hooks": ir.continuity_hooks,
                }
                for ir in compiled_irs
            ],
        }
        overview_yaml_path = self.output_dir / "series_overview.yaml"
        overview_yaml_path.write_text(
            yaml.safe_dump(overview_data, allow_unicode=True, sort_keys=False, width=110),
            encoding="utf-8",
        )
        print(f"[Done] 已导出全剧宏观索引视图 -> {overview_yaml_path}")
        return compiled_irs
