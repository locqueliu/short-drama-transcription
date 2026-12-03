from __future__ import annotations
import json
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class EpisodeVideoInfo:
    episode_num: int
    path: Path
    duration_sec: float
    width: int
    height: int


def _get_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _get_ffmpeg_mono_font_escaped() -> str:
    for fp in [
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/msyhbd.ttc",
    ]:
        if Path(fp).exists():
            return fp.replace(":", r"\:")
    return r"C\:/Windows/Fonts/arial.ttf"


def discover_raw_videos(video_dir: Path, episode_nums: Optional[List[int]] = None) -> List[EpisodeVideoInfo]:
    """Strictly discover raw episode MP4 files (supports 第01集.mp4, EP01.mp4, Episode_01.mp4, 01.mp4)."""
    patterns = [
        re.compile(r"^第(\d+)集\.mp4$", re.IGNORECASE),
        re.compile(r"^(?:ep|episode)[\s._-]*(\d+)\.mp4$", re.IGNORECASE),
        re.compile(r"^(\d+)\.mp4$"),
    ]
    matched: List[tuple[int, Path]] = []
    for item in video_dir.iterdir():
        if not item.is_file() or item.suffix.lower() != ".mp4":
            continue
        for pat in patterns:
            m = pat.match(item.name)
            if m:
                ep_num = int(m.group(1))
                if episode_nums is None or ep_num in episode_nums:
                    matched.append((ep_num, item))
                break
    matched.sort(key=lambda x: x[0])

    infos: List[EpisodeVideoInfo] = []
    for ep_num, mp4_path in matched:
        cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height:format=duration",
            "-of", "json",
            str(mp4_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True)
        meta = json.loads(res.stdout)
        dur = float(meta["format"]["duration"])
        w = int(meta["streams"][0]["width"])
        h = int(meta["streams"][0]["height"])
        infos.append(EpisodeVideoInfo(episode_num=ep_num, path=mp4_path, duration_sec=dur, width=w, height=h))
    return infos


def _extract_pcm_f32(mp4_path: Path, start_sec: float, dur_sec: float, sr: int = 4000) -> np.ndarray:
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{max(0.0, start_sec):.3f}",
        "-t", f"{dur_sec:.3f}",
        "-i", str(mp4_path),
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(res.stdout, dtype=np.float32)


def detect_recap_overlap(prev_mp4: Path, prev_dur: float, curr_mp4: Path, curr_dur: float) -> dict:
    """
    Use audio waveform normalized cross-correlation to detect exact cold-open recap overlap
    between the last 18s of Episode N-1 and the first 18s of Episode N.
    """
    sr = 4000
    tail_len = min(18.0, prev_dur)
    head_len = min(18.0, curr_dur)
    tail_start = max(0.0, prev_dur - tail_len)

    a_tail = _extract_pcm_f32(prev_mp4, tail_start, tail_len, sr=sr)
    b_head = _extract_pcm_f32(curr_mp4, 0.0, head_len, sr=sr)

    if len(a_tail) < sr * 1.5 or len(b_head) < sr * 1.5:
        return {"has_overlap": False, "overlap_end_sec": 0.0, "confidence": 0.0}

    win = int(1.5 * sr)
    step = int(0.5 * sr)
    matched_end_sec = 0.0
    best_corr = 0.0

    a_norm = a_tail - np.mean(a_tail)
    for offset in range(0, min(len(b_head) - win, int(14.0 * sr)), step):
        probe = b_head[offset : offset + win]
        probe = probe - np.mean(probe)
        p_energy = float(np.linalg.norm(probe))
        if p_energy < 1e-3:
            continue
        n_fft = 1 << (len(a_norm) + len(probe) - 1).bit_length()
        corr_full = np.fft.irfft(np.fft.rfft(a_norm, n_fft) * np.conj(np.fft.rfft(probe, n_fft)), n_fft)
        valid_len = len(a_norm) - win + 1
        corr_valid = corr_full[:valid_len]

        csum = np.concatenate(([0.0], np.cumsum(a_norm ** 2)))
        local_norms = np.sqrt(np.maximum(csum[win:] - csum[:-win], 1e-8))
        ncc = corr_valid / (local_norms * p_energy)
        peak = float(np.max(ncc))
        if peak > best_corr:
            best_corr = peak
        if peak >= 0.62:
            matched_end_sec = (offset + win) / sr
        elif matched_end_sec > 0 and peak < 0.35:
            break

    has_overlap = matched_end_sec >= 1.5 and best_corr >= 0.62
    return {
        "has_overlap": bool(has_overlap),
        "overlap_end_sec": round(matched_end_sec if has_overlap else 0.0, 2),
        "confidence": round(best_corr, 3),
    }


def format_mmss(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


def parse_timecode_sec(val: str | float | int, max_dur: Optional[float] = None) -> float:
    """Parse 'MM:SS.d' string or float seconds (auto-correcting MMSS.d float misreads like 240.2 -> 160.2)."""
    if isinstance(val, str):
        s = val.strip()
        if ":" in s:
            parts = s.split(":")
            if len(parts) == 2:
                return float(parts[0]) * 60.0 + float(parts[1])
            if len(parts) == 3:
                return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        val = float(s)
    f = float(val)
    if max_dur is not None and f > max_dur and f >= 100.0:
        mm = int(f // 100)
        ss = f - mm * 100
        if 0.0 <= ss < 60.0:
            converted = mm * 60.0 + ss
            if converted <= max_dur:
                return round(converted, 2)
    return round(f, 2)


def encode_watermarked_video_clip(
    mp4_path: Path,
    out_mp4_path: Path,
    start_sec: float,
    end_sec: float,
    width: int = 540,
    height: int = 960,
    crf: int = 26,
    audio_bitrate: str = "64k",
) -> Path:
    """
    Encode a native vertical MP4 video + original audio track with hard-burned [MM:SS.d]
    yellow-on-black episode timecode in the top-left corner (zero timestamp drift!).
    """
    if out_mp4_path.exists() and out_mp4_path.stat().st_size > 10_000:
        return out_mp4_path

    out_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.5, end_sec - start_sec)
    font_esc = _get_ffmpeg_mono_font_escaped()
    offset_expr = f"(t+{start_sec:.3f})"
    fontsize = max(22, int(width * 0.048))

    drawtext = (
        f"drawtext=fontfile='{font_esc}':"
        f"text='%{{eif\\:trunc({offset_expr}/60)\\:d\\:2}}\\:"
        f"%{{eif\\:trunc(mod({offset_expr}\\,60))\\:d\\:2}}."
        f"%{{eif\\:trunc(mod({offset_expr}*10\\,10))\\:d\\:1}}':"
        f"x=10:y=10:fontsize={fontsize}:fontcolor=yellow:"
        f"box=1:boxcolor=black@0.85:boxborderw=6"
    )
    vf = f"scale={width}:{height},{drawtext}"

    tmp_out = out_mp4_path.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-ss", f"{start_sec:.3f}",
        "-t", f"{dur:.3f}",
        "-i", str(mp4_path),
        "-vf", vf,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", str(crf),
        "-c:a", "aac",
        "-ac", "1",
        "-ar", "24000",
        "-b:a", audio_bitrate,
        "-movflags", "+faststart",
        str(tmp_out),
    ]
    subprocess.run(cmd, check=True)
    # Guard against 20MB inline base64 limit (~13.5MB raw binary cap) for long 4-min pilot episodes
    if tmp_out.stat().st_size > 13_500_000:
        compact_vf = f"scale=432:768,{drawtext.replace(f'fontsize={fontsize}', 'fontsize=22')}"
        cmd_compact = [
            "ffmpeg", "-v", "error", "-y",
            "-ss", f"{start_sec:.3f}",
            "-t", f"{dur:.3f}",
            "-i", str(mp4_path),
            "-vf", compact_vf,
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "30",
            "-c:a", "aac",
            "-ac", "1",
            "-ar", "24000",
            "-b:a", "40k",
            "-movflags", "+faststart",
            str(tmp_out),
        ]
        subprocess.run(cmd_compact, check=True)
    tmp_out.replace(out_mp4_path)
    return out_mp4_path


def build_character_roster_card(
    characters: list,
    video_map: dict[int, EpisodeVideoInfo],
    out_path: Path,
) -> Optional[Path]:
    """
    Extract high-res upper-body/face portraits from raw 1280x2276 MP4s at each character's
    reference timestamp and stitch a labeled Character Visual Reference Sheet (`character_roster.jpg`).
    """
    cards: List[tuple[str, str, Image.Image]] = []
    tmp_dir = out_path.parent / "_roster_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for ch in characters:
        refs = getattr(ch, "reference_frames", None) or []
        cropped_img: Optional[Image.Image] = None
        for ref in refs:
            if isinstance(ref, dict):
                ep_n = int(ref.get("episode_num", 0) or 0)
                t_sec = ref.get("t_sec")
            else:
                ep_n = int(getattr(ref, "episode_num", 0) or 0)
                t_sec = getattr(ref, "t_sec", None)
            if ep_n not in video_map or t_sec is None:
                continue
            vinfo = video_map[ep_n]
            parsed_t = parse_timecode_sec(t_sec, max_dur=vinfo.duration_sec)
            safe_t = max(0.0, min(parsed_t, vinfo.duration_sec - 0.2))
            tmp_jpg = tmp_dir / f"{ch.id}_{ep_n}_{safe_t:.1f}.jpg"
            cmd = [
                "ffmpeg", "-v", "error", "-y",
                "-ss", f"{safe_t:.2f}",
                "-i", str(vinfo.path),
                "-frames:v", "1",
                "-update", "1",
                "-vf", "scale=540:960",
                "-q:v", "2",
                str(tmp_jpg),
            ]
            subprocess.run(cmd, check=False)
            if tmp_jpg.exists():
                with Image.open(tmp_jpg) as im:
                    cropped_img = im.crop((0, 0, 540, 740)).copy()
                break
        if cropped_img is not None:
            alias_str = " / ".join((ch.aliases_and_titles or [])[:2])
            subtitle = f"{ch.canonical_name}" + (f" ({alias_str})" if alias_str else "")
            cards.append((ch.id, subtitle, cropped_img))

    if not cards:
        return None

    cols = min(4, len(cards))
    rows = math.ceil(len(cards) / cols)
    card_w, img_h, footer_h = 360, 494, 76
    cell_h = img_h + footer_h

    canvas = Image.new("RGB", (cols * card_w, rows * cell_h + 52), color=(24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    header_font = _get_font(24, bold=True)
    id_font = _get_font(20, bold=True)
    name_font = _get_font(17, bold=False)

    draw.text((16, 12), "全局角色视觉定妆对照卡（请按脸部与服装锚点严格对应 ID）", fill=(255, 220, 80), font=header_font)

    for idx, (cid, cname, portrait) in enumerate(cards):
        r = idx // cols
        c = idx % cols
        x0 = c * card_w
        y0 = 52 + r * cell_h
        resized = portrait.resize((card_w - 8, img_h - 8))
        canvas.paste(resized, (x0 + 4, y0 + 4))
        draw.rectangle([x0 + 4, y0 + img_h - 4, x0 + card_w - 4, y0 + cell_h - 4], fill=(12, 12, 16), outline=(90, 90, 100))
        draw.text((x0 + 12, y0 + img_h + 2), f"[{cid}]", fill=(0, 230, 180), font=id_font)
        draw.text((x0 + 82, y0 + img_h + 4), cname[:15], fill=(245, 245, 245), font=name_font)
        if len(cname) > 15:
            draw.text((x0 + 12, y0 + img_h + 34), cname[15:34], fill=(200, 200, 200), font=name_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=88, optimize=True)
    return out_path
