from __future__ import annotations
import json
import subprocess
from pathlib import Path
from typing import List, Optional
import numpy as np


def _estimate_pitch_f0_hz(samples: np.ndarray, sr: int = 16000) -> Optional[float]:
    """
    Estimate median fundamental voice pitch (F0 in Hz) over voiced 40ms frames
    using autocorrelation. Helps distinguish male (~85-160 Hz) vs female (~185-310 Hz) voices!
    """
    frame_len = int(0.04 * sr)  # 640 samples
    hop = int(0.02 * sr)
    if len(samples) < frame_len:
        return None

    min_lag = int(sr / 340.0)  # max 340 Hz
    max_lag = int(sr / 75.0)   # min 75 Hz
    f0_vals: List[float] = []

    for start in range(0, len(samples) - frame_len, hop):
        frame = samples[start : start + frame_len]
        frame = frame - np.mean(frame)
        rms = float(np.sqrt(np.mean(frame ** 2)))
        if rms < 0.015:
            continue
        windowed = frame * np.hanning(len(frame))
        corr = np.correlate(windowed, windowed, mode="full")[len(windowed) - 1 :]
        if corr[0] <= 1e-8:
            continue
        corr = corr / corr[0]
        search = corr[min_lag:max_lag]
        if len(search) == 0:
            continue
        peak_idx = int(np.argmax(search))
        peak_val = float(search[peak_idx])
        if peak_val >= 0.32:
            lag = min_lag + peak_idx
            f0_vals.append(sr / lag)

    if len(f0_vals) < 2:
        return None
    return round(float(np.median(f0_vals)), 1)


def _classify_pitch(f0_hz: Optional[float]) -> str:
    if f0_hz is None:
        return "unknown_pitch"
    if f0_hz < 122.0:
        return f"low_male({f0_hz:.0f}Hz)"
    if f0_hz < 162.0:
        return f"mid_male({f0_hz:.0f}Hz)"
    if f0_hz < 188.0:
        return f"neutral_borderline({f0_hz:.0f}Hz)"
    return f"female({f0_hz:.0f}Hz)"


class LocalAcousticExtractor:
    """
    Extracts millisecond speech timing, voice fundamental pitch (F0 Hz for male/female separation),
    loudness (dBFS), acoustic transients, and phonetic draft hints directly from the raw MP4 audio
    on the local GPU using faster-whisper-medium + numpy DSP.
    """

    def __init__(self, model_size: str = "medium") -> None:
        self.model_size = model_size
        self._whisper = None
        self._device = "cuda"

    def _get_model(self, force_cpu: bool = False):
        if force_cpu and self._device != "cpu":
            self._whisper = None
            self._device = "cpu"
        if self._whisper is None:
            import os
            try:
                import torch  # Loads bundled CUDA/cuBLAS DLLs into process PATH on Windows
                torch_lib = Path(torch.__file__).resolve().parent / "lib"
                if torch_lib.exists() and hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(str(torch_lib))
                    os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
            except Exception:
                pass

            from faster_whisper import WhisperModel
            if not force_cpu:
                try:
                    self._whisper = WhisperModel(
                        self.model_size,
                        device="cuda",
                        compute_type="float16",
                        local_files_only=True,
                    )
                    self._device = "cuda"
                    return self._whisper
                except Exception:
                    pass
            self._whisper = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=12,
                local_files_only=True,
            )
            self._device = "cpu"
        return self._whisper

    def analyze_episode_audio(
        self,
        mp4_path: Path,
        cache_json_path: Path,
        hotwords_prompt: Optional[str] = None,
        force_recompute: bool = False,
    ) -> dict:
        if cache_json_path.exists() and not force_recompute:
            return json.loads(cache_json_path.read_text(encoding="utf-8"))

        cache_json_path.parent.mkdir(parents=True, exist_ok=True)

        # Decode 16kHz mono float32 PCM directly via FFmpeg pipe (bypasses PyAV version issues & temp WAV I/O)
        raw_cmd = [
            "ffmpeg", "-v", "error",
            "-i", str(mp4_path),
            "-vn", "-ac", "1", "-ar", "16000",
            "-f", "f32le", "pipe:1",
        ]
        pcm_bytes = subprocess.run(raw_cmd, capture_output=True, check=True).stdout
        pcm = np.frombuffer(pcm_bytes, dtype=np.float32).copy()
        sr = 16000

        def _run_transcribe(force_cpu: bool = False) -> tuple[list, str]:
            m = self._get_model(force_cpu=force_cpu)
            segs_it, info = m.transcribe(
                pcm,
                language=None,  # Auto-detect language (zh, en, ja, ko, es, etc.)!
                initial_prompt=hotwords_prompt,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 260, "speech_pad_ms": 120},
                word_timestamps=True,
                condition_on_previous_text=False,
            )
            return list(segs_it), getattr(info, "language", "auto")

        try:
            segments_list, detected_lang = _run_transcribe(force_cpu=(self._device == "cpu"))
        except RuntimeError:
            segments_list, detected_lang = _run_transcribe(force_cpu=True)

        utterances = []
        for seg in segments_list:
            # Split overly long segments if internal pause > 0.45s between words
            words = seg.words or []
            sub_spans = []
            if words:
                cur_w = [words[0]]
                for w in words[1:]:
                    if w.start - cur_w[-1].end >= 0.45:
                        sub_spans.append(cur_w)
                        cur_w = [w]
                    else:
                        cur_w.append(w)
                sub_spans.append(cur_w)
            else:
                sub_spans = []

            if not sub_spans:
                spans_to_proc = [(seg.start, seg.end, seg.text.strip())]
            else:
                spans_to_proc = [
                    (sp[0].start, sp[-1].end, "".join(x.word for x in sp).strip())
                    for sp in sub_spans
                ]

            for s_t, e_t, txt in spans_to_proc:
                if not txt:
                    continue
                i0 = max(0, int(s_t * sr))
                i1 = min(len(pcm), int(e_t * sr))
                clip = pcm[i0:i1]
                rms = float(np.sqrt(np.mean(clip ** 2))) if len(clip) > 0 else 1e-6
                db = round(20.0 * float(np.log10(max(rms, 1e-6))), 1)
                f0 = _estimate_pitch_f0_hz(clip, sr=sr)
                utterances.append({
                    "start_sec": round(float(s_t), 2),
                    "end_sec": round(float(e_t), 2),
                    "voice_pitch": _classify_pitch(f0),
                    "loudness_dbfs": db,
                    "asr_phonetic_hint": txt,
                })

        # Detect loud non-speech / transient spikes (e.g. slap, slam, musical hit) per 1s bin
        loud_peaks = []
        for sec_i in range(0, len(pcm) // sr):
            chunk = pcm[sec_i * sr : (sec_i + 1) * sr]
            peak = float(np.max(np.abs(chunk))) if len(chunk) else 0.0
            rms = float(np.sqrt(np.mean(chunk ** 2))) if len(chunk) else 1e-6
            # High crest factor or very high energy outside normal speech
            if peak > 0.72 and (peak / max(rms, 1e-4)) > 6.5:
                loud_peaks.append({"t_sec": round(sec_i + float(np.argmax(np.abs(chunk))) / sr, 2), "peak_amp": round(peak, 2)})

        result = {
            "detected_language": detected_lang,
            "utterances": utterances,
            "transient_peaks": loud_peaks[:25],
        }
        cache_json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result


def format_acoustic_slice(acoustic_data: dict, start_sec: float, end_sec: float) -> str:
    """Format acoustic cues within [start_sec, end_sec] as a compact prompt block."""
    lines = []
    for u in acoustic_data.get("utterances", []):
        if u["end_sec"] < start_sec - 0.3 or u["start_sec"] > end_sec + 0.3:
            continue
        lines.append(
            f"- [{u['start_sec']:05.2f}s -> {u['end_sec']:05.2f}s] "
            f"声带基频={u['voice_pitch']} | 响度={u['loudness_dbfs']}dB | "
            f"语音听感草稿(谨防同音错字，有硬字幕时必须以画面硬字幕为准): 「{u['asr_phonetic_hint']}」"
        )
    peaks = [
        f"{p['t_sec']:.1f}s(峰值{p['peak_amp']})"
        for p in acoustic_data.get("transient_peaks", [])
        if start_sec <= p["t_sec"] <= end_sec
    ]
    out = "\n".join(lines) if lines else "（本时间段内未检出明显人声对白，以BGM或静默动作为主）"
    if peaks:
        out += f"\n[瞬态声响脉冲提示（可能为拍打/关门/酒杯碰撞/鼓点重音）]: {', '.join(peaks)}"
    return out
