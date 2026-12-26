"""哨音偵測：找出影片中哨音的開始與結束時間。

原理：哨音是 1.8–4.5 kHz 的窄頻聲音，能量高度集中在單一頻率附近，
和人聲、腳步聲、繩子聲的寬頻特徵不同。用短時傅立葉轉換計算
「高頻帶能量佔比 × 頻率集中度」，持續超過門檻的片段就是哨音。

需要系統有 ffmpeg 才能從影片抽出音訊；沒有時回傳空清單，
老師可用 --whistle-start-sec / --whistle-end-sec 手動指定。
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class WhistleSegment:
    onset_sec: float
    end_sec: float
    peak_hz: float


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def extract_audio_wav(video_path: str) -> Path | None:
    """用 ffmpeg 把影片音訊抽成 16kHz 單聲道 wav，失敗回傳 None。"""
    fd, tmp_name = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", video_path,
             "-vn", "-ac", "1", "-ar", "16000", str(tmp)],
            capture_output=True, timeout=120)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        _safe_unlink(tmp)
        return None
    if result.returncode != 0 or tmp.stat().st_size == 0:
        _safe_unlink(tmp)
        return None
    return tmp


def detect_whistles_in_wav(wav_path: str | Path,
                           score_threshold: float = 0.30,
                           min_duration_sec: float = 0.18) -> list[WhistleSegment]:
    with wave.open(str(wav_path)) as w:
        sample_rate = w.getframerate()
        raw = w.readframes(w.getnframes())
        channels = w.getnchannels()
    audio = np.frombuffer(raw, dtype=np.int16).astype(float) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if len(audio) < sample_rate // 2:
        return []

    window_size = 1024
    hop = 128
    window = np.hanning(window_size)
    freqs = np.fft.rfftfreq(window_size, 1 / sample_rate)
    band = (freqs >= 1800) & (freqs <= 4500)

    times, scores, peak_freqs = [], [], []
    for start in range(0, len(audio) - window_size, hop):
        spectrum = np.abs(np.fft.rfft(audio[start:start + window_size] * window)) ** 2
        band_energy = spectrum[band].sum()
        peak_hz = float(freqs[band][np.argmax(spectrum[band])])
        concentrated = spectrum[(freqs >= peak_hz - 125) & (freqs <= peak_hz + 125)].sum()
        band_ratio = band_energy / (spectrum[1:].sum() + 1e-12)
        concentration = concentrated / (band_energy + 1e-12)
        times.append(start / sample_rate)
        scores.append(band_ratio * concentration)
        peak_freqs.append(peak_hz)

    times = np.array(times)
    scores = np.convolve(np.array(scores), np.ones(5) / 5, mode="same")
    peak_freqs = np.array(peak_freqs)

    segments: list[WhistleSegment] = []
    mask = scores > score_threshold
    i = 0
    while i < len(mask):
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < len(mask) and mask[j]:
            j += 1
        # 合併間隔小於 0.25 秒的片段（哨音中間短暫掉到門檻下）
        while True:
            k = j
            while k < len(mask) and not mask[k] and times[k] - times[j - 1] < 0.25:
                k += 1
            if k < len(mask) and mask[k] and times[k] - times[j - 1] < 0.25:
                j = k
                while j < len(mask) and mask[j]:
                    j += 1
            else:
                break
        onset, end = float(times[i]), float(times[j - 1])
        if end - onset >= min_duration_sec:
            segments.append(WhistleSegment(
                onset_sec=onset, end_sec=end,
                peak_hz=float(np.median(peak_freqs[i:j]))))
        i = j
    return segments


def detect_whistles(video_path: str) -> list[WhistleSegment]:
    wav_path = extract_audio_wav(video_path)
    if wav_path is None:
        return []
    try:
        return detect_whistles_in_wav(wav_path)
    finally:
        _safe_unlink(wav_path)
