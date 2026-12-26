"""跳繩計數核心邏輯。

原理：不偵測繩子，而是追蹤髖部中心點的垂直位置。
人在畫面中往上跳時，y 座標變小，所以把訊號取負號後，
每一次跳躍就會形成一個波峰；數波峰就是數次數。

這個檔案刻意不依賴 OpenCV / YOLO，方便單獨測試與調參數。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks


@dataclass
class CountResult:
    count: int
    peak_indices: list[int]
    peak_times_sec: list[float]
    smoothed_signal: np.ndarray
    prominence_threshold_px: float
    detection_rate: float


def interpolate_missing(values: np.ndarray) -> np.ndarray:
    """把缺失值（NaN）用前後已知值線性補齊；頭尾缺失用最近的值補。"""
    values = np.asarray(values, dtype=float).copy()
    known = np.where(~np.isnan(values))[0]
    if len(known) == 0:
        raise ValueError("完全沒有偵測到人體，無法計數。請檢查影片是否全身入鏡、光線是否足夠。")
    if len(known) == 1:
        values[:] = values[known[0]]
        return values
    values = np.interp(np.arange(len(values)), known, values[known])
    return values


def smooth_signal(signal: np.ndarray, fps: float, window_sec: float = 0.15) -> np.ndarray:
    """移動平均平滑化，去除骨架偵測的抖動。

    window_sec 太大會把相鄰兩次跳躍糊在一起，太小則雜訊會被誤判成跳躍。
    0.15 秒是起點，之後依測試影片調整。
    """
    window = max(1, int(round(fps * window_sec)))
    if window % 2 == 0:
        window += 1
    if window <= 1 or len(signal) < window:
        return signal.astype(float)
    kernel = np.ones(window) / window
    padded = np.pad(signal, window // 2, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def count_jumps(
    hip_y_px: np.ndarray,
    fps: float,
    body_height_px: float,
    prominence_ratio: float = 0.015,
    min_interval_sec: float = 0.28,
    smooth_window_sec: float = 0.15,
) -> CountResult:
    """由髖部 y 座標序列計算跳躍次數。

    參數：
        hip_y_px: 每個取樣影格的髖部中心 y 座標（像素），缺失填 NaN。
        fps: 取樣後的每秒影格數（例如原片 60fps 抽到 30fps 就填 30）。
        body_height_px: 人體在畫面中的高度中位數（像素），用來把門檻正規化，
            這樣站得遠或近都能用同一組參數。
        prominence_ratio: 波峰至少要突出多少（佔身高比例）才算一次跳躍。
            漏算就調小（例如 0.010），多算就調大（例如 0.020）。
        min_interval_sec: 相鄰兩次跳躍的最短間隔。人一秒跳不了超過約 3.5 下，
            0.28 秒可以擋掉落地彈跳造成的重複計數。
    """
    hip_y_px = np.asarray(hip_y_px, dtype=float)
    if fps <= 0:
        raise ValueError("fps 必須大於 0")
    if body_height_px <= 0:
        raise ValueError("body_height_px 必須大於 0")

    detection_rate = float(np.mean(~np.isnan(hip_y_px))) if len(hip_y_px) else 0.0
    filled = interpolate_missing(hip_y_px)

    # y 往上變小，取負號後「跳到最高點」就是波峰。
    signal = smooth_signal(-filled, fps, smooth_window_sec)

    prominence_px = prominence_ratio * body_height_px
    min_distance = max(1, int(round(min_interval_sec * fps)))
    peaks, _ = find_peaks(signal, prominence=prominence_px, distance=min_distance)

    return CountResult(
        count=int(len(peaks)),
        peak_indices=[int(p) for p in peaks],
        peak_times_sec=[float(p / fps) for p in peaks],
        smoothed_signal=signal,
        prominence_threshold_px=float(prominence_px),
        detection_rate=detection_rate,
    )


@dataclass
class CrossPairResult:
    count: int
    labels: list[str]  # 每一次身體跳躍是 "open"（打開）或 "cross"（交叉）
    pair_completion_positions: list[int]  # 第幾個跳躍完成了一組「打開＋交叉」
    unconfirmed_positions: list[int]  # 交叉跳後節奏中斷，疑似卡繩、未計入的位置
    excluded_positions: list[int]  # 在哨音計數時間窗之外完成、未計入的位置


def wrist_signed_at_peaks(
    signed_series: np.ndarray,
    peak_indices: list[int],
    fps: float,
) -> list[float]:
    """取每次跳躍最高點當下到之後 0.1 秒的手腕左右位置。

    不能取最高點前後的平均：手臂在跳躍前後快速打開／交叉，
    前後平均會把真正的交叉跳洗成「還沒交叉」而漏算。
    取這段時間的第 20 百分位，容忍單一影格的偵測雜訊，
    又能抓到交叉姿勢實際出現的時刻。
    """
    signed_series = np.asarray(signed_series, dtype=float)
    forward = max(1, int(round(0.1 * fps)))
    values = []
    for peak in peak_indices:
        window = signed_series[peak: peak + forward + 1]
        values.append(float(np.nanpercentile(window, 20)) if len(window) else float("nan"))
    return values


def ankle_lift_at_peaks(
    ankle_y_px: np.ndarray,
    peak_indices: list[int],
    fps: float,
    body_height_px: float,
) -> list[float]:
    """每次跳躍的腳踝抬升量（佔身高比例）。

    用最高點前後 0.5 秒內腳踝最低位置（y 最大）當地面基準，
    減去最高點當下的腳踝 y。腳沒跨過繩子、單腳卡繩時，
    平均腳踝抬升會明顯比成功跳躍小。
    """
    ankle_y_px = np.asarray(ankle_y_px, dtype=float)
    half = max(1, int(round(0.5 * fps)))
    lifts = []
    for peak in peak_indices:
        window = ankle_y_px[max(0, peak - half): peak + half + 1]
        lifts.append(float((np.nanmax(window) - ankle_y_px[peak]) / body_height_px))
    return lifts


def count_open_cross_pairs(
    peak_times_sec: list[float],
    wrist_signed_at_peaks: list[float],
    max_pair_gap_sec: float = 0.8,
    cross_threshold: float = 0.0,
    require_followup: bool = False,
    followup_window_sec: float = 0.9,
    analysis_end_sec: float | None = None,
    count_start_sec: float | None = None,
    count_end_sec: float | None = None,
    ankle_lift_at_peaks: list[float] | None = None,
    min_ankle_lift_ratio: float = 0.12,
    swapped_open_threshold: float = -0.55,
) -> CrossPairResult:
    """開叉跳計數：「打開跳＋交叉跳」一組才算一下。

    wrist_signed_at_peaks 是每次跳躍最高點附近，
    (左手腕 x - 右手腕 x) / 身高 的中位數。面對鏡頭時：
    手打開，解剖學左手在畫面右邊，值為正；手交叉，值為負。

    規則：
    - 先出現打開跳，才有資格等下一個交叉跳配成一組。
    - 交叉時身體沒有跳過去，就不會有跳躍波峰，下一個打開跳會
      直接取代等待中的那組，失敗的那組不算。
    - 打開與交叉間隔太久（例如中斷重來），不配成一組。
    - require_followup 時，交叉跳之後要在 followup_window_sec 內
      接著出現下一次跳躍，才確認繩子真的有過腳；交叉後節奏中斷
      通常是卡繩，該組不算，列入 unconfirmed_positions 供複核。
      若交叉跳已接近分析結尾（測驗時間到），則照常計入。
    - ankle_lift_at_peaks 提供時，交叉跳的腳踝抬升低於
      min_ankle_lift_ratio（佔身高比例）視為腳沒跨過繩子，
      不計入並列入 unconfirmed_positions 供複核。
    - wrist_signed <= swapped_open_threshold 時視為打開跳：
      骨架模型偶爾把左右手腕標反，打開跳的值會變成大幅負值，
      但交叉跳的手腕距離小、負值幅度不會這麼大。
    - count_start_sec / count_end_sec 是哨音計數時間窗：
      打開跳必須在開始哨音之後，交叉跳完成時間必須在結束哨音之前
      才算；哨音響之後才跳過的，不算，列入 excluded_positions。
    """
    if len(peak_times_sec) != len(wrist_signed_at_peaks):
        raise ValueError("peak_times_sec 與 wrist_signed_at_peaks 長度必須相同")

    labels: list[str] = []
    completions: list[int] = []
    unconfirmed: list[int] = []
    excluded: list[int] = []
    pending_open_time: float | None = None

    for position, (time_sec, signed) in enumerate(
            zip(peak_times_sec, wrist_signed_at_peaks)):
        label = ("cross" if swapped_open_threshold < signed < cross_threshold
                 else "open")
        labels.append(label)
        if label == "open":
            pending_open_time = (
                time_sec if count_start_sec is None or time_sec >= count_start_sec
                else None)
        elif pending_open_time is not None and time_sec - pending_open_time <= max_pair_gap_sec:
            has_followup = (
                position + 1 < len(peak_times_sec)
                and peak_times_sec[position + 1] - time_sec <= followup_window_sec
            )
            near_end = (
                analysis_end_sec is not None
                and analysis_end_sec - time_sec <= followup_window_sec
            )
            low_lift = (
                ankle_lift_at_peaks is not None
                and ankle_lift_at_peaks[position] < min_ankle_lift_ratio)
            if count_end_sec is not None and time_sec >= count_end_sec:
                excluded.append(position)
            elif low_lift:
                unconfirmed.append(position)
            elif not require_followup or has_followup or near_end:
                completions.append(position)
            else:
                unconfirmed.append(position)
            pending_open_time = None
        else:
            pending_open_time = None

    return CrossPairResult(
        count=len(completions),
        labels=labels,
        pair_completion_positions=completions,
        unconfirmed_positions=unconfirmed,
        excluded_positions=excluded,
    )
