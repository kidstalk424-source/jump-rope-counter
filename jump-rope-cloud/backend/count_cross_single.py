"""單人開叉跳計數程式（MediaPipe 版）。

用法：
    python count_cross_single.py --video input/test.mp4 --expected 31

流程：裁切學生區域 -> MediaPipe 骨架 -> 髖部波峰找跳躍
     -> 手腕左右位置分打開／交叉 -> 配對計數 -> 哨音時間窗
     -> 輸出 result.json、peaks.csv、annotated.mp4

計數規則（Lin 確認）：
- 打開跳＋交叉跳一組算一下；交叉時身體沒跳過去不算。
- 結束哨音響之前跳過才算，哨音後完成的不算。
- 交叉跳後節奏中斷或腳踝抬升太低，視為疑似卡繩，不計入並標記複核。
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from jump_counter import (ankle_lift_at_peaks, count_jumps,
                          count_open_cross_pairs, wrist_signed_at_peaks)
from whistle import detect_whistles

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task")
ROOT = Path(__file__).resolve().parent


def ensure_model() -> Path:
    model = ROOT / "models" / "pose_landmarker_heavy.task"
    if not model.exists():
        model.parent.mkdir(parents=True, exist_ok=True)
        print(f"第一次執行，下載 MediaPipe 模型到 {model} ...")
        urllib.request.urlretrieve(MODEL_URL, model)
    # MediaPipe 在 Windows 無法開啟含中文的路徑，複製到暫存資料夾再載入
    try:
        str(model).encode("ascii")
        return model
    except UnicodeEncodeError:
        import shutil, tempfile
        tmp = Path(tempfile.gettempdir()) / "pose_landmarker_heavy.task"
        if not tmp.exists() or tmp.stat().st_size != model.stat().st_size:
            shutil.copyfile(model, tmp)
        return tmp


def extract_landmarks(video: str, crop: tuple[float, float, float, float],
                      upscale: float):
    """逐影格擷取骨架。crop 為畫面比例 (x0, x1, y0, y1)。"""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model())),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"無法開啟影片：{video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x0, x1 = int(width * crop[0]), int(width * crop[1])
    y0, y1 = int(height * crop[2]), int(height * crop[3])
    frames, idx = [], 0
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            img = cv2.resize(frame[y0:y1, x0:x1], None, fx=upscale, fy=upscale,
                             interpolation=cv2.INTER_CUBIC)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            detected = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                int(idx / fps * 1000))
            if detected.pose_landmarks:
                arr = np.array([[p.x, p.y, p.z, p.visibility]
                                for p in detected.pose_landmarks[0]],
                               dtype=np.float32)
                arr[:, 0] = x0 + arr[:, 0] * (x1 - x0)
                arr[:, 1] = y0 + arr[:, 1] * (y1 - y0)
                frames.append(arr)
            else:
                frames.append(np.full((33, 4), np.nan, dtype=np.float32))
            idx += 1
    cap.release()
    return np.array(frames), fps, width, height


def write_annotated(video, out_path, fps, pair, peak_times, peak_indices,
                    whistle_start, whistle_end):
    cap = cv2.VideoCapture(video)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    raw = out_path.with_name(out_path.stem + "_raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    completions = {peak_indices[j]: n + 1 for n, j in
                   enumerate(pair.pair_completion_positions)}
    unconfirmed = {peak_indices[j] for j in pair.unconfirmed_positions}
    labels = {peak_indices[j]: pair.labels[j] for j in range(len(pair.labels))}
    count, idx = 0, 0
    label_text, label_until, label_color = "", -1, (255, 255, 255)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        if idx in completions:
            count = completions[idx]
            label_text, label_until, label_color = "CROSS +1", t + 0.35, (0, 255, 0)
        elif idx in unconfirmed:
            label_text, label_until, label_color = "NO COUNT", t + 1.5, (0, 0, 255)
        elif labels.get(idx) == "open":
            label_text, label_until, label_color = "OPEN", t + 0.35, (255, 200, 0)
        cv2.rectangle(frame, (0, 0), (width, 64), (0, 0, 0), -1)
        cv2.putText(frame, f"Pairs: {count}   t={t:.1f}s", (12, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        if whistle_start is not None and abs(t - whistle_start) < 0.5 or \
           whistle_end is not None and abs(t - whistle_end) < 0.5:
            cv2.putText(frame, "WHISTLE", (width - 190, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        if t < label_until:
            cv2.putText(frame, label_text, (12, height - 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, label_color, 3)
        writer.write(frame)
        idx += 1
    cap.release()
    writer.release()
    # 轉 H.264 並合成原始聲音，瀏覽器與手機才能直接播
    result = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-i", video,
         "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-pix_fmt",
         "yuv420p", "-movflags", "+faststart", "-c:a", "aac", "-shortest",
         str(out_path)], capture_output=True)
    if result.returncode == 0:
        raw.unlink()
    else:
        raw.replace(out_path)


def main():
    parser = argparse.ArgumentParser(description="單人開叉跳計數")
    parser.add_argument("--video", required=True, help="影片路徑")
    parser.add_argument("--expected", type=int, default=None,
                        help="人工真值（選填，用來顯示誤差）")
    parser.add_argument("--crop", default="0,1,0,1",
                        help="裁切範圍 x0,x1,y0,y1（畫面比例），預設全畫面；"
                             "畫面中有其他人時把目標學生框進去")
    parser.add_argument("--upscale", type=float, default=2.5,
                        help="裁切後放大倍率，預設 2.5")
    parser.add_argument("--whistle", choices=["auto", "off"], default="auto",
                        help="哨音自動偵測，預設 auto")
    parser.add_argument("--whistle-start-sec", type=float, default=None)
    parser.add_argument("--whistle-end-sec", type=float, default=None)
    parser.add_argument("--outdir", default=None,
                        help="輸出資料夾，預設 outputs/<影片名>")
    args = parser.parse_args()

    crop = tuple(float(v) for v in args.crop.split(","))
    if len(crop) != 4:
        raise SystemExit("--crop 格式：x0,x1,y0,y1（例如 0.25,0.75,0.1,0.9）")
    outdir = Path(args.outdir) if args.outdir else \
        ROOT / "outputs" / Path(args.video).stem
    outdir.mkdir(parents=True, exist_ok=True)

    lm, fps, width, height = extract_landmarks(args.video, crop, args.upscale)
    detection_rate = float(np.mean(~np.isnan(lm[:, 0, 0])))
    heights = lm[:, [27, 28], 1].mean(axis=1) - lm[:, 0, 1]
    body_height = float(np.nanmedian(heights))
    body_height75 = float(np.nanpercentile(heights, 75))

    whistle_start, whistle_end, whistle_segments = None, None, []
    if args.whistle == "auto":
        whistles = detect_whistles(args.video)
        whistle_segments = [[round(w.onset_sec, 3), round(w.end_sec, 3)]
                            for w in whistles]
        if len(whistles) >= 2:
            whistle_start = whistles[0].onset_sec
            whistle_end = whistles[-1].onset_sec
    if args.whistle_start_sec is not None:
        whistle_start = args.whistle_start_sec
    if args.whistle_end_sec is not None:
        whistle_end = args.whistle_end_sec

    result = count_jumps(lm[:, [23, 24], 1].mean(axis=1), fps=fps,
                         body_height_px=body_height,
                         prominence_ratio=0.02, min_interval_sec=0.28)
    signed = wrist_signed_at_peaks(
        (lm[:, 15, 0] - lm[:, 16, 0]) / body_height75,
        result.peak_indices, fps)
    pair = count_open_cross_pairs(
        result.peak_times_sec, signed,
        require_followup=True, analysis_end_sec=whistle_end,
        count_start_sec=whistle_start, count_end_sec=whistle_end,
        ankle_lift_at_peaks=ankle_lift_at_peaks(
            lm[:, [27, 28], 1].mean(axis=1), result.peak_indices, fps,
            body_height))

    summary = {
        "video": args.video,
        "ai_count": pair.count,
        "expected": args.expected,
        "error": (pair.count - args.expected) if args.expected is not None else None,
        "body_jump_count": result.count,
        "detection_rate": round(detection_rate, 4),
        "body_height_px": round(body_height, 1),
        "whistle_segments_sec": whistle_segments,
        "count_window_sec": [whistle_start, whistle_end],
        "pair_completion_times_sec": [
            round(result.peak_times_sec[j], 3)
            for j in pair.pair_completion_positions],
        "unconfirmed_cross_times_sec": [
            round(result.peak_times_sec[j], 3) for j in pair.unconfirmed_positions],
        "excluded_after_whistle_times_sec": [
            round(result.peak_times_sec[j], 3) for j in pair.excluded_positions],
    }
    (outdir / "result.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (outdir / "peaks.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["jump_no", "time_sec", "label", "completes_pair",
                    "unconfirmed_cross", "excluded_after_whistle"])
        for j, (t, label) in enumerate(zip(result.peak_times_sec, pair.labels), 1):
            w.writerow([j, round(t, 3), label,
                        "yes" if (j - 1) in pair.pair_completion_positions else "",
                        "yes" if (j - 1) in pair.unconfirmed_positions else "",
                        "yes" if (j - 1) in pair.excluded_positions else ""])
    write_annotated(args.video, outdir / "annotated.mp4", fps, pair,
                    result.peak_times_sec, result.peak_indices,
                    whistle_start, whistle_end)

    print(f"AI 計數：{pair.count} 下（身體跳躍 {result.count} 次，"
          f"骨架偵測率 {detection_rate:.1%}，學生約 {body_height:.0f}px）")
    if args.expected is not None:
        print(f"人工真值：{args.expected} 下，誤差 {pair.count - args.expected:+d}")
    if summary["unconfirmed_cross_times_sec"]:
        print("疑似卡繩（未計入，請複核）：",
              summary["unconfirmed_cross_times_sec"])
    print(f"輸出：{outdir}/result.json、peaks.csv、annotated.mp4")


if __name__ == "__main__":
    main()
