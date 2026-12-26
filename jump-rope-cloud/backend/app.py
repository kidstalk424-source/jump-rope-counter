"""雲端版後端 API：接收影片上傳或 Google Drive 連結，非同步計數。

端點：
  POST /jobs/upload   multipart 上傳影片檔
  POST /jobs/drive    JSON {"url": "Google Drive 分享連結"}
  GET  /jobs/{id}     查詢狀態與結果
  GET  /jobs/{id}/annotated  標註影片
  GET  /health
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import urllib.request
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()

app = FastAPI(title="AI 開叉跳計數 API")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


class DriveRequest(BaseModel):
    url: str


def drive_file_id(url: str) -> str | None:
    m = re.search(r"/file/d/([\w-]+)", url) or re.search(r"[?&]id=([\w-]+)", url)
    return m.group(1) if m else None


def download_drive(url: str, dest: Path) -> None:
    file_id = drive_file_id(url)
    if not file_id:
        raise ValueError("無法解析 Google Drive 連結，請確認是檔案分享連結")
    # 大檔會先回傳確認頁，需要帶 confirm token 再下載
    base = f"https://drive.google.com/uc?export=download&id={file_id}"
    req = urllib.request.Request(base, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        content_type = resp.headers.get_content_type()
        if content_type == "text/html":
            html = resp.read().decode("utf-8", "ignore")
            m = re.search(r'name="confirm" value="([^"]+)"', html)
            if not m:
                raise ValueError("Drive 檔案無法下載，請確認分享權限為「知道連結的人可檢視」")
            req = urllib.request.Request(
                base + f"&confirm={m.group(1)}",
                headers={"User-Agent": "Mozilla/5.0"})
            resp = urllib.request.urlopen(req, timeout=60)
        with dest.open("wb") as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
    if dest.stat().st_size == 0:
        raise ValueError("下載到的檔案是空的")


def run_job(job_id: str, video_path: Path | None, drive_url: str | None):
    def set_state(**kw):
        with LOCK:
            JOBS[job_id].update(kw)
    try:
        if drive_url:
            set_state(state="downloading")
            video_path = DATA / f"{job_id}.mp4"
            download_drive(drive_url, video_path)
        set_state(state="counting")
        outdir = DATA / job_id
        subprocess.run(
            [sys.executable, str(ROOT / "count_cross_single.py"),
             "--video", str(video_path), "--outdir", str(outdir)],
            check=True, capture_output=True, text=True, timeout=900)
        summary = json.loads((outdir / "result.json").read_text(encoding="utf-8"))
        set_state(state="done", **summary)
    except Exception as e:  # noqa: BLE001 - 回報給前端
        message = str(e)
        if isinstance(e, subprocess.CalledProcessError):
            message = e.stderr[-500:]
        set_state(state="error", message=message)


def start_job(video_path=None, drive_url=None) -> str:
    job_id = uuid.uuid4().hex[:12]
    with LOCK:
        JOBS[job_id] = {"state": "queued"}
    threading.Thread(target=run_job, args=(job_id, video_path, drive_url),
                     daemon=True).start()
    return job_id


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/jobs/upload")
async def upload(file: UploadFile = File(...)):
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    job_id = uuid.uuid4().hex[:12]
    video_path = DATA / f"{job_id}{suffix}"
    with video_path.open("wb") as f:
        while chunk := await file.read(1 << 20):
            f.write(chunk)
    with LOCK:
        JOBS[job_id] = {"state": "queued"}
    threading.Thread(target=run_job, args=(job_id, video_path, None),
                     daemon=True).start()
    return {"job": job_id}


@app.post("/jobs/drive")
def drive(req: DriveRequest):
    return {"job": start_job(drive_url=req.url)}


@app.get("/jobs/{job_id}")
def status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "找不到任務")
    return job


@app.get("/jobs/{job_id}/annotated")
def annotated(job_id: str):
    path = DATA / job_id / "annotated.mp4"
    if not path.exists():
        raise HTTPException(404, "標註影片不存在")
    return FileResponse(path, media_type="video/mp4")
