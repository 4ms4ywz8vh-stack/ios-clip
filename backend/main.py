import asyncio
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Literal, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

TEMP_DIR = Path(__file__).parent / "temp_clips"
TEMP_DIR.mkdir(exist_ok=True)

FILE_TTL_SECONDS = 600  # Auto-delete setelah 10 menit
POST_DOWNLOAD_GRACE_SECONDS = 120  # Jeda aman agar Web Share & Unduh Safari tidak bentrok
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()
]
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "base")

JOBS: Dict[str, dict] = {}
_WHISPER_MODEL = None


def get_whisper_model():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        from faster_whisper import WhisperModel

        _WHISPER_MODEL = WhisperModel(
            WHISPER_MODEL_NAME, device="cpu", compute_type="int8"
        )
    return _WHISPER_MODEL


def is_valid_youtube_url(url: str) -> bool:
    pattern = re.compile(
        r"^(https?://)?(www\.|m\.)?(youtube\.com/(watch\?v=|shorts/)|youtu\.be/)[\w\-]{11}"
    )
    return bool(pattern.search(url.strip()))


def sanitize_filename(title: str) -> str:
    clean = re.sub(r"[^\w\s-]", "", title).strip().replace(" ", "_")
    return clean[:50] or "youtube_short"


def format_ass_timestamp(seconds: float) -> str:
    total_cs = max(0, int(round(seconds * 100)))
    h = total_cs // 360000
    m = (total_cs % 360000) // 6000
    s = (total_cs % 6000) // 100
    cs = total_cs % 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def escape_ffmpeg_filter_path(path: Path) -> str:
    return (
        str(path.resolve())
        .replace("\\", "/")
        .replace(":", r"\:")
        .replace("'", r"\'")
    )


def generate_shorts_ass(
    audio_path: Path,
    ass_path: Path,
    width: int,
    height: int,
    language: Optional[str] = None,
) -> int:
    model = get_whisper_model()
    lang_arg = None if (not language or language == "auto") else language
    segments, _ = model.transcribe(
        str(audio_path),
        language=lang_arg,
        vad_filter=True,
        word_timestamps=False,
    )

    font_size = 54 if height >= 1920 else 38
    margin_v = 260 if height >= 1920 else 175
    outline = 4 if height >= 1920 else 3

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Shorts,DejaVu Sans,{font_size},&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{outline},1,2,60,60,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines = []
    for seg in segments:
        text = seg.text.strip().replace("\n", " ").replace("{", "").replace("}", "")
        if not text:
            continue
        start_ts = format_ass_timestamp(seg.start)
        end_ts = format_ass_timestamp(seg.end)
        lines.append(f"Dialogue: 0,{start_ts},{end_ts},Shorts,,0,0,0,,{text}")

    ass_path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def remove_job_files(job_id: str) -> None:
    job_dir = TEMP_DIR / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
    JOBS.pop(job_id, None)


async def cleanup_loop() -> None:
    while True:
        await asyncio.sleep(60)
        now = time.time()
        expired = []
        for job_id, job in list(JOBS.items()):
            age = now - job.get("created_at", now)
            downloaded_at = job.get("downloaded_at")
            if age >= FILE_TTL_SECONDS:
                expired.append(job_id)
            elif downloaded_at and (now - downloaded_at) >= POST_DOWNLOAD_GRACE_SECONDS:
                expired.append(job_id)
        for job_id in expired:
            remove_job_files(job_id)


@asynccontextmanager
async def lifespan(_: FastAPI):
    TEMP_DIR.mkdir(exist_ok=True)
    task = asyncio.create_task(cleanup_loop())
    yield
    task.cancel()


app = FastAPI(title="YouTube Short Clipper API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition", "Content-Type"],
)


class InfoRequest(BaseModel):
    url: str


class ClipRequest(BaseModel):
    url: str
    start_time: float = Field(ge=0)
    end_time: float = Field(gt=0)
    mode: Literal["crop", "blur"] = "crop"
    quality: Literal["720p", "1080p"] = "1080p"
    auto_subtitle: bool = False
    subtitle_language: Literal["auto", "id", "en"] = "auto"


@app.get("/api/health")
def health():
    try:
        import faster_whisper  # noqa: F401

        whisper_ok = True
    except ImportError:
        whisper_ok = False
    return {
        "status": "ok",
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "yt_dlp": shutil.which("yt-dlp") is not None,
        "whisper": whisper_ok,
    }


@app.post("/api/info")
async def get_video_info(req: InfoRequest):
    if not is_valid_youtube_url(req.url):
        raise HTTPException(status_code=400, detail="Tautan YouTube tidak valid.")

    cmd = [
        "yt-dlp",
        "--dump-json",
        "--no-playlist",
        "--no-warnings",
        req.url.strip(),
    ]

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()

    if proc.returncode != 0:
        err_msg = stderr.decode("utf-8", errors="ignore").strip()
        raise HTTPException(
            status_code=422,
            detail=f"Gagal membaca info video: {err_msg[:200] or 'Video tidak tersedia'}",
        )

    data = json.loads(stdout.decode("utf-8"))
    duration = int(data.get("duration") or 0)
    if duration <= 0:
        raise HTTPException(
            status_code=422, detail="Video live stream atau tanpa durasi tidak didukung."
        )

    return {
        "id": data.get("id"),
        "title": data.get("title") or "Video YouTube",
        "duration": duration,
        "thumbnail": data.get("thumbnail"),
        "uploader": data.get("uploader"),
    }


def _run_clip_pipeline(job_id: str, req: ClipRequest) -> None:
    job = JOBS[job_id]
    job_dir = TEMP_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    raw_template = str(job_dir / "source.%(ext)s")
    duration = req.end_time - req.start_time

    width, height = (720, 1280) if req.quality == "720p" else (1080, 1920)
    max_src_h = 720 if req.quality == "720p" else 1080

    dl_start = max(0.0, req.start_time - 1.0)
    dl_end = req.end_time + 1.0
    trim_offset = req.start_time - dl_start

    try:
        job["status"] = "downloading"
        job["progress"] = 10
        job["message"] = "Mengunduh segmen video dari YouTube..."

        yt_cmd = [
            "yt-dlp",
            "--no-playlist",
            "--no-warnings",
            "-f",
            f"bestvideo[height<={max_src_h}][ext=mp4]+bestaudio[ext=m4a]/"
            f"bestvideo[height<={max_src_h}]+bestaudio/"
            f"best[height<={max_src_h}]/best",
            "--merge-output-format",
            "mp4",
            "--download-sections",
            f"*{dl_start:.2f}-{dl_end:.2f}",
            "-o",
            raw_template,
            req.url.strip(),
        ]

        yt_proc = subprocess.run(
            yt_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        if yt_proc.returncode != 0:
            raise RuntimeError(f"yt-dlp gagal: {yt_proc.stderr[-300:]}")

        source_files = list(job_dir.glob("source.*"))
        if not source_files:
            raise RuntimeError("File hasil unduhan tidak ditemukan.")
        source_path = source_files[0]

        title_proc = subprocess.run(
            ["yt-dlp", "--get-title", "--no-playlist", "--no-warnings", req.url.strip()],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        safe_title = sanitize_filename(title_proc.stdout.strip())
        sub_tag = "_sub" if req.auto_subtitle else ""
        output_filename = f"{safe_title}_{req.quality}_9x16{sub_tag}.mp4"
        output_path = job_dir / output_filename

        ass_path: Optional[Path] = None
        if req.auto_subtitle:
            job["status"] = "transcribing"
            job["progress"] = 30
            job["message"] = "Membuat subtitle otomatis dengan Whisper..."

            trimmed_audio = job_dir / "clip_audio.wav"
            audio_cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{trim_offset:.2f}",
                "-i",
                str(source_path),
                "-t",
                f"{duration:.2f}",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                str(trimmed_audio),
            ]
            audio_proc = subprocess.run(
                audio_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
            )
            if audio_proc.returncode == 0 and trimmed_audio.exists():
                candidate_ass = job_dir / "subtitles.ass"
                try:
                    cue_count = generate_shorts_ass(
                        trimmed_audio,
                        candidate_ass,
                        width=width,
                        height=height,
                        language=req.subtitle_language,
                    )
                    if cue_count > 0:
                        ass_path = candidate_ass
                except Exception as sub_err:
                    job["message"] = f"Subtitle dilewati ({str(sub_err)[:80]}), lanjut encoding..."
                finally:
                    trimmed_audio.unlink(missing_ok=True)

        job["status"] = "encoding"
        base_progress = 48 if req.auto_subtitle else 35
        job["progress"] = base_progress
        job["message"] = (
            "Mengonversi 9:16, burn-in subtitle & encoding H.264/AAC..."
            if ass_path
            else "Mengonversi rasio 9:16 & encoding H.264/AAC..."
        )

        sub_filter = f",ass='{escape_ffmpeg_filter_path(ass_path)}'" if ass_path else ""

        if req.mode == "crop":
            filter_args = [
                "-vf",
                f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height}{sub_filter}",
            ]
        else:
            bg_w, bg_h = width // 2, height // 2
            filter_complex = (
                f"[0:v]scale={bg_w}:{bg_h}:force_original_aspect_ratio=increase,"
                f"crop={bg_w}:{bg_h},boxblur=16:6,"
                f"scale={width}:{height}[bg];"
                f"[0:v]scale={width}:{height}:force_original_aspect_ratio=decrease[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2{sub_filter}[outv]"
            )
            filter_args = [
                "-filter_complex",
                filter_complex,
                "-map",
                "[outv]",
                "-map",
                "0:a?",
            ]

        ff_cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{trim_offset:.2f}",
            "-i",
            str(source_path),
            "-t",
            f"{duration:.2f}",
            *filter_args,
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-level",
            "4.1",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-tag:v",
            "avc1",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "44100",
            "-movflags",
            "+faststart",
            "-progress",
            "pipe:1",
            "-nostats",
            str(output_path),
        ]

        ff_proc = subprocess.Popen(
            ff_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        total_us = max(duration * 1_000_000, 1.0)
        assert ff_proc.stdout is not None
        for line in ff_proc.stdout:
            line = line.strip()
            if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                val = line.split("=", 1)[1]
                if val.isdigit():
                    ratio = min(int(val) / total_us, 1.0)
                    job["progress"] = int(base_progress + ratio * (98 - base_progress))

        ff_proc.wait()
        if ff_proc.returncode != 0 or not output_path.exists():
            err_tail = ff_proc.stderr.read()[-300:] if ff_proc.stderr else ""
            raise RuntimeError(f"FFmpeg gagal: {err_tail}")

        source_path.unlink(missing_ok=True)
        if ass_path:
            ass_path.unlink(missing_ok=True)

        job["status"] = "completed"
        job["progress"] = 100
        job["message"] = "Video siap diunduh!"
        job["output_path"] = str(output_path)
        job["filename"] = output_filename

    except Exception as exc:
        job["status"] = "error"
        job["progress"] = 0
        job["message"] = str(exc)[:300]
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)


@app.post("/api/clip")
async def create_clip(req: ClipRequest, background_tasks: BackgroundTasks):
    if not is_valid_youtube_url(req.url):
        raise HTTPException(status_code=400, detail="Tautan YouTube tidak valid.")

    duration = req.end_time - req.start_time
    if duration <= 0:
        raise HTTPException(
            status_code=400, detail="Waktu selesai harus lebih besar dari waktu mulai."
        )
    if duration > 60.05:
        raise HTTPException(
            status_code=400, detail="Durasi klip maksimal adalah 60 detik."
        )

    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "status": "queued",
        "progress": 5,
        "message": "Menyiapkan proses pemotongan...",
        "created_at": time.time(),
        "downloaded_at": None,
        "output_path": None,
        "filename": None,
    }

    background_tasks.add_task(_run_clip_pipeline, job_id, req)
    return {"job_id": job_id}


@app.get("/api/progress/{job_id}")
async def stream_progress(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(
            status_code=404, detail="Job tidak ditemukan atau sudah kedaluwarsa."
        )

    async def event_generator():
        while True:
            job = JOBS.get(job_id)
            if not job:
                yield f"data: {json.dumps({'status': 'error', 'message': 'Job kedaluwarsa.'})}\n\n"
                break

            payload = {
                "status": job["status"],
                "progress": job["progress"],
                "message": job["message"],
                "filename": job.get("filename"),
            }
            yield f"data: {json.dumps(payload)}\n\n"

            if job["status"] in ("completed", "error"):
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/download/{job_id}")
async def download_clip(job_id: str):
    job = JOBS.get(job_id)
    if not job or job["status"] != "completed" or not job.get("output_path"):
        raise HTTPException(
            status_code=404, detail="File tidak tersedia atau sudah kedaluwarsa."
        )

    output_path = Path(job["output_path"])
    if not output_path.exists():
        raise HTTPException(status_code=404, detail="File sudah dihapus.")

    filename = job.get("filename") or "youtube_short.mp4"
    if not job.get("downloaded_at"):
        job["downloaded_at"] = time.time()

    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename=filename,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Type": "video/mp4",
            "Cache-Control": "no-store",
        },
    )
