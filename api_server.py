# coding=utf-8
"""
Qwen3-ASR HTTP 推理服务。

要解决的问题
    批处理脚本 qwen_asr_datatang.py 只能扫目录落盘。这里改成启动即驻留模型的 API：
    客户端用 multipart/form-data 上传音频，返回全文、语言和时间戳。
    表单字段 timestamp_level：word 为词级（默认），chunk 为每个静音切片一条。

交付形态
    - 本进程是一个推理 Worker，监听 8000。单进程加载一份模型，避免多进程把显存复制多份。
    - 多卡 / 多容器时由 Nginx 按最少连接数（least_conn）分发；容器内部再用信号量限制同时占 GPU 的请求数。
    - 长音频先用 ffmpeg 静音切成不超过 ASR_CHUNK_SEC 的片段（默认 60 秒，低于 ForcedAligner 的 5 分钟上限），
      逐段转写后把时间戳加上片段起点，拼回整段时间轴。

异常策略
    单次请求失败只记录 warning/error 并返回 JSON，进程不退出。统计和问题写入 info.xlsx 的两个 sheet。
    控制台不打 info 日志；转写过程只刷新进度条（百分比、已用时间、剩余时间）。

路径
    超长路径读取走 dtlib.dtio.fs.longname；写入表格的文件名会去掉 Windows 长路径前缀，只保留上传文件名。
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import socket
import subprocess
import tempfile
import threading
import time
import traceback
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from qwen_asr import Qwen3ASRModel

try:
    from dtlib.dtio.fs import longname as _longname
except Exception:
    _longname = None


# 只保留警告和错误。进度条走 stdout，不进这条日志。
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("qwen_asr_api")
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("qwen_asr").setLevel(logging.ERROR)


LANG_CODE_TO_NAME = {
    "zh": "Chinese",
    "en": "English",
    "yue": "Cantonese",
    "ar": "Arabic",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "id": "Indonesian",
    "it": "Italian",
    "ko": "Korean",
    "ru": "Russian",
    "th": "Thai",
    "vi": "Vietnamese",
    "ja": "Japanese",
    "tr": "Turkish",
    "hi": "Hindi",
    "ms": "Malay",
    "nl": "Dutch",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "pl": "Polish",
    "cs": "Czech",
    "fil": "Filipino",
    "fa": "Persian",
    "el": "Greek",
    "hu": "Hungarian",
    "mk": "Macedonian",
    "ro": "Romanian",
}


def strip_long_prefix(path: str) -> str:
    """去掉 longname 加上的 Windows 长路径前缀，便于计算相对路径或展示文件名。"""
    prefixes = ("\\\\?\\UNC\\", "\\\\?\\", "//?/")
    for prefix in prefixes:
        if path.startswith(prefix):
            rest = path[len(prefix) :]
            if prefix.endswith("UNC\\"):
                return "//" + rest.replace("\\", "/")
            return rest
    return path


def fs_path(path: str) -> str:
    """读取超长路径时转成系统可打开的形式。"""
    text = str(path)
    if _longname is None or (os.name != "nt" and len(text) < 240):
        return text
    try:
        return _longname(text)
    except Exception as exc:
        logger.warning("超长路径转换失败，改用原路径: %s", exc)
        return text


def resolve_timestamp_level(level: str) -> str:
    """请求里的时间戳粒度。空值按 word。无法识别时抛出 ValueError，由接口返回 400。"""
    text = (level or "").strip().lower()
    if not text or text == "word":
        return "word"
    if text == "chunk":
        return "chunk"
    raise ValueError("timestamp_level 只支持 word 或 chunk")


def resolve_language(language: str) -> Optional[str]:
    text = (language or "").strip()
    if not text or text.lower() in {"auto", "none", "null"}:
        return None
    mapped = LANG_CODE_TO_NAME.get(text.lower())
    if mapped:
        return mapped
    return text


def join_texts(parts: Sequence[str]) -> str:
    merged = ""
    for part in parts:
        piece = str(part).strip()
        if not piece:
            continue
        if not merged:
            merged = piece
            continue
        prev, nxt = merged[-1], piece[0]
        cjk_prev = "\u4e00" <= prev <= "\u9fff"
        cjk_next = "\u4e00" <= nxt <= "\u9fff"
        if prev.isalnum() and nxt.isalnum() and not cjk_prev and not cjk_next:
            merged += " " + piece
        else:
            merged += piece
    return merged


def display_name(filename: Optional[str]) -> str:
    raw = strip_long_prefix(filename or "audio")
    name = Path(raw.replace("\\", "/")).name
    return name or "audio"


@dataclass
class AsrConfig:
    model_path: str = "/root/Qwen3-ASR-1.7B"
    aligner_path: str = "/root/Qwen3-ForcedAligner-0.6B"
    max_new_tokens: int = 1536
    chunk_sec: float = 60.0
    max_concurrency: int = 1
    info_xlsx: str = "/output/info.xlsx"
    silence_noise_db: float = -35.0
    silence_sec: float = 0.4
    max_upload_mb: int = 512

    @classmethod
    def from_env(cls) -> "AsrConfig":
        return cls(
            model_path=os.getenv("QWEN_ASR_MODEL", cls.model_path),
            aligner_path=os.getenv("QWEN_FORCED_ALIGNER", cls.aligner_path),
            max_new_tokens=int(os.getenv("QWEN_MAX_NEW_TOKENS", cls.max_new_tokens)),
            chunk_sec=float(os.getenv("ASR_CHUNK_SEC", cls.chunk_sec)),
            max_concurrency=max(1, int(os.getenv("ASR_MAX_CONCURRENCY", cls.max_concurrency))),
            info_xlsx=os.getenv("INFO_XLSX", cls.info_xlsx),
            silence_noise_db=float(os.getenv("ASR_SILENCE_NOISE_DB", cls.silence_noise_db)),
            silence_sec=float(os.getenv("ASR_SILENCE_SEC", cls.silence_sec)),
            max_upload_mb=int(os.getenv("ASR_MAX_UPLOAD_MB", cls.max_upload_mb)),
        )


class ProgressBar:
    """按已处理音频时长估算剩余时间，每个切片打一行，方便 docker logs 查看。"""

    def __init__(self, total_sec: float) -> None:
        self.total = max(float(total_sec), 0.001)
        self.done = 0.0
        self.started = time.time()

    def advance(self, sec: float, label: str) -> None:
        self.done += max(0.0, sec)
        elapsed = time.time() - self.started
        ratio = min(1.0, self.done / self.total)
        remain = (elapsed * (1.0 - ratio) / ratio) if ratio >= 0.02 else 0.0
        width = 28
        filled = int(width * ratio)
        bar = "#" * filled + "-" * (width - filled)
        print(
            f"[{bar}] {ratio * 100:5.1f}% {label} 已用 {elapsed:.0f}s 剩余 {remain:.0f}s",
            flush=True,
        )


class StatsWorkbook:
    """问题与统计分 sheet 写入 info.xlsx。写失败只告警，不影响转写结果。"""

    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.Lock()

    def _open(self):
        from openpyxl import Workbook, load_workbook

        target = Path(self.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            book = load_workbook(target)
        else:
            book = Workbook()
            default = book.active
            book.remove(default)
        if "统计" not in book.sheetnames:
            sheet = book.create_sheet("统计")
            sheet.append(["时间", "文件名", "语言", "时长秒", "耗时秒", "时间戳条数", "状态", "文本预览"])
        if "问题" not in book.sheetnames:
            sheet = book.create_sheet("问题")
            sheet.append(["时间", "文件名", "级别", "信息"])
        return book

    def add_stat(self, row: Sequence[Any]) -> None:
        self._append("统计", row)

    def add_problem(self, filename: str, level: str, message: str) -> None:
        self._append("问题", [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), filename, level, message])

    def _append(self, sheet_name: str, row: Sequence[Any]) -> None:
        with self._lock:
            try:
                book = self._open()
                book[sheet_name].append(list(row))
                book.save(self.path)
            except Exception as exc:
                logger.warning("写入 info.xlsx 失败: %s", exc)


class AudioCutter:
    """把任意格式音频转成 16k 单声道 wav，并按静音切成有上限的时间窗。"""

    def __init__(self, chunk_sec: float, silence_noise_db: float, silence_sec: float) -> None:
        self.chunk_sec = chunk_sec
        self.silence_noise_db = silence_noise_db
        self.silence_sec = silence_sec

    def normalize(self, src: str, dst: str) -> None:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-i", fs_path(src),
            "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
            dst,
        ]
        self._run(cmd, f"音频标准化失败: {src}")

    def duration(self, wav_path: str) -> float:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            fs_path(wav_path),
        ]
        try:
            out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True).strip()
            return max(0.0, float(out))
        except Exception as exc:
            logger.warning("读取时长失败，按 0 处理: %s", exc)
            return 0.0

    def windows(self, wav_path: str, duration: float) -> List[Tuple[float, float]]:
        spans = self._speech_spans(wav_path, duration)
        if not spans:
            return self._hard_split(0.0, duration)
        packed: List[Tuple[float, float]] = []
        start, end = spans[0]
        for span_start, span_end in spans[1:]:
            if span_end - start <= self.chunk_sec:
                end = span_end
            else:
                packed.extend(self._hard_split(start, end))
                start, end = span_start, span_end
        packed.extend(self._hard_split(start, end))
        return [(s, e) for s, e in packed if e - s >= 0.3]

    def cut(self, wav_path: str, start: float, end: float, dst: str) -> None:
        # wav 上 -c copy 配合 -ss 会得到空文件，这里重新编码成 16k PCM。
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
            "-i", fs_path(wav_path),
            "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
            dst,
        ]
        self._run(cmd, f"切片失败: {start:.2f}-{end:.2f}")

    def _speech_spans(self, wav_path: str, duration: float) -> List[Tuple[float, float]]:
        cmd = [
            "ffmpeg", "-hide_banner", "-nostats", "-nostdin",
            "-i", fs_path(wav_path),
            "-af", f"silencedetect=noise={self.silence_noise_db}dB:d={self.silence_sec}",
            "-f", "null", "-",
        ]
        try:
            proc = subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        except Exception as exc:
            logger.warning("静音检测失败，改为固定窗口: %s", exc)
            return []
        starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", proc.stderr or "")]
        ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", proc.stderr or "")]
        silences: List[Tuple[float, float]] = []
        for index, silence_start in enumerate(starts):
            silence_end = ends[index] if index < len(ends) else duration
            silences.append((silence_start, min(duration, silence_end)))
        spans: List[Tuple[float, float]] = []
        cursor = 0.0
        for silence_start, silence_end in silences:
            if silence_start - cursor >= 0.3:
                spans.append((cursor, silence_start))
            cursor = max(cursor, silence_end)
        if duration - cursor >= 0.3:
            spans.append((cursor, duration))
        return spans

    def _hard_split(self, start: float, end: float) -> List[Tuple[float, float]]:
        windows: List[Tuple[float, float]] = []
        cursor = start
        while end - cursor >= 0.3:
            nxt = min(end, cursor + self.chunk_sec)
            windows.append((cursor, nxt))
            if nxt >= end:
                break
            cursor = nxt
        return windows

    @staticmethod
    def _run(cmd: List[str], title: str) -> None:
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as exc:
            err = exc.stderr.decode("utf-8", errors="ignore") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            raise RuntimeError(f"{title}: {err.strip()}") from exc


class QwenAsrEngine:
    """驻留 ASR（以及可选的 ForcedAligner）。同一时刻只允许一路 GPU 推理。"""

    def __init__(self, config: AsrConfig) -> None:
        self.config = config
        self.ready = False
        self.aligner_enabled = False
        self.device = "cpu"
        self.worker = socket.gethostname()
        self.cutter = AudioCutter(config.chunk_sec, config.silence_noise_db, config.silence_sec)
        self.stats = StatsWorkbook(config.info_xlsx)
        self._gpu_lock = threading.Lock()
        self.model = self._load_model()
        self.ready = self.model is not None

    def _dtype_and_device(self) -> Tuple[torch.dtype, str]:
        if not torch.cuda.is_available():
            logger.warning("CUDA 不可用，ASR 将使用 CPU，长音频会非常慢")
            return torch.float32, "cpu"
        bf16_ok = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        return (torch.bfloat16 if bf16_ok else torch.float16), "cuda:0"

    def _aligner_ready(self) -> bool:
        root = Path(self.config.aligner_path)
        if not root.is_dir():
            return False
        for pattern in ("*.safetensors", "*.bin"):
            for weight in root.glob(pattern):
                if weight.stat().st_size > 1_000_000_000:
                    return True
        return False

    def _load_model(self) -> Optional[Qwen3ASRModel]:
        dtype, device = self._dtype_and_device()
        self.device = device
        kwargs: Dict[str, Any] = {
            "dtype": dtype,
            "device_map": device,
            "max_inference_batch_size": 1,
            "max_new_tokens": self.config.max_new_tokens,
        }
        if self._aligner_ready():
            kwargs["forced_aligner"] = self.config.aligner_path
            kwargs["forced_aligner_kwargs"] = {"dtype": dtype, "device_map": device}
            self.aligner_enabled = True
        else:
            logger.warning("未找到可用的 ForcedAligner（%s），时间戳退化为切片级", self.config.aligner_path)
        try:
            return Qwen3ASRModel.from_pretrained(self.config.model_path, **kwargs)
        except Exception as exc:
            logger.error("模型加载失败: %s\n%s", exc, traceback.format_exc())
            self.stats.add_problem("-", "error", f"模型加载失败: {exc}")
            return None

    def transcribe(self, audio_path: str, language: str, filename: str, timestamp_level: str = "word") -> Dict[str, Any]:
        if self.model is None:
            raise RuntimeError("模型未就绪")
        started = time.time()
        warnings: List[str] = []
        lang = resolve_language(language)
        level = resolve_timestamp_level(timestamp_level)
        use_word = level == "word" and self.aligner_enabled
        if level == "word" and not self.aligner_enabled:
            logger.warning("请求词级时间戳，但对齐模型不可用，改为切片级")
            level = "chunk"
        with tempfile.TemporaryDirectory(prefix="asr_api_") as tmp:
            wav_path = os.path.join(tmp, "audio.wav")
            try:
                self.cutter.normalize(audio_path, wav_path)
            except Exception as exc:
                self.stats.add_problem(filename, "error", str(exc))
                raise
            duration = self.cutter.duration(wav_path)
            windows = self.cutter.windows(wav_path, duration) or [(0.0, duration)]
            progress = ProgressBar(duration if duration > 0 else self.config.chunk_sec)
            stamps: List[Dict[str, Any]] = []
            languages: List[str] = []
            clip_texts: List[str] = []
            cursor = 0.0
            for index, (start, end) in enumerate(windows, start=1):
                if start > cursor:
                    progress.advance(start - cursor, "静音")
                label = f"切片 {index}/{len(windows)}"
                clip = os.path.join(tmp, f"clip_{index:04d}.wav")
                try:
                    self.cutter.cut(wav_path, start, end, clip)
                    if self.cutter.duration(clip) < 0.2:
                        logger.warning("%s 切片过短，已跳过", label)
                        continue
                    with self._gpu_lock:
                        piece, detected, clip_text = self._transcribe_clip(clip, lang, end - start, use_word)
                    if clip_text:
                        clip_texts.append(clip_text)
                    for item in piece:
                        item_start = round(start + item[0], 3)
                        item_end = round(min(duration or (start + item[1]), start + item[1]), 3)
                        if item_end <= item_start or not item[2]:
                            continue
                        stamps.append({"text": item[2], "start": item_start, "end": item_end})
                    if detected:
                        languages.append(detected)
                except Exception as exc:
                    message = f"{label} {start:.2f}-{end:.2f}s 失败: {exc}"
                    logger.error(message)
                    warnings.append(message)
                    self.stats.add_problem(filename, "error", message)
                finally:
                    progress.advance(max(0.0, end - start), label)
                    cursor = max(cursor, end)
            if duration > cursor:
                progress.advance(duration - cursor, "结尾静音")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        elapsed = round(time.time() - started, 3)
        text = join_texts(clip_texts) or join_texts([item["text"] for item in stamps])
        status = "ok" if not warnings else "partial"
        if not text and warnings:
            status = "error"
        self.stats.add_stat(
            [
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                filename,
                languages[0] if languages else (lang or "auto"),
                round(duration, 3),
                elapsed,
                len(stamps),
                status,
                text[:200],
            ]
        )
        payload = {
            "language": languages[0] if languages else (lang or ""),
            "text": text,
            "duration": round(duration, 3),
            "elapsed_sec": elapsed,
            "worker": self.worker,
            "timestamp_level": level,
            "timestamps": stamps,
        }
        if warnings:
            payload["warnings"] = warnings
        if status == "error":
            raise RuntimeError(warnings[0] if warnings else "转写失败")
        return payload

    def _transcribe_clip(
        self, clip_path: str, language: Optional[str], fallback: float, use_word: bool
    ) -> Tuple[List[Tuple[float, float, str]], str, str]:
        with torch.inference_mode():
            results = self.model.transcribe(
                audio=fs_path(clip_path),
                language=language,
                return_time_stamps=use_word,
            )
        if not results:
            return [], "", ""
        result = results[0]
        detected = str(getattr(result, "language", "") or "")
        text = str(getattr(result, "text", "") or "").strip()
        raw_stamps = getattr(result, "time_stamps", None) if use_word else None
        segments: List[Tuple[float, float, str]] = []
        for item in self._iter_stamps(raw_stamps):
            start, end, piece = self._read_stamp(item)
            if piece:
                segments.append((start, end, piece))
        if not segments and text:
            segments.append((0.0, max(0.0, fallback), text))
        return segments, detected, text

    @staticmethod
    def _iter_stamps(raw: Any) -> List[Any]:
        """qwen-asr 的 time_stamps 是 ForcedAlignResult，不是 list。"""
        if raw is None:
            return []
        items = getattr(raw, "items", None)
        if items is not None:
            return list(items)
        if isinstance(raw, dict):
            nested = raw.get("items", raw.get("time_stamps"))
            return list(nested) if isinstance(nested, (list, tuple)) else []
        if isinstance(raw, (list, tuple)):
            return list(raw)
        try:
            return list(raw)
        except TypeError:
            return []

    @staticmethod
    def _read_stamp(item: Any) -> Tuple[float, float, str]:
        if isinstance(item, dict):
            text = str(item.get("text", "") or "").strip()
            start = float(item.get("start_time", item.get("start", 0.0)) or 0.0)
            end = float(item.get("end_time", item.get("end", 0.0)) or 0.0)
            return start, end, text
        text = str(getattr(item, "text", "") or "").strip()
        start = float(getattr(item, "start_time", getattr(item, "start", 0.0)) or 0.0)
        end = float(getattr(item, "end_time", getattr(item, "end", 0.0)) or 0.0)
        return start, end, text


CONFIG = AsrConfig.from_env()
ENGINE: Optional[QwenAsrEngine] = None
QUEUE = asyncio.Semaphore(CONFIG.max_concurrency)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ENGINE
    try:
        ENGINE = QwenAsrEngine(CONFIG)
        if not ENGINE.ready:
            logger.error("服务已启动，但模型不可用")
    except Exception as exc:
        logger.error("初始化失败: %s\n%s", exc, traceback.format_exc())
        ENGINE = None
    yield


app = FastAPI(title="Qwen3-ASR API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> JSONResponse:
    if ENGINE is None or not ENGINE.ready:
        return JSONResponse({"status": "loading", "worker": socket.gethostname()}, status_code=503)
    return JSONResponse(
        {
            "status": "ok",
            "worker": ENGINE.worker,
            "device": ENGINE.device,
            "aligner": ENGINE.aligner_enabled,
            "queue_limit": CONFIG.max_concurrency,
        }
    )


@app.post("/v1/asr")
async def asr(
    file: UploadFile = File(..., description="音频文件，wav/mp3/m4a 等 ffmpeg 可读格式"),
    language: str = Form("", description="语种，如 French / fr；留空则自动检测"),
    timestamp_level: str = Form("word", description="时间戳粒度：word 词级，chunk 切片级"),
) -> JSONResponse:
    filename = display_name(file.filename)
    try:
        resolve_timestamp_level(timestamp_level)
    except ValueError as exc:
        return JSONResponse({"error": str(exc), "file": filename}, status_code=400)
    if ENGINE is None or not ENGINE.ready:
        return JSONResponse({"error": "模型未就绪", "worker": socket.gethostname()}, status_code=503)
    suffix = Path(filename).suffix or ".bin"
    tmp_path = ""
    try:
        async with QUEUE:
            with tempfile.NamedTemporaryFile(prefix="upload_", suffix=suffix, delete=False) as tmp:
                tmp_path = tmp.name
                size = 0
                limit = CONFIG.max_upload_mb * 1024 * 1024
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > limit:
                        raise RuntimeError(f"文件超过上限 {CONFIG.max_upload_mb}MB")
                    tmp.write(chunk)
            payload = await asyncio.to_thread(
                ENGINE.transcribe, tmp_path, language, filename, timestamp_level
            )
        return JSONResponse(payload)
    except Exception as exc:
        logger.error("请求失败 %s: %s", filename, exc)
        if ENGINE is not None:
            ENGINE.stats.add_problem(filename, "error", str(exc))
        return JSONResponse({"error": str(exc), "file": filename}, status_code=500)
    finally:
        await file.close()
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError as exc:
                logger.warning("临时文件删除失败: %s", exc)
