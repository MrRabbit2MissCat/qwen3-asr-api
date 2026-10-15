"""
调用 Qwen3-ASR API 的示例。

音频以 multipart/form-data 上传。
    file             音频文件
    language         语种，French / fr，留空自动检测
    timestamp_level  word 词级（默认），chunk 每个静音切片一条
法语示例：
    python3 examples/call_asr.py --audio /data/demo.mp3 --language French --timestamp-level word
服务地址默认打到本机 Nginx（8080），由 Nginx 转发到后端 Worker。
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import urllib.error
import urllib.request
import uuid


def post_audio(url: str, audio_path: str, language: str, timestamp_level: str, timeout: int) -> dict:
    boundary = uuid.uuid4().hex
    filename = os.path.basename(audio_path)
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    with open(audio_path, "rb") as handle:
        audio = handle.read()
    parts = [
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="language"\r\n\r\n{language}\r\n'.encode(),
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="timestamp_level"\r\n\r\n{timestamp_level}\r\n'.encode(),
        f"--{boundary}\r\n".encode(),
        (
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: {mime}\r\n\r\n"
        ).encode(),
        audio,
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    request = urllib.request.Request(url, data=b"".join(parts), method="POST")
    request.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="上传音频并打印转写文本与时间戳")
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1/asr")
    parser.add_argument("--audio", default="/data/demo.mp3")
    parser.add_argument("--language", default="French", help="French / fr / 留空自动检测")
    parser.add_argument("--timestamp-level", default="chunk", choices=["word", "chunk"], help="word 词级，chunk 切片级")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--output", default="", help="把完整 JSON 写到这个路径")
    args = parser.parse_args()

    if not os.path.isfile(args.audio):
        print(f"音频不存在: {args.audio}", file=sys.stderr)
        return 1

    print(f"上传 {args.audio}  语种={args.language or 'auto'}  时间戳={args.timestamp_level}  ->  {args.url}")
    try:
        payload = post_audio(args.url, args.audio, args.language, args.timestamp_level, args.timeout)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        print(f"请求失败 HTTP {exc.code}: {detail}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"请求失败: {exc}", file=sys.stderr)
        return 1

    if args.output:
        parent = os.path.dirname(os.path.abspath(args.output))
        os.makedirs(parent, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)

    print(f"语言: {payload.get('language', '')}")
    print(f"时长: {payload.get('duration')}s  耗时: {payload.get('elapsed_sec')}s  Worker: {payload.get('worker')}")
    print(f"时间戳级别: {payload.get('timestamp_level')}  条数: {len(payload.get('timestamps') or [])}")
    print("转写:")
    print(payload.get("text", ""))
    stamps = payload.get("timestamps") or []
    preview = stamps[:8]
    if preview:
        print("时间戳预览:")
        for item in preview:
            print(f"  {item.get('start'):>8.3f} - {item.get('end'):>8.3f}  {item.get('text')}")
        if len(stamps) > len(preview):
            print(f"  ... 其余 {len(stamps) - len(preview)} 条见 JSON")
    if payload.get("warnings"):
        print("警告:")
        for item in payload["warnings"]:
            print(f"  {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
