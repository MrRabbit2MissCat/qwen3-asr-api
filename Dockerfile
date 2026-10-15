# 在已发布的 Qwen3-ASR 批处理镜像上追加 API 进程。
# 基镜像里已有 Qwen3-ASR-1.7B、ffmpeg、qwen-asr、torch；这里只补 Web 依赖、对齐模型和启动命令。
FROM harbor-internal.datatang.com/rd-tools/audio:asr_qwen3_x86_gpu_v1.7 AS runtime

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt -i https://mirrors.aliyun.com/pypi/simple/

COPY api_server.py /root/api_server.py

FROM runtime AS aligned
COPY Qwen3-ForcedAligner-0.6B /root/Qwen3-ForcedAligner-0.6B

WORKDIR /root
ENV QWEN_ASR_MODEL=/root/Qwen3-ASR-1.7B \
    QWEN_FORCED_ALIGNER=/root/Qwen3-ForcedAligner-0.6B \
    ASR_MAX_CONCURRENCY=1 \
    ASR_CHUNK_SEC=60 \
    INFO_XLSX=/output/info.xlsx \
    PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["python3", "-m", "uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--log-level", "warning"]
