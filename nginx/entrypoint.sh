#!/bin/sh
# 周期性解析 asr-worker 的全部容器 IP，写成 least_conn 上游。
# docker compose --scale 增减副本后，IP 变化会触发 nginx reload，无需改配置。
set -eu

SERVICE="${ASR_UPSTREAM_SERVICE:-asr-worker}"
PORT="${ASR_UPSTREAM_PORT:-8000}"
DNS="${ASR_DNS:-127.0.0.11}"
UPSTREAM_FILE=/etc/nginx/conf.d/00-upstream.conf
IP_FILE=/tmp/asr_upstream_ips

write_upstream() {
    ips=$(dig +short "$SERVICE" A @"$DNS" 2>/dev/null | awk '/^[0-9.]+$/ {print}' | sort -u || true)
    if [ -z "$ips" ]; then
        ips="127.0.0.1"
    fi
    {
        echo "upstream asr_backend {"
        echo "    least_conn;"
        echo "$ips" | while read -r ip; do
            [ -n "$ip" ] && echo "    server ${ip}:${PORT} max_fails=3 fail_timeout=30s;"
        done
        echo "}"
    } > "$UPSTREAM_FILE"
    printf '%s\n' "$ips" > "$IP_FILE"
}

write_upstream
nginx -g "daemon off;" &
nginx_pid=$!
last=$(cat "$IP_FILE" || true)

while kill -0 "$nginx_pid" 2>/dev/null; do
    sleep 5
    write_upstream || true
    current=$(cat "$IP_FILE" || true)
    if [ "$current" != "$last" ]; then
        nginx -s reload || true
        last=$current
    fi
done
wait "$nginx_pid"
