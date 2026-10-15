# 本机拉取 docker.io/library/nginx 会卡住，改用已在本地的 Ubuntu 安装 nginx。
FROM ubuntu:spatialmp4

RUN apt-get update \
    && apt-get install -y --no-install-recommends nginx dnsutils ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && rm -f /etc/nginx/sites-enabled/default /etc/nginx/conf.d/default.conf

COPY nginx.conf /etc/nginx/nginx.conf
COPY server.conf /etc/nginx/conf.d/10-server.conf
COPY entrypoint.sh /entrypoint.sh
RUN sed -i 's/\r$//' /entrypoint.sh && chmod +x /entrypoint.sh

EXPOSE 80
ENTRYPOINT ["/entrypoint.sh"]
