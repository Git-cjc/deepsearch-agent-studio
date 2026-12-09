# 基于 postgres:16-alpine 多阶段编译安装 pgvector，保持 musl/Alpine 与现有数据卷 collation 完全兼容
FROM postgres:16-alpine AS builder

ARG PGVECTOR_VERSION=0.8.0

RUN apk add --no-cache build-base curl tar \
    && mkdir -p /tmp/pgvector \
    && curl -sSL "https://github.com/pgvector/pgvector/archive/refs/tags/v${PGVECTOR_VERSION}.tar.gz" \
       | tar -xz --strip-components=1 -C /tmp/pgvector \
    && make -C /tmp/pgvector OPTFLAGS="" with_llvm=no \
    && make -C /tmp/pgvector DESTDIR=/install with_llvm=no install

FROM postgres:16-alpine

COPY --from=builder /install/usr/local/lib/postgresql/vector.so /usr/local/lib/postgresql/
COPY --from=builder /install/usr/local/share/postgresql/extension/vector* /usr/local/share/postgresql/extension/
