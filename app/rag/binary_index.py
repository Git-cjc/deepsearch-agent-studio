"""高性能本地混合 RAG 二进制持久化索引与亚线性检索引擎。

设计原则（严格零应用层缓存、跨进程无状态读取）：
1. 每次查询均通过 `os.open` -> 按需 `os.pread` -> `os.close` 直接读取磁盘索引文件，
   不在进程内驻留索引副本、全表数据或 Query Cache，天然支持多进程零重启热感知；
2. 词典与倒排表：按 Scope（全局 `""` 及各 `kb_name`）构建静态开放寻址哈希表（O(1) 查找）
   + SoA（Structure-of-Arrays）Impact-Ordered BM25+ 倒排表，结合向量化局部累加 / MaxScore 上界剪枝
   与 `np.argpartition` 线性 Top-K 选择；
3. 向量检索：按 Scope 构建 Spherical K-Means IVF-Flat 分区倒排结构，每簇连续打包存储，
   大库仅探测 Top-nprobe 簇（单簇 1 次 `os.pread`），小库（N <= 64）单簇全量精确扫描；
4. 延迟回表（Late Materialization）：打分与 RRF 融合全程仅操作整型局部下标与 float32 分数，
   仅对最终胜出的 `top_k` 条目按 64-bit 定长目录偏移 `os.pread` 解码 UTF-8 正文与元数据。
"""

from __future__ import annotations

import heapq
import math
import os
import struct
import threading
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.rag.tokenizer import tokenize_for_bm25

MAGIC = b"DSRAGIDX"
FORMAT_VERSION = 1

BM25_K1 = 1.5
BM25_B = 0.75

# Header (64 bytes):
# magic(8s), format_version(I), schema_version(I), num_docs(I), vec_dim(I),
# num_scopes(I), has_vectors(I), index_version(Q), doc_table_offset(Q), scope_table_offset(Q)
HDR_STRUCT = struct.Struct("<8sIIIIIIQQQ")
HEADER_SIZE = 64

# Doc directory entry (24 bytes):
# chunk_id(I), vec_idx(I), payload_offset(Q), payload_len(I), reserved(I)
DOC_STRUCT = struct.Struct("<IIQII")

# Scope directory entry (72 bytes):
# name_hash(Q), name_off(Q), name_len(I), doc_count(I), is_contig(I), vec_start(I),
# idx_arr_off(Q), ht_off(Q), ht_mask(I), ivf_c(I), ivf_meta_off(Q), ivf_data_off(Q)
SCOPE_STRUCT = struct.Struct("<QQIIIIQQIIQQ")

# Hash table slot (32 bytes):
# term_hash(Q), term_off(Q), posting_off(Q), term_len(I), df(I)
SLOT_STRUCT = struct.Struct("<QQQII")

# Payload field lengths header (20 bytes):
# kb_name_len, doc_title_len, file_path_len, section_path_len, content_len
PLEN_STRUCT = struct.Struct("<IIIII")

IVF_SMALL_EXACT_THRESHOLD = 64
DEFAULT_SPARSE_THRESHOLD = 65536


@dataclass(frozen=True)
class SearchHit:
    chunk_id: int
    kb_name: str
    doc_title: str
    file_path: str
    section_path: str
    content: str
    rrf_score: float
    bm25_rank: int | None
    vector_rank: int | None


@dataclass(frozen=True)
class BinaryIndexHeader:
    format_version: int
    schema_version: int
    num_docs: int
    vec_dim: int
    num_scopes: int
    has_vectors: bool
    index_version: int
    doc_table_offset: int
    scope_table_offset: int


def _hash64(data: bytes) -> int:
    """基于 C 实现的双盐 CRC32 计算非零 64-bit 哈希，避免 Python 进程间 hash 随机化。"""
    h1 = zlib.crc32(data) & 0xFFFFFFFF
    h2 = zlib.crc32(data, 0x9E3779B9) & 0xFFFFFFFF
    val = (h1 << 32) | h2
    return val if val != 0 else 1


def _pread_exact(fd: int, length: int, offset: int) -> bytes:
    """从指定文件偏移精确读取 `length` 字节，安全处理短读。"""
    if length <= 0:
        return b""
    chunk = os.pread(fd, length, offset)
    if len(chunk) == length:
        return chunk
    if not chunk:
        raise EOFError(f"二进制索引文件读取越界或截断: offset={offset}, need={length}")
    parts = [chunk]
    remaining = length - len(chunk)
    cur_off = offset + len(chunk)
    while remaining > 0:
        more = os.pread(fd, remaining, cur_off)
        if not more:
            raise EOFError(f"二进制索引文件读取截断: offset={cur_off}, remaining={remaining}")
        parts.append(more)
        remaining -= len(more)
        cur_off += len(more)
    return b"".join(parts)


def _align_buffer(buf: bytearray, alignment: int) -> None:
    rem = len(buf) % alignment
    if rem:
        buf.extend(b"\x00" * (alignment - rem))


def _build_ivf_clusters(
    vecs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """为单个 Scope 构建 Spherical K-Means IVF-Flat 聚类索引。

    当样本数 <= IVF_SMALL_EXACT_THRESHOLD 时退化为单簇全量精确结构，保证小规模测试 100% 精确。
    返回: (centroids[C, D], sorted_vecs[N, D], local_order[N], cluster_counts_offsets[C + 1])
    """
    n, dim = vecs.shape
    if n == 0:
        return (
            np.zeros((0, dim), dtype=np.float32),
            np.zeros((0, dim), dtype=np.float32),
            np.zeros(0, dtype=np.uint32),
            np.zeros(1, dtype=np.uint32),
        )
    if n <= IVF_SMALL_EXACT_THRESHOLD:
        centroids = np.zeros((1, dim), dtype=np.float32)
        order = np.arange(n, dtype=np.uint32)
        offsets = np.array([0, n], dtype=np.uint32)
        return centroids, np.ascontiguousarray(vecs, dtype=np.float32), order, offsets

    vecs_f32 = np.ascontiguousarray(vecs, dtype=np.float32)
    num_clusters = min(256, max(8, int(round(math.sqrt(n)))))
    centroids = np.empty((num_clusters, dim), dtype=np.float32)

    # 确定性 Farthest-First（最小最大余弦）种子选择，完全可复现
    centroids[0] = vecs_f32[0]
    max_sim = vecs_f32 @ centroids[0]
    for k in range(1, num_clusters):
        centroids[k] = vecs_f32[int(np.argmin(max_sim))]
        new_sim = vecs_f32 @ centroids[k]
        np.maximum(max_sim, new_sim, out=max_sim)

    # 12 轮 Spherical K-Means 迭代
    for _ in range(12):
        assign = np.argmax(vecs_f32 @ centroids.T, axis=1)
        for c in range(num_clusters):
            mask = assign == c
            if np.any(mask):
                mean_vec = vecs_f32[mask].mean(axis=0)
                norm = float(np.linalg.norm(mean_vec))
                if norm > 0.0:
                    centroids[c] = mean_vec / norm

    assign = np.argmax(vecs_f32 @ centroids.T, axis=1)
    order = np.argsort(assign, kind="stable").astype(np.uint32)
    counts = np.bincount(assign, minlength=num_clusters)
    offsets = np.zeros(num_clusters + 1, dtype=np.uint32)
    np.cumsum(counts, out=offsets[1:])
    return (
        np.ascontiguousarray(centroids, dtype=np.float32),
        np.ascontiguousarray(vecs_f32[order], dtype=np.float32),
        order,
        offsets,
    )


def _normalize_scope_name(kb_name: str | None) -> str:
    clean = (kb_name or "").strip()
    if clean.lower() in {"", "all", "*"} or clean == "全部":
        return ""
    return clean


def read_binary_index_header(path: Path) -> BinaryIndexHeader | None:
    """无状态读取二进制索引 64B 头部；文件不存在或损坏时返回 None。"""
    if not path.exists() or not path.is_file():
        return None
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            hdr_bytes = _pread_exact(fd, HEADER_SIZE, 0)
        finally:
            os.close(fd)
    except OSError:
        return None
    except EOFError:
        return None

    (
        magic,
        fmt_ver,
        schema_ver,
        num_docs,
        vec_dim,
        num_scopes,
        has_vec,
        index_ver,
        doc_off,
        scope_off,
    ) = HDR_STRUCT.unpack_from(hdr_bytes, 0)
    if magic != MAGIC or fmt_ver != FORMAT_VERSION:
        return None
    return BinaryIndexHeader(
        format_version=fmt_ver,
        schema_version=schema_ver,
        num_docs=num_docs,
        vec_dim=vec_dim,
        num_scopes=num_scopes,
        has_vectors=bool(has_vec),
        index_version=index_ver,
        doc_table_offset=doc_off,
        scope_table_offset=scope_off,
    )


def build_and_save_binary_index(
    target_path: Path,
    *,
    rows: Sequence[Any],
    embeddings_matrix: np.ndarray | None,
    index_version: int,
    schema_version: int,
) -> dict[str, Any]:
    """构建持久化二进制倒排 + IVF-Flat 索引并通过临时文件原子替换落盘。"""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    num_docs = len(rows)

    has_vectors = (
        embeddings_matrix is not None
        and embeddings_matrix.ndim == 2
        and embeddings_matrix.shape[0] == num_docs
        and num_docs > 0
        and embeddings_matrix.shape[1] > 0
    )
    vec_dim = int(embeddings_matrix.shape[1]) if has_vectors and embeddings_matrix is not None else 0
    vecs_f32 = (
        np.ascontiguousarray(embeddings_matrix, dtype=np.float32)
        if has_vectors and embeddings_matrix is not None
        else None
    )

    buf = bytearray(HEADER_SIZE)

    # 1. Payload 区 + Doc Directory 偏移收集
    doc_dir_entries: list[tuple[int, int, int, int]] = []
    parsed_tokens: list[list[str]] = []
    scopes_global_indices: dict[str, list[int]] = {"": list(range(num_docs))}

    for g_idx, row in enumerate(rows):
        kb_str = str(row["kb_name"])
        scopes_global_indices.setdefault(kb_str, []).append(g_idx)
        parsed_tokens.append(row["tokens"])

        kb_b = kb_str.encode("utf-8")
        dt_b = str(row["doc_title"]).encode("utf-8")
        fp_b = str(row["file_path"]).encode("utf-8")
        sp_b = str(row["section_path"]).encode("utf-8")
        ct_b = str(row["content"]).encode("utf-8")

        poff = len(buf)
        buf.extend(PLEN_STRUCT.pack(len(kb_b), len(dt_b), len(fp_b), len(sp_b), len(ct_b)))
        buf.extend(kb_b)
        buf.extend(dt_b)
        buf.extend(fp_b)
        buf.extend(sp_b)
        buf.extend(ct_b)
        doc_dir_entries.append((int(row["id"]), int(row["vec_idx"]), poff, len(buf) - poff))

    _align_buffer(buf, 8)
    doc_table_offset = len(buf)
    for chunk_id, vec_idx, poff, plen in doc_dir_entries:
        buf.extend(DOC_STRUCT.pack(chunk_id, vec_idx, poff, plen, 0))

    # 2. 按 Scope 构建：Local->Global 映射 + SoA Impact-Ordered BM25+ 倒排 + IVF-Flat 向量分区
    scope_records: list[tuple[int, int, int, int, int, int, int, int, int, int, int, int]] = []
    empty_slot = b"\x00" * SLOT_STRUCT.size

    for scope_name, g_indices in scopes_global_indices.items():
        n_scope = len(g_indices)
        is_contig = (
            1
            if (
                n_scope > 0
                and g_indices[-1] - g_indices[0] + 1 == n_scope
                and all(g_indices[j] == g_indices[0] + j for j in range(n_scope))
            )
            else 0
        )
        vec_start = g_indices[0] if is_contig else 0

        _align_buffer(buf, 4)
        idx_arr_off = len(buf)
        if not is_contig and n_scope > 0:
            buf.extend(np.asarray(g_indices, dtype=np.uint32).tobytes())

        # 2a. BM25+ SoA 倒排构建（在该 Scope 内精确计算 avgdl 与 idf）
        doc_lens = [len(parsed_tokens[g]) for g in g_indices]
        avgdl = (sum(doc_lens) / n_scope) if n_scope > 0 else 1.0
        if avgdl <= 0.0:
            avgdl = 1.0

        postings_map: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for local_idx, (g_idx, dl) in enumerate(zip(g_indices, doc_lens)):
            tokens = parsed_tokens[g_idx]
            if not tokens:
                continue
            tf_map = Counter(tokens)
            denom_base = BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / avgdl))
            for term, tf in tf_map.items():
                tf_norm = (tf * (BM25_K1 + 1.0)) / (denom_base + tf)
                postings_map[term].append((local_idx, tf_norm))

        n_terms = len(postings_map)
        ht_size = 8
        while ht_size < n_terms * 2:
            ht_size <<= 1
        ht_mask = ht_size - 1
        slots: list[tuple[int, int, int, int, int] | None] = [None] * ht_size

        for term, plist in postings_map.items():
            df = len(plist)
            idf = math.log((n_scope + 1) / df)
            # 按 impact 降序排列（同分按 local_idx 升序），天然支持 MaxScore 上界与有序遍历
            imp_list = [(lidx, idf * tf_norm) for lidx, tf_norm in plist]
            imp_list.sort(key=lambda item: (-item[1], item[0]))

            term_bytes = term.encode("utf-8")
            term_off = len(buf)
            buf.extend(term_bytes)
            _align_buffer(buf, 4)

            posting_off = len(buf)
            doc_arr = np.fromiter((item[0] for item in imp_list), dtype=np.uint32, count=df)
            imp_arr = np.fromiter((item[1] for item in imp_list), dtype=np.float32, count=df)
            buf.extend(doc_arr.tobytes())
            buf.extend(imp_arr.tobytes())

            h = _hash64(term_bytes)
            slot = h & ht_mask
            while slots[slot] is not None:
                slot = (slot + 1) & ht_mask
            slots[slot] = (h, term_off, posting_off, len(term_bytes), df)

        _align_buffer(buf, 8)
        ht_off = len(buf)
        for slot_item in slots:
            if slot_item is None:
                buf.extend(empty_slot)
            else:
                buf.extend(SLOT_STRUCT.pack(*slot_item))

        # 2b. IVF-Flat 向量聚类区
        ivf_c = 0
        ivf_meta_off = 0
        ivf_data_off = 0
        if has_vectors and vecs_f32 is not None and n_scope > 0:
            sub_vecs = vecs_f32[g_indices]
            centroids, sorted_vecs, ivf_order, ivf_offsets = _build_ivf_clusters(sub_vecs)
            ivf_c = int(centroids.shape[0])

            _align_buffer(buf, 64)
            ivf_data_off = len(buf)
            cluster_byte_offsets = [0]
            for c in range(ivf_c):
                s0 = int(ivf_offsets[c])
                s1 = int(ivf_offsets[c + 1])
                if s1 > s0:
                    buf.extend(ivf_order[s0:s1].tobytes())
                    buf.extend(sorted_vecs[s0:s1].tobytes())
                cluster_byte_offsets.append(len(buf) - ivf_data_off)

            _align_buffer(buf, 64)
            ivf_meta_off = len(buf)
            buf.extend(centroids.tobytes())
            buf.extend(np.asarray(cluster_byte_offsets, dtype=np.uint64).tobytes())

        sname_b = scope_name.encode("utf-8")
        sname_off = len(buf)
        buf.extend(sname_b)
        scope_records.append(
            (
                _hash64(sname_b),
                sname_off,
                len(sname_b),
                n_scope,
                is_contig,
                vec_start,
                idx_arr_off,
                ht_off,
                ht_mask,
                ivf_c,
                ivf_meta_off,
                ivf_data_off,
            )
        )

    _align_buffer(buf, 8)
    scope_table_offset = len(buf)
    for rec in scope_records:
        buf.extend(SCOPE_STRUCT.pack(*rec))

    # 3. 回填 64B Header
    HDR_STRUCT.pack_into(
        buf,
        0,
        MAGIC,
        FORMAT_VERSION,
        int(schema_version),
        num_docs,
        vec_dim,
        len(scope_records),
        1 if has_vectors else 0,
        int(index_version),
        doc_table_offset,
        scope_table_offset,
    )

    tmp_path = (
        target_path.parent
        / f".{target_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        with open(tmp_path, "wb") as fp:
            fp.write(buf)
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return {
        "num_docs": num_docs,
        "vec_dim": vec_dim,
        "num_scopes": len(scope_records),
        "has_vectors": has_vectors,
        "size_bytes": len(buf),
    }


def _lookup_posting_slices(
    fd: int,
    ht_off: int,
    ht_mask: int,
    q_tf: Counter[str],
    *,
    need_max_imp: bool = True,
) -> list[tuple[float, int, int, int]]:
    """通过开放寻址哈希表 O(1) 定位各查询词的倒排表偏移，返回 (max_contrib, qcnt, poff, df)。"""
    hits: list[tuple[float, int, int, int]] = []
    for term, qcnt in q_tf.items():
        tb = term.encode("utf-8")
        th = _hash64(tb)
        tlen_target = len(tb)
        slot = th & ht_mask
        while True:
            slot_bytes = _pread_exact(fd, SLOT_STRUCT.size, ht_off + slot * SLOT_STRUCT.size)
            sh, toff, poff, tlen, df = SLOT_STRUCT.unpack_from(slot_bytes, 0)
            if sh == 0:
                break
            if sh == th and tlen == tlen_target and _pread_exact(fd, tlen, toff) == tb:
                if need_max_imp:
                    # SoA 布局中首个 float32 impact 位于 doc_ids[df] 之后，即 poff + df * 4
                    max_imp = struct.unpack("<f", _pread_exact(fd, 4, poff + df * 4))[0]
                    hits.append((qcnt * max_imp, qcnt, poff, df))
                else:
                    hits.append((0.0, qcnt, poff, df))
                break
            slot = (slot + 1) & ht_mask
    return hits


def _bm25_topk_dense_soa(
    fd: int,
    n_scope: int,
    term_slices: list[tuple[float, int, int, int]],
    k_needed: int,
) -> list[int]:
    """稠密 SoA 向量化打分 + O(M) argpartition 局部选择，仅返回胜出局部文档下标列表。"""
    scores = np.zeros(n_scope, dtype=np.float32)
    for _max_c, qcnt, poff, df in term_slices:
        raw_p = _pread_exact(fd, df * 8, poff)
        d_ids = np.frombuffer(raw_p, dtype=np.uint32, count=df, offset=0)
        imps = np.frombuffer(raw_p, dtype=np.float32, count=df, offset=df * 4)
        if qcnt == 1:
            scores[d_ids] += imps
        else:
            scores[d_ids] += np.float32(qcnt) * imps

    nz_idx = np.flatnonzero(scores)
    n_pos = int(nz_idx.shape[0])
    if n_pos == 0:
        return []
    nz_scores = scores[nz_idx]
    k = min(k_needed, n_pos)
    if k < n_pos:
        part = np.argpartition(-nz_scores, k - 1)[:k]
        sub_scores = nz_scores[part]
        sub_ids = nz_idx[part]
        order = np.lexsort((sub_ids, -sub_scores))
        return sub_ids[order].tolist()

    order = np.lexsort((nz_idx, -nz_scores))
    return nz_idx[order].tolist()


def _bm25_topk_maxscore(
    fd: int,
    term_slices: list[tuple[float, int, int, int]],
    k_needed: int,
) -> list[int]:
    """Impact-Ordered MaxScore 上界剪枝算法（不分配 O(N) 数组，适合超大语料）。"""
    ordered_terms = sorted(term_slices, key=lambda item: item[0], reverse=True)
    n_terms = len(ordered_terms)
    suffix_max = [0.0] * (n_terms + 1)
    for i in range(n_terms - 1, -1, -1):
        suffix_max[i] = suffix_max[i + 1] + ordered_terms[i][0]

    scores: dict[int, float] = {}
    for ti, (_max_c, qcnt, poff, df) in enumerate(ordered_terms):
        rem = suffix_max[ti + 1]
        raw_p = _pread_exact(fd, df * 8, poff)
        d_ids = np.frombuffer(raw_p, dtype=np.uint32, count=df, offset=0)
        imps = np.frombuffer(raw_p, dtype=np.float32, count=df, offset=df * 4)
        if len(scores) >= k_needed:
            threshold = heapq.nlargest(k_needed, scores.values())[-1]
            # 因 impacts 已按降序排列，一旦 contrib + rem <= threshold，后续新文档均不可能进入 Top-K
            for d_raw, imp_raw in zip(d_ids.tolist(), imps.tolist()):
                contrib = qcnt * imp_raw
                prev = scores.get(d_raw)
                if prev is not None:
                    scores[d_raw] = prev + contrib
                elif contrib + rem > threshold:
                    scores[d_raw] = contrib
        else:
            for d_raw, imp_raw in zip(d_ids.tolist(), imps.tolist()):
                scores[d_raw] = scores.get(d_raw, 0.0) + qcnt * imp_raw

    if not scores:
        return []
    top_items = heapq.nlargest(
        min(k_needed, len(scores)),
        scores.items(),
        key=lambda item: (item[1], -item[0]),
    )
    return [int(doc_id) for doc_id, _sc in top_items]


def _ivf_topk_search(
    fd: int,
    *,
    n_scope: int,
    vec_dim: int,
    ivf_c: int,
    ivf_meta_off: int,
    ivf_data_off: int,
    q_vec: np.ndarray,
    k_needed: int,
) -> list[int]:
    """在 IVF-Flat 聚类索引上通过 `os.pread` 探测 Top-nprobe 簇并返回局部下标列表。"""
    if ivf_c <= 0 or n_scope <= 0:
        return []

    row_stride = 4 + vec_dim * 4
    meta_len = ivf_c * vec_dim * 4 + (ivf_c + 1) * 8
    meta_bytes = _pread_exact(fd, meta_len, ivf_meta_off)
    centroids = np.frombuffer(
        meta_bytes, dtype=np.float32, count=ivf_c * vec_dim, offset=0
    ).reshape(ivf_c, vec_dim)
    byte_offsets = np.frombuffer(
        meta_bytes, dtype=np.uint64, count=ivf_c + 1, offset=ivf_c * vec_dim * 4
    )

    if ivf_c == 1:
        probe_clusters = [0]
    else:
        nprobe = min(ivf_c, max(6, (ivf_c + 3) // 4))
        c_sims = centroids @ q_vec
        if nprobe < ivf_c:
            probe_clusters = np.argpartition(-c_sims, nprobe - 1)[:nprobe].tolist()
        else:
            probe_clusters = list(range(ivf_c))

    sim_parts: list[np.ndarray] = []
    id_parts: list[np.ndarray] = []
    for c_idx in probe_clusters:
        b0 = int(byte_offsets[c_idx])
        b1 = int(byte_offsets[c_idx + 1])
        blen = b1 - b0
        if blen <= 0:
            continue
        cnt = blen // row_stride
        if cnt <= 0:
            continue
        cluster_bytes = _pread_exact(fd, blen, ivf_data_off + b0)
        ids = np.frombuffer(cluster_bytes, dtype=np.uint32, count=cnt, offset=0)
        vecs = np.frombuffer(
            cluster_bytes, dtype=np.float32, count=cnt * vec_dim, offset=cnt * 4
        ).reshape(cnt, vec_dim)
        sim_parts.append(vecs @ q_vec)
        id_parts.append(ids)

    if not sim_parts:
        return []

    all_sims = np.concatenate(sim_parts) if len(sim_parts) > 1 else sim_parts[0]
    all_ids = np.concatenate(id_parts) if len(id_parts) > 1 else id_parts[0]
    total_cands = int(all_sims.shape[0])
    k = min(k_needed, total_cands)
    if k <= 0:
        return []
    if k < total_cands:
        part = np.argpartition(-all_sims, k - 1)[:k]
        sub_sims = all_sims[part]
        sub_ids = all_ids[part]
        order = np.lexsort((sub_ids, -sub_sims))
        return [int(sub_ids[i]) for i in order]

    order = np.lexsort((all_ids, -all_sims))
    return [int(all_ids[i]) for i in order]


def search_binary_index(
    path: Path,
    *,
    query: str,
    kb_name: str | None = None,
    top_k: int = 5,
    requested_mode: str = "hybrid",
    rrf_k: int = 60,
    embed_query_fn: Callable[[str], np.ndarray] | None = None,
    expected_schema_version: int | None = None,
    sparse_threshold: int = DEFAULT_SPARSE_THRESHOLD,
) -> dict[str, Any] | None:
    """无状态零缓存检索二进制倒排 + IVF-Flat 索引。

    若索引文件不存在、损坏或 schema_version 不匹配返回 None，由调用方触发索引重建。
    """
    clean_query = (query or "").strip()
    normalized_kb = _normalize_scope_name(kb_name)
    if not clean_query:
        return {
            "retrieval_mode": requested_mode,
            "requested_mode": requested_mode,
            "query": query,
            "kb_name": kb_name or "全部",
            "total_candidates": 0,
            "hits": [],
        }

    if not path.exists() or not path.is_file():
        return None

    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return None

    try:
        try:
            hdr_bytes = _pread_exact(fd, HEADER_SIZE, 0)
            (
                magic,
                fmt_ver,
                schema_ver,
                num_docs,
                vec_dim,
                num_scopes,
                has_vec,
                _index_ver,
                doc_table_off,
                scope_table_off,
            ) = HDR_STRUCT.unpack_from(hdr_bytes, 0)
        except (EOFError, OSError, struct.error):
            return None

        if magic != MAGIC or fmt_ver != FORMAT_VERSION:
            return None
        if expected_schema_version is not None and schema_ver != expected_schema_version:
            return None

        if num_docs == 0 or num_scopes == 0:
            return {
                "retrieval_mode": requested_mode,
                "requested_mode": requested_mode,
                "query": clean_query,
                "kb_name": normalized_kb or "全部",
                "total_candidates": 0,
                "hits": [],
            }

        # 定位目标 Scope 元数据
        scope_bytes = _pread_exact(fd, num_scopes * SCOPE_STRUCT.size, scope_table_off)
        target_b = normalized_kb.encode("utf-8")
        target_h = _hash64(target_b)
        target_len = len(target_b)
        found_scope: tuple[int, ...] | None = None
        for i in range(num_scopes):
            rec = SCOPE_STRUCT.unpack_from(scope_bytes, i * SCOPE_STRUCT.size)
            if rec[0] == target_h and rec[2] == target_len:
                if _pread_exact(fd, rec[2], rec[1]) == target_b:
                    found_scope = rec
                    break

        if found_scope is None:
            return {
                "retrieval_mode": requested_mode,
                "requested_mode": requested_mode,
                "query": clean_query,
                "kb_name": normalized_kb or "全部",
                "total_candidates": 0,
                "hits": [],
            }

        (
            _shash,
            _soff,
            _slen,
            n_scope,
            is_contig,
            vec_start,
            idx_arr_off,
            ht_off,
            ht_mask,
            ivf_c,
            ivf_meta_off,
            ivf_data_off,
        ) = found_scope

        if n_scope == 0:
            return {
                "retrieval_mode": requested_mode,
                "requested_mode": requested_mode,
                "query": clean_query,
                "kb_name": normalized_kb or "全部",
                "total_candidates": 0,
                "hits": [],
            }

        limit = max(1, min(int(top_k), 20))
        effective_limit = min(limit, n_scope)
        cand_pool_k = (
            effective_limit
            if requested_mode != "hybrid"
            else min(n_scope, max(64, effective_limit * 8))
        )

        # 1. BM25+ 稀疏检索
        bm25_ranks: dict[int, int] = {}
        if requested_mode in {"hybrid", "bm25_only"}:
            query_tokens = tokenize_for_bm25(clean_query)
            if query_tokens:
                q_tf = Counter(query_tokens)
                use_sparse = n_scope > sparse_threshold
                term_slices = _lookup_posting_slices(
                    fd, ht_off, ht_mask, q_tf, need_max_imp=use_sparse
                )
                if term_slices:
                    if not use_sparse:
                        bm25_top = _bm25_topk_dense_soa(
                            fd, n_scope, term_slices, cand_pool_k
                        )
                    else:
                        bm25_top = _bm25_topk_maxscore(fd, term_slices, cand_pool_k)
                    for rank, lidx in enumerate(bm25_top, start=1):
                        bm25_ranks[lidx] = rank

        # 2. IVF-Flat 向量检索
        vector_ranks: dict[int, int] = {}
        vector_ready = False
        if (
            requested_mode in {"hybrid", "vector_only"}
            and bool(has_vec)
            and ivf_c > 0
            and embed_query_fn is not None
        ):
            try:
                q_vec = np.asarray(embed_query_fn(clean_query), dtype=np.float32).reshape(-1)
                if q_vec.shape[0] == vec_dim:
                    vec_top = _ivf_topk_search(
                        fd,
                        n_scope=n_scope,
                        vec_dim=vec_dim,
                        ivf_c=ivf_c,
                        ivf_meta_off=ivf_meta_off,
                        ivf_data_off=ivf_data_off,
                        q_vec=q_vec,
                        k_needed=cand_pool_k,
                    )
                    for rank, lidx in enumerate(vec_top, start=1):
                        vector_ranks[lidx] = rank
                    vector_ready = True
            except Exception as exc:
                print(f"[LocalRAG] Query 向量检索失败: {exc}")

        if requested_mode == "bm25_only":
            effective_mode = "bm25_only"
        elif requested_mode == "vector_only":
            effective_mode = "vector_only" if vector_ready else "vector_unavailable"
        else:
            effective_mode = "hybrid" if vector_ready else "bm25_only"

        # 3. 局部 Top-C RRF 融合（O(C) 候选集合）
        if effective_mode == "bm25_only":
            winners = [
                (lidx, 1.0 / (rrf_k + rank))
                for lidx, rank in sorted(bm25_ranks.items(), key=lambda kv: kv[1])[
                    :effective_limit
                ]
            ]
        elif effective_mode == "vector_only":
            winners = [
                (lidx, 1.0 / (rrf_k + rank))
                for lidx, rank in sorted(vector_ranks.items(), key=lambda kv: kv[1])[
                    :effective_limit
                ]
            ]
        elif effective_mode == "vector_unavailable":
            winners = []
        else:
            cand_docs = set(bm25_ranks.keys()) | set(vector_ranks.keys())
            scored: list[tuple[float, int, int]] = []
            for lidx in cand_docs:
                score = 0.0
                rb = bm25_ranks.get(lidx)
                rv = vector_ranks.get(lidx)
                if rb is not None:
                    score += 1.0 / (rrf_k + rb)
                if rv is not None:
                    score += 1.0 / (rrf_k + rv)
                if score > 0.0:
                    scored.append((score, -lidx, lidx))
            top_scored = heapq.nlargest(effective_limit, scored)
            winners = [(lidx, sc) for sc, _, lidx in top_scored]

        # 4. 延迟回表：仅对最终 top_k 胜出文档读取 UTF-8 正文与元数据
        hits: list[SearchHit] = []
        for lidx, score in winners:
            if is_contig:
                gidx = vec_start + lidx
            else:
                gidx = struct.unpack(
                    "<I", _pread_exact(fd, 4, idx_arr_off + lidx * 4)
                )[0]
            doc_entry = _pread_exact(
                fd, DOC_STRUCT.size, doc_table_off + gidx * DOC_STRUCT.size
            )
            chunk_id, _vidx, poff, plen, _ = DOC_STRUCT.unpack_from(doc_entry, 0)
            pbytes = _pread_exact(fd, plen, poff)
            l1, l2, l3, l4, l5 = PLEN_STRUCT.unpack_from(pbytes, 0)
            pos = PLEN_STRUCT.size
            kb_s = pbytes[pos : pos + l1].decode("utf-8")
            pos += l1
            dt_s = pbytes[pos : pos + l2].decode("utf-8")
            pos += l2
            fp_s = pbytes[pos : pos + l3].decode("utf-8")
            pos += l3
            sp_s = pbytes[pos : pos + l4].decode("utf-8")
            pos += l4
            ct_s = pbytes[pos : pos + l5].decode("utf-8")
            hits.append(
                SearchHit(
                    chunk_id=int(chunk_id),
                    kb_name=kb_s,
                    doc_title=dt_s,
                    file_path=fp_s,
                    section_path=sp_s,
                    content=ct_s,
                    rrf_score=round(score, 6),
                    bm25_rank=bm25_ranks.get(lidx),
                    vector_rank=vector_ranks.get(lidx),
                )
            )

        return {
            "retrieval_mode": effective_mode,
            "requested_mode": requested_mode,
            "query": clean_query,
            "kb_name": normalized_kb or "全部",
            "total_candidates": n_scope,
            "hits": hits,
        }
    finally:
        os.close(fd)
