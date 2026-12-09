"""本地混合 RAG 检索层消融评测脚本（hybrid vs bm25_only vs vector_only）。

在当前真实知识库索引（app/kb_index）上，针对字面精准术语查询、口语化语义改写查询与跨专题查询
量化对比三种模式的 Recall@1、Recall@3、Recall@5、MRR@5、NDCG@5 与平均延迟。
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.rag.config import get_rag_config
from app.rag.store import LocalHybridKnowledgeBase

RAG_ABLATION_QUERIES: list[dict[str, Any]] = [
    # --- 1. 精准术语 / 题号 / 专有名词类（BM25 优势） ---
    {
        "id": "Q-LEX-01",
        "type": "lexical",
        "kb_name": "AI与Agent",
        "query": "Q0001 固定 Workflow 模型自主决策",
        "expected_file_substrings": ["01_Agent与LLM基础_高频核心回答.md"],
    },
    {
        "id": "Q-LEX-02",
        "type": "lexical",
        "kb_name": "AI与Agent",
        "query": "Prompt Cache 静态前缀 缓存命中率",
        "expected_file_substrings": ["提示词与上下文工程", "01_Agent与LLM基础_高频核心回答.md"],
    },
    {
        "id": "Q-LEX-03",
        "type": "lexical",
        "kb_name": "AI与Agent",
        "query": "Tool Routing 两级工具召回 MCP A2A",
        "expected_file_substrings": ["LLM工具调用面试题.md"],
    },
    {
        "id": "Q-LEX-04",
        "type": "lexical",
        "kb_name": "后端与计算机基础",
        "query": "InnoDB Undo Log ReadView MVCC 可重复读",
        "expected_file_substrings": ["事务面试题.md", "mysql知识体系.md"],
    },
    {
        "id": "Q-LEX-05",
        "type": "lexical",
        "kb_name": "后端与计算机基础",
        "query": "间隙锁 临键锁 Next-Key Lock 幻读",
        "expected_file_substrings": ["锁.md"],
    },
    {
        "id": "Q-LEX-06",
        "type": "lexical",
        "kb_name": "后端与计算机基础",
        "query": "Go hchan 环形队列 Slice 扩容 Map 桶",
        "expected_file_substrings": ["Go核心数据结构_Slice_Map_Channel总结.md", "GO基础.md"],
    },
    # --- 2. 语义改写 / 口语化 / 跨词表达类（向量检索优势） ---
    {
        "id": "Q-SEM-01",
        "type": "semantic",
        "kb_name": "AI与Agent",
        "query": "怎么摆放对话里不变的设定和变化的时间信息才能让大模型少花钱跑更快",
        "expected_file_substrings": ["提示词与上下文工程", "01_Agent与LLM基础_高频核心回答.md"],
    },
    {
        "id": "Q-SEM-02",
        "type": "semantic",
        "kb_name": "AI与Agent",
        "query": "文章切得太碎或者太大段对找资料有什么坏处，怎么把关键词找和意思相近结合起来",
        "expected_file_substrings": ["04_RAG_高频核心回答.md", "RAG面试题.md"],
    },
    {
        "id": "Q-SEM-03",
        "type": "semantic",
        "kb_name": "AI与Agent",
        "query": "聊得太长窗口装不下的时候怎么精简历史记录又不丢关键结论",
        "expected_file_substrings": ["03_提示词工程_高频核心回答.md", "提示词与上下文工程"],
    },
    {
        "id": "Q-SEM-04",
        "type": "semantic",
        "kb_name": "AI与Agent",
        "query": "多个智能体分工合作时怎么避免死循环、控制步数花销和相互传话",
        "expected_file_substrings": ["02_Agent架构_高频核心回答.md"],
    },
    {
        "id": "Q-SEM-05",
        "type": "semantic",
        "kb_name": "后端与计算机基础",
        "query": "大量请求同时查不到缓存直接把数据库打挂了，怎么用过滤和加锁扛住",
        "expected_file_substrings": ["Redis33道面试题.md", "reids高频.md"],
    },
    {
        "id": "Q-SEM-06",
        "type": "semantic",
        "kb_name": "后端与计算机基础",
        "query": "为什么数据库里写完数据断电也不会丢，内存里的脏页怎么和磁盘同步",
        "expected_file_substrings": ["架构、日志、内存.md", "mysql知识体系.md"],
    },
    {
        "id": "Q-SEM-07",
        "type": "semantic",
        "kb_name": "后端与计算机基础",
        "query": "在浏览器地址栏敲完回车到页面画出来中间经历了哪些网络解析和握手步骤",
        "expected_file_substrings": ["2.键入网址到网页显示期间发生了什么.md", "计算机网络_网页标准回答原文.md"],
    },
    # --- 3. 跨库混合类（全部知识库） ---
    {
        "id": "Q-MIX-01",
        "type": "mixed",
        "kb_name": "全部",
        "query": "消息队列如何保证消息不丢失、不重复消费以及顺序性",
        "expected_file_substrings": ["消息队列知识体系.md"],
    },
    {
        "id": "Q-MIX-02",
        "type": "mixed",
        "kb_name": "全部",
        "query": "操作系统里进程线程协程切换开销与内存隔离区别",
        "expected_file_substrings": ["操作系统_网页标准回答原文.md"],
    },
]


def _is_relevant(file_path: str, expected_substrings: list[str]) -> bool:
    return any(sub in file_path for sub in expected_substrings)


def evaluate_rag_mode(
    kb: LocalHybridKnowledgeBase,
    mode: str,
    top_k: int = 5,
) -> dict[str, Any]:
    r1_hits = 0
    r3_hits = 0
    r5_hits = 0
    mrr_sum = 0.0
    ndcg_sum = 0.0
    latencies: list[float] = []
    by_type: dict[str, list[dict[str, float]]] = {}
    details: list[dict[str, Any]] = []

    for item in RAG_ABLATION_QUERIES:
        t0 = time.perf_counter()
        res = kb.search(
            item["query"],
            kb_name=item["kb_name"],
            top_k=top_k,
            retrieval_mode=mode,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)

        hits = res.get("hits") or []
        rel_flags = [
            1 if _is_relevant(h.file_path, item["expected_file_substrings"]) else 0
            for h in hits
        ]

        hit1 = 1 if (rel_flags[:1] and any(rel_flags[:1])) else 0
        hit3 = 1 if any(rel_flags[:3]) else 0
        hit5 = 1 if any(rel_flags[:5]) else 0
        r1_hits += hit1
        r3_hits += hit3
        r5_hits += hit5

        first_rank = next((i + 1 for i, rel in enumerate(rel_flags) if rel), None)
        rr = (1.0 / first_rank) if first_rank else 0.0
        mrr_sum += rr

        dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(rel_flags[:top_k]))
        ideal_rels = sorted(rel_flags[:top_k], reverse=True)
        idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal_rels))
        # 若结果里全 0 则 ndcg=0；若至少命中 1 条按理想排序（至少 1 个相关在前）归一化
        ndcg = (dcg / idcg) if idcg > 0 else 0.0
        ndcg_sum += ndcg

        qtype = item["type"]
        by_type.setdefault(qtype, []).append({"r1": hit1, "r5": hit5, "mrr": rr})
        details.append(
            {
                "id": item["id"],
                "type": qtype,
                "effective_mode": res.get("retrieval_mode"),
                "first_rank": first_rank,
                "top1_file": hits[0].file_path if hits else None,
                "latency_ms": round(elapsed_ms, 1),
            }
        )

    n = len(RAG_ABLATION_QUERIES)
    type_summary = {
        qtype: {
            "count": len(rows),
            "recall_at_1": round(sum(r["r1"] for r in rows) / len(rows), 4),
            "recall_at_5": round(sum(r["r5"] for r in rows) / len(rows), 4),
            "mrr_at_5": round(sum(r["mrr"] for r in rows) / len(rows), 4),
        }
        for qtype, rows in by_type.items()
    }
    return {
        "mode": mode,
        "query_count": n,
        "recall_at_1": round(r1_hits / n, 4),
        "recall_at_3": round(r3_hits / n, 4),
        "recall_at_5": round(r5_hits / n, 4),
        "mrr_at_5": round(mrr_sum / n, 4),
        "ndcg_at_5": round(ndcg_sum / n, 4),
        "avg_latency_ms": round(sum(latencies) / n, 1),
        "by_query_type": type_summary,
        "details": details,
    }


def main() -> None:
    kb = LocalHybridKnowledgeBase(get_rag_config())
    out_dir = REPO_ROOT / "evals" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for mode in ("bm25_only", "vector_only", "hybrid"):
        print(f"[RAGAblation] Evaluating mode={mode} ...")
        results[mode] = evaluate_rag_mode(kb, mode, top_k=5)
        r = results[mode]
        print(
            f"  R@1={r['recall_at_1']:.3f} R@3={r['recall_at_3']:.3f} "
            f"R@5={r['recall_at_5']:.3f} MRR@5={r['mrr_at_5']:.3f} "
            f"NDCG@5={r['ndcg_at_5']:.3f} latency={r['avg_latency_ms']}ms"
        )

    out_path = out_dir / "rag_ablation_report.json"
    out_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[RAGAblation] 报告已保存: {out_path}")


if __name__ == "__main__":
    main()
