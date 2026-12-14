"""版本对比实验（P0-a）：同一测试集 × 两套检索配置，产出可对比的指标表

为什么这是评测的核心价值：
  单次跑分只能回答"这版几分"，版本对比才能回答"我这次的改动到底有没有用"。
  RAGAS 的 Dataset + experiment 就是为这件事设计的：测试集与代码版本绑定，结果落盘后可回溯。

实现上遵循 ragas 官方用法（与 quickstart 的 evals.py 一致）：
  Dataset(name, backend="local/csv") 存测试集 -> @experiment() 装饰行函数 -> arun(dataset) 自动并行并落盘
  与官方示例的差别：一行里跑的是完整分层指标（检索 2 + 生成 2 + 规则 1），而不是单一 pass/fail。

对照维度选 top-k 的理由：它只影响检索层，能干净地演示"检索错"与"模型编"的区别。
"""

import asyncio
import time
from typing import Any, Dict, List, Optional

from ragas import Dataset, experiment

from diagnosis import (
    build_sample_detail_table,
    diagnose_ab_comparison,
    format_ab_diagnosis,
)
from metrics_custom import KeyPointCoverageMetric
from metrics_layer import evaluate_layers
from rag import doc_label

RULE_METRIC = KeyPointCoverageMetric()

# 对比配置：A 只看最相关的 1 篇，B 看 3 篇（默认）
CONFIGS: List[Dict[str, Any]] = [
    {"id": "A", "label": "A · top-k=1", "top_k": 1},
    {"id": "B", "label": "B · top-k=3", "top_k": 3},
]

# 指标展示顺序与中文名（键名与 evaluate_layers / 规则指标输出保持一致）
COLUMNS = [
    ("context_precision", "上下文精确度 Context Precision", "retrieval"),
    ("context_recall", "上下文召回率 Context Recall", "retrieval"),
    ("faithfulness", "忠实度 Faithfulness", "generation"),
    ("answer_relevancy", "答案相关性 Answer Relevancy", "generation"),
    ("keypoint_coverage", "要点覆盖率（规则指标）", "rule"),
]


async def _run_one(rag_client, llm, row: Dict[str, Any], top_k: int) -> Dict[str, Any]:
    """单行实验：检索 -> 生成 -> 分层指标 + 规则指标，扁平化成一列一值"""
    question = row["question"]
    notes = row.get("grading_notes", "")
    reference = row.get("reference", "") or ""

    docs = rag_client.retrieve_documents(question, top_k=top_k)
    result = rag_client.query(question, top_k=top_k)
    answer = result.get("answer", "")
    contexts = [d["content"] for d in docs]

    layers = await evaluate_layers(
        llm=llm, question=question, answer=answer, contexts=contexts, reference=reference
    )

    doc_ids = [d["document_id"] for d in docs]
    doc_labels = [doc_label(i) for i in doc_ids]

    flat: Dict[str, Any] = {
        "question": question,
        "top_k": top_k,
        "n_contexts": len(contexts),
        "retrieved_doc_ids": ",".join(str(i) for i in doc_ids),
        "retrieved_doc_labels": "、".join(doc_labels) if doc_labels else "",
        "answer": answer,
        "grading_notes": notes,
    }
    for layer in ("retrieval", "generation"):
        for key, item in layers[layer].items():
            flat[key] = item.get("value")
    # 注意：ragas 的新指标基类禁止在 async 上下文中调用同步 score()，必须用 ascore()
    rule = await RULE_METRIC.ascore(response=answer, grading_notes=notes)
    flat["keypoint_coverage"] = float(rule.value)
    return flat


def _build_dataset(name: str, samples: List[tuple]) -> Dataset:
    """把测试样本写进 ragas Dataset（local/csv 后端），这就是「测试集即数据」"""
    dataset = Dataset(name=name, backend="local/csv", root_dir="evals")
    for question, notes, reference, *_ in samples:
        dataset.append(
            {"question": question, "grading_notes": notes, "reference": reference}
        )
    dataset.save()
    return dataset


def _make_runner(cfg: Dict[str, Any], rag_client, llm):
    """为一个配置生成实验函数（ragas 的 @experiment 装饰器包一层）"""

    @experiment(name_prefix=f"ab-{cfg['id']}")
    async def runner(row):
        return await _run_one(rag_client, llm, row, cfg["top_k"])

    return runner


def _mean(values: List[Optional[float]]) -> Optional[float]:
    nums = [v for v in values if isinstance(v, (int, float))]
    if not nums:
        return None
    return sum(nums) / len(nums)


def build_table(results: Dict[str, List[Dict[str, Any]]], configs: List[Dict[str, Any]]) -> str:
    """把两个配置的平均分渲染成 Markdown 对比表"""
    if len(configs) < 2:
        return "（至少需要两个配置才能对比）"

    a, b = configs[0], configs[1]
    rows_a, rows_b = results.get(a["id"], []), results.get(b["id"], [])
    n = min(len(rows_a), len(rows_b))

    lines = [
        "#### 📊 第一层：整体均值对比表（先看大盘涨跌方向）",
        "",
        f"对比样本：{n} 条　·　每格为该配置下所有样本的平均分（0~1，越高越好）",
        "",
        f"| 指标 | {a['label']} | {b['label']} | 差值（{b['id']}−{a['id']}） |",
        "|---|---|---|---|",
    ]

    # 先给一行"检索文档数"：不参与评分，但能解释为什么某些指标没有变化
    na = _mean([r.get("n_contexts") for r in rows_a])
    nb = _mean([r.get("n_contexts") for r in rows_b])
    if na is not None and nb is not None:
        d = nb - na
        if d > 0.02:
            tag = f"▲ +{d:.1f} 篇"
        elif d < -0.02:
            tag = f"▼ {d:.1f} 篇"
        else:
            tag = "＝ 持平"
        lines.append(f"| 平均检索文档数（参考值，非评分） | {na:.1f} | {nb:.1f} | {tag} |")

    for key, label, _layer in COLUMNS:
        va = _mean([r.get(key) for r in rows_a])
        vb = _mean([r.get(key) for r in rows_b])
        if va is None or vb is None:
            lines.append(f"| {label} | {_fmt(va)} | {_fmt(vb)} | — |")
            continue
        delta = vb - va
        lines.append(f"| {label} | {va:.2f} | {vb:.2f} | {_arrow(delta)} |")

    lines.append("")
    detail_md = build_sample_detail_table(results, configs)
    if detail_md:
        lines.append(detail_md)
        lines.append("")

    ab_diag = diagnose_ab_comparison(results, configs)
    lines.append(format_ab_diagnosis(ab_diag))
    return "\n".join(lines)


def _arrow(delta: float, unit: str = "+", decimals: int = 2) -> str:
    """差值渲染：▲ 提升 / ▼ 下降 / ＝ 持平（阈值 0.02，避免 LLM 抖动被当成改善）"""
    if delta > 0.02:
        return f"▲ {unit}{delta:.{decimals}f}"
    if delta < -0.02:
        return f"▼ {delta:.{decimals}f}"
    return "＝ 持平"


def _fmt(value: Optional[float]) -> str:
    return "—" if value is None else f"{value:.2f}"


async def run_ab_comparison(
    llm,
    rag_client,
    samples: List[tuple],
    configs: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """跑 A/B 对比，返回 {table_md, results, paths, elapsed}"""
    configs = configs or CONFIGS
    t0 = time.time()
    results: Dict[str, List[Dict[str, Any]]] = {}
    paths: List[str] = []

    order_index = {q: idx for idx, (q, *_) in enumerate(samples)}
    for cfg in configs:
        dataset = _build_dataset(f"ab_testset_{cfg['id']}", samples)
        runner = _make_runner(cfg, rag_client, llm)
        experiment_view = await runner.arun(dataset, name=f"ab-{cfg['id']}")
        raw_rows = [dict(row) for row in experiment_view]
        raw_rows.sort(key=lambda r: order_index.get(r.get("question", ""), 999))
        results[cfg["id"]] = raw_rows
        paths.append(f"evals/experiments/{experiment_view.name}.csv")

    return {
        "table_md": build_table(results, configs),
        "results": results,
        "paths": paths,
        "elapsed": time.time() - t0,
    }
