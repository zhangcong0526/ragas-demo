"""诊断与结论引擎单元测试（TDD）：验证单条分层指标解读与 A/B 实验决策逻辑。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diagnosis import (  # noqa: E402
    build_sample_detail_table,
    diagnose_ab_comparison,
    diagnose_single_eval,
    format_single_diagnosis,
)


def _make_layers(cp=0.8, cr=0.8, fa=0.9, ar=0.9):
    return {
        "retrieval": {
            "context_precision": {"value": cp, "reason": ""},
            "context_recall": {"value": cr, "reason": ""},
        },
        "generation": {
            "faithfulness": {"value": fa, "reason": ""},
            "answer_relevancy": {"value": ar, "reason": ""},
        },
        "has_reference": cp is not None or cr is not None,
    }


def test_refusal_on_uncovered_topic_diagnosed_as_healthy_guardrail():
    layers = _make_layers(cp=0.0, cr=0.0, fa=1.0, ar=0.0)
    diag = diagnose_single_eval(
        question="什么是 ragas 0.3？",
        answer="文档中没有关于 ragas 0.3 的相关信息，无法回答。",
        contexts=["拉格（Raga）是印度古典音乐中的旋律框架。"],
        layers=layers,
        rule_score=0.0,
        judge_verdict="fail",
    )
    assert diag["pattern"] == "uncovered_refusal"
    assert "拒答" in diag["conclusion"]
    assert any("知识库" in act for act in diag["next_actions"])


def test_low_faithfulness_diagnosed_as_hallucination_risk():
    layers = _make_layers(cp=0.8, cr=0.8, fa=0.25, ar=0.9)
    diag = diagnose_single_eval(
        question="拉格必须几个人演奏？",
        answer="拉格必须由至少五名乐手在夜间合奏。",
        contexts=["拉格可以用各种乐器演奏，也可以人声吟唱。"],
        layers=layers,
        rule_score=0.5,
        judge_verdict="fail",
    )
    assert diag["pattern"] == "hallucination_risk"
    assert "幻觉" in diag["headline"] or "编造" in diag["headline"]
    assert any("Prompt" in act or "提示词" in act for act in diag["next_actions"])


def test_low_recall_with_high_faithfulness_diagnosed_as_retrieval_bottleneck():
    layers = _make_layers(cp=0.50, cr=0.50, fa=0.83, ar=0.98)
    diag = diagnose_single_eval(
        question="拉格是如何演奏的？",
        answer="拉格的演奏需要在既定结构内进行即兴发挥。",
        contexts=["拉格的演奏需要在既定结构内进行即兴发挥。"],
        layers=layers,
        rule_score=0.85,
        judge_verdict="pass",
    )
    assert diag["pattern"] == "retrieval_bottleneck"
    assert "检索" in diag["conclusion"]
    assert any("top-k" in act or "向量" in act or "检索" in act for act in diag["next_actions"])


def test_low_precision_with_high_recall_advises_reranking_or_filtering():
    layers = _make_layers(cp=0.35, cr=0.90, fa=0.88, ar=0.92)
    diag = diagnose_single_eval(
        question="拉格是如何演奏的？",
        answer="拉格需要在既定结构内即兴发挥，可用乐器或人声吟唱。",
        contexts=["无关1", "无关2", "拉格的演奏需要在既定结构内进行即兴发挥。"],
        layers=layers,
        rule_score=0.90,
        judge_verdict="pass",
    )
    assert diag["pattern"] == "retrieval_noise"
    assert any("排序" in act or "Rerank" in act or "top-k" in act for act in diag["next_actions"])


def test_judge_and_rule_disagreement_flagged_for_human_review():
    layers = _make_layers(cp=0.85, cr=0.85, fa=0.90, ar=0.92)
    diag = diagnose_single_eval(
        question="拉格是如何演奏的？",
        answer="演奏者在固定框架下自由展开旋律创作。",
        contexts=["拉格的演奏需要在既定结构内进行即兴发挥。"],
        layers=layers,
        rule_score=0.15,
        judge_verdict="pass",
    )
    assert diag["has_disagreement"] is True
    md = format_single_diagnosis(diag)
    assert "分歧" in md or "复核" in md


def test_healthy_all_layers_diagnosed_as_healthy():
    layers = _make_layers(cp=0.90, cr=0.90, fa=0.95, ar=0.96)
    diag = diagnose_single_eval(
        question="拉格是如何演奏的？",
        answer="拉格的演奏需要在既定结构内进行即兴发挥，也可以用乐器演奏或人声吟唱。",
        contexts=[
            "拉格的演奏需要在既定结构内进行即兴发挥。",
            "拉格可以用各种乐器演奏，也可以人声吟唱。",
        ],
        layers=layers,
        rule_score=0.92,
        judge_verdict="pass",
    )
    assert diag["pattern"] == "healthy"
    assert diag["has_disagreement"] is False


def test_ab_diagnosis_separates_retrieval_gain_and_renders_per_sample_rows():
    configs = [
        {"id": "A", "label": "A · top-k=1", "top_k": 1},
        {"id": "B", "label": "B · top-k=3", "top_k": 3},
    ]
    results = {
        "A": [
            {
                "question": "拉格是如何演奏的？",
                "n_contexts": 1,
                "context_precision": 0.50,
                "context_recall": 0.25,
                "faithfulness": 0.85,
                "answer_relevancy": 0.45,
                "keypoint_coverage": 0.40,
            },
            {
                "question": "知识库里提到印度了吗？",
                "n_contexts": 1,
                "context_precision": 1.00,
                "context_recall": 1.00,
                "faithfulness": 1.00,
                "answer_relevancy": 0.95,
                "keypoint_coverage": 1.00,
            },
        ],
        "B": [
            {
                "question": "拉格是如何演奏的？",
                "n_contexts": 3,
                "context_precision": 0.75,
                "context_recall": 0.75,
                "faithfulness": 0.88,
                "answer_relevancy": 0.92,
                "keypoint_coverage": 0.95,
            },
            {
                "question": "知识库里提到印度了吗？",
                "n_contexts": 1,
                "context_precision": 1.00,
                "context_recall": 1.00,
                "faithfulness": 1.00,
                "answer_relevancy": 0.95,
                "keypoint_coverage": 1.00,
            },
        ],
    }
    detail_md = build_sample_detail_table(results, configs)
    assert "拉格是如何演奏的？" in detail_md
    assert "知识库里提到印度了吗？" in detail_md

    ab_diag = diagnose_ab_comparison(results, configs)
    assert ab_diag["decision"] == "recommend_b"
    assert ab_diag["diluted_count"] == 1
    assert "检索" in ab_diag["attribution"]


def test_ab_detail_aligns_rows_by_question_when_async_completion_order_differs():
    configs = [
        {"id": "A", "label": "A · top-k=1", "top_k": 1},
        {"id": "B", "label": "B · top-k=3", "top_k": 3},
    ]
    results = {
        "A": [
            {"question": "拉格是如何演奏的？", "n_contexts": 1, "keypoint_coverage": 0.40},
            {"question": "知识库里提到印度了吗？", "n_contexts": 1, "keypoint_coverage": 1.00},
        ],
        "B": [
            # B 的异步任务完成顺序与 A 相反
            {"question": "知识库里提到印度了吗？", "n_contexts": 1, "keypoint_coverage": 1.00},
            {"question": "拉格是如何演奏的？", "n_contexts": 3, "keypoint_coverage": 0.95},
        ],
    }
    detail_md = build_sample_detail_table(results, configs)
    q1_line = next(line for line in detail_md.splitlines() if "拉格是如何演奏的？" in line)
    assert "1 → 3 篇" in q1_line, f"异步乱序时样本未按问题对齐：{q1_line}"
    assert "0.40 → **0.95**" in q1_line, f"异步乱序时指标未按问题对齐：{q1_line}"
    ab_diag = diagnose_ab_comparison(results, configs)
    assert ab_diag["diluted_count"] == 1


def test_ab_detail_renders_precision_and_human_readable_retrieval_changes():
    configs = [
        {"id": "A", "label": "A · top-k=1", "top_k": 1},
        {"id": "B", "label": "B · top-k=3", "top_k": 3},
    ]
    results = {
        "A": [
            {
                "question": "拉格是如何演奏的？",
                "n_contexts": 1,
                "retrieved_doc_labels": "种类与时段",
                "context_precision": 0.00,
                "context_recall": 0.00,
                "faithfulness": 1.00,
                "answer_relevancy": 0.00,
                "keypoint_coverage": 0.08,
            },
            {
                "question": "知识库里提到印度了吗？",
                "n_contexts": 1,
                "retrieved_doc_labels": "定义与印度",
                "context_precision": 1.00,
                "context_recall": 1.00,
                "faithfulness": 1.00,
                "answer_relevancy": 0.85,
                "keypoint_coverage": 0.75,
            },
            {
                "question": "什么是 ragas 0.3",
                "n_contexts": 0,
                "retrieved_doc_labels": "",
                "context_precision": 0.00,
                "context_recall": 0.00,
                "faithfulness": None,
                "answer_relevancy": 0.00,
                "keypoint_coverage": 0.00,
            },
        ],
        "B": [
            {
                "question": "拉格是如何演奏的？",
                "n_contexts": 3,
                "retrieved_doc_labels": "种类与时段、即兴演奏、定义与印度",
                "context_precision": 0.50,
                "context_recall": 0.50,
                "faithfulness": 1.00,
                "answer_relevancy": 0.98,
                "keypoint_coverage": 1.00,
            },
            {
                "question": "知识库里提到印度了吗？",
                "n_contexts": 1,
                "retrieved_doc_labels": "定义与印度",
                "context_precision": 1.00,
                "context_recall": 1.00,
                "faithfulness": 1.00,
                "answer_relevancy": 0.84,
                "keypoint_coverage": 0.75,
            },
            {
                "question": "什么是 ragas 0.3",
                "n_contexts": 0,
                "retrieved_doc_labels": "",
                "context_precision": 0.00,
                "context_recall": 0.00,
                "faithfulness": None,
                "answer_relevancy": 0.00,
                "keypoint_coverage": 0.00,
            },
        ],
    }
    detail_md = build_sample_detail_table(results, configs)
    assert "精确度 Precision" in detail_md
    assert "检索结果变化" in detail_md
    assert "规则覆盖率怎么算的" not in detail_md
    q1_line = next(line for line in detail_md.splitlines() if "拉格是如何演奏的？" in line)
    assert "原「种类与时段」，新增「即兴演奏」「定义与印度」" in q1_line
    assert "0.00 → **0.50**" in q1_line
    q2_line = next(line for line in detail_md.splitlines() if "知识库里提到印度了吗？" in line)
    assert "无变化，均找到「定义与印度」" in q2_line
    q3_line = next(line for line in detail_md.splitlines() if "什么是 ragas 0.3" in line)
    assert "均未找到相关文档" in q3_line


if __name__ == "__main__":
    tests = [
        fn
        for name, fn in list(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} diagnosis unit tests passed!")

