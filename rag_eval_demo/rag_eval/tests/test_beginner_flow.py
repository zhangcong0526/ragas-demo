"""二次改造核心行为测试（TDD）：覆盖最小 CLI 脚本契约、A/B 明细结论表与 Gradio 诊断卡集成。"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr  # noqa: E402

import compare_versions  # noqa: E402
import evals  # noqa: E402


def test_evals_dataset_covers_positive_and_negative_chinese_cases():
    with tempfile.TemporaryDirectory() as tmpdir:
        ds = evals.load_dataset(root_dir=tmpdir)
        rows = [dict(r) for r in ds]
        assert len(rows) == 10, f"期望 10 条教学样本，实际 {len(rows)}"
        assert all((r.get("reference") or "").strip() for r in rows), "每条样本应包含标准参考答案 reference"
        questions = [r["question"] for r in rows]
        assert any("拉格" in q for q in questions), "应包含知识库已覆盖的中文正向样本"
        assert any("ragas" in q.lower() for q in questions), "应包含知识库未覆盖的超纲拒答负样本"

        csv_file = Path(tmpdir) / "datasets" / "test_dataset.csv"
        assert csv_file.exists() and csv_file.stat().st_size > 0

        exp_csv = evals.resolve_experiment_csv_path("demo_exp", root_dir=tmpdir)
        assert exp_csv == (Path(tmpdir) / "experiments" / "demo_exp.csv").resolve()


def test_compare_versions_build_table_renders_sample_details_and_decision():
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
    md = compare_versions.build_table(results, compare_versions.CONFIGS)
    assert "逐样本明细拆解" in md
    assert "拉格是如何演奏的？" in md
    assert "三步读表法" in md
    assert "推荐采纳" in md


def test_app_mounts_beginner_tabs_and_diagnosis_card_without_breaking_contracts():
    import app

    # 1) 旧契约保护：SAMPLE_CASES 仍为 4 元组且固定为 10 条（与 evals.DEFAULT_SAMPLES 一致）
    assert len(app.SAMPLE_CASES) == 10
    assert [c[0] for c in app.SAMPLE_CASES] == [s["question"] for s in evals.DEFAULT_SAMPLES]
    for item in app.SAMPLE_CASES:
        assert len(item) == 4

    # 2) 单条诊断组合函数可基于分层结果与 state 生成结论卡
    fake_layers = {
        "retrieval": {
            "context_precision": {"value": 0.50, "reason": ""},
            "context_recall": {"value": 0.50, "reason": ""},
        },
        "generation": {
            "faithfulness": {"value": 0.85, "reason": ""},
            "answer_relevancy": {"value": 0.96, "reason": ""},
        },
        "has_reference": True,
    }
    card_md = app.compose_single_diagnosis_md(
        question="拉格是如何演奏的？",
        state={
            "question": "拉格是如何演奏的？",
            "answer": "拉格的演奏需要在既定结构内进行即兴发挥。",
            "contexts": ["拉格的演奏需要在既定结构内进行即兴发挥。"],
            "verdict": "pass",
        },
        layers_result=fake_layers,
        rule_value=0.85,
    )
    assert "自动诊断结论" in card_md
    assert "检索召回不足" in card_md

    # 3) Gradio Blocks 真实挂载了面向小白的入门导览 Tab
    tab_labels = [
        getattr(b, "label", "")
        for b in app.demo.blocks.values()
        if isinstance(b, gr.Tab)
    ]
    assert any("入门" in lbl or "快速上手" in lbl for lbl in tab_labels), (
        f"未找到零基础入门导览 Tab，当前 Tabs: {tab_labels}"
    )


if __name__ == "__main__":
    for fn in (
        test_evals_dataset_covers_positive_and_negative_chinese_cases,
        test_compare_versions_build_table_renders_sample_details_and_decision,
        test_app_mounts_beginner_tabs_and_diagnosis_card_without_breaking_contracts,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
    print("\nAll 3 beginner flow tests passed!")
