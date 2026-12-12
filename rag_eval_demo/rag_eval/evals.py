"""RAGAS 0.4 最小命令行评测闭环（小白脱离界面也能 1 分钟看懂并跑通）

这一个文件只演示 RAGAS 最核心的 4 步标准用法：
  第 1 步：用 llm_factory 接入兼容 OpenAI 协议的国产模型（DeepSeek）作为评测裁判
  第 2 步：用 Dataset 构建测试集（包含「知识库已覆盖正向题」+「知识库未覆盖超纲拒答题」）并落盘 CSV
  第 3 步：定义指标 —— DiscreteMetric（LLM 判 pass/fail）+ KeyPointCoverageMetric（0 成本规则覆盖率）
  第 4 步：用 @experiment() 批量运行 RAG -> 打分 -> 自动导出实验结果 CSV 并打印结论摘要

运行方式（在 rag_eval 目录下）：
  uv run python evals.py
  或：.venv\\Scripts\\python.exe evals.py
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from ragas import Dataset, experiment
from ragas.llms import llm_factory
from ragas.metrics import DiscreteMetric

# 1) 加载本地 .env 中的 DEEPSEEK_API_KEY 与 OPENAI_BASE_URL
load_dotenv(Path(__file__).parent / ".env")

sys.path.insert(0, str(Path(__file__).parent))
from metrics_custom import KeyPointCoverageMetric  # noqa: E402
from rag import default_rag_client  # noqa: E402

MODEL_NAME = os.environ.get("RAGAS_MODEL_NAME", "deepseek-chat")
EVAL_ROOT_DIR = "evals"

openai_client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY", "missing-key"),
    base_url=os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com"),
)
rag_client = default_rag_client(llm_client=openai_client, logdir=f"{EVAL_ROOT_DIR}/logs")
llm = llm_factory(MODEL_NAME, client=openai_client)
rule_metric = KeyPointCoverageMetric()

# 教学测试样本：8 条 = 5 条正向覆盖题（约 60%）+ 2 条换问法稳健题（约 25%）+ 1 条超纲负样本（约 15%）
# 每条正向题对应知识库 5 条文档中的 1 条核心要点，超纲题验证诚实拒答防线
DEFAULT_SAMPLES = [
    {
        "question": "拉格是如何演奏的？",
        "grading_notes": "- 演奏需要在既定结构内进行即兴发挥",
        "sample_type": "正向覆盖题（预期 pass）",
    },
    {
        "question": "什么是 ragas 0.3",
        "grading_notes": "- 以实验（experiment）为核心支柱 - 提供数据集、实验与指标的抽象",
        "sample_type": "超纲负样本（预期诚实拒答并判 fail）",
    },
    {
        "question": "知识库里提到印度了吗？",
        "grading_notes": "- 提到了印度古典音乐",
        "sample_type": "换问法稳健题（预期 pass）",
    },
    {
        "question": "拉格的定义是什么？",
        "grading_notes": "- 拉格是印度古典音乐中的旋律框架",
        "sample_type": "正向覆盖题（预期 pass）",
    },
    {
        "question": "不同种类的拉格有什么区别？",
        "grading_notes": "- 每一种都有其独特的情绪和演奏时段",
        "sample_type": "正向覆盖题（预期 pass）",
    },
    {
        "question": "拉格能唤起听众的什么情感？",
        "grading_notes": "- 用于唤起听众内心的特定情感",
        "sample_type": "正向覆盖题（预期 pass）",
    },
    {
        "question": "拉格可以用哪些乐器演奏？",
        "grading_notes": "- 可以用各种乐器演奏，也可以人声吟唱",
        "sample_type": "正向覆盖题（预期 pass）",
    },
    {
        "question": "拉格属于什么类型的音乐？",
        "grading_notes": "- 是印度古典音乐（印度古典音乐中的旋律框架）",
        "sample_type": "换问法稳健题（预期 pass）",
    },
]


def load_dataset(root_dir: str = EVAL_ROOT_DIR, name: str = "test_dataset") -> Dataset:
    """构建并保存 RAGAS Dataset（落盘至 <root_dir>/datasets/<name>.csv）。"""
    csv_file = Path(root_dir) / "datasets" / f"{name}.csv"
    if csv_file.exists():
        csv_file.unlink()

    dataset = Dataset(
        name=name,
        backend="local/csv",
        root_dir=root_dir,
    )
    for sample in DEFAULT_SAMPLES:
        dataset.append(
            {
                "question": sample["question"],
                "grading_notes": sample["grading_notes"],
                "sample_type": sample["sample_type"],
            }
        )
    dataset.save()
    return dataset


def resolve_experiment_csv_path(experiment_name: str, root_dir: str = EVAL_ROOT_DIR) -> Path:
    """返回 @experiment 结果 CSV 的真实落盘路径。"""
    return (Path(root_dir) / "experiments" / f"{experiment_name}.csv").resolve()


# 严格约束两行输出格式，避免裁判模型返回长段自由文本导致解析失败
my_metric = DiscreteMetric(
    name="correctness",
    prompt=(
        "你是评测裁判。判断【回答】是否包含了【评分标准】中提到的要点，"
        "包含则通过，不包含或回答的是无关内容则不通过。\n"
        "输出格式（严格遵守）：第一行只写 pass 或 fail；"
        "第二行用一句简体中文说明理由。\n\n"
        "回答: {response}\n\n评分标准: {grading_notes}"
    ),
    allowed_values=["pass", "fail"],
)


@experiment()
async def run_experiment(row):
    """单行实验逻辑：调用 RAG -> LLM 裁判打分 + 规则覆盖率打分 -> 返回明细行。"""
    response = rag_client.query(row["question"])
    answer = response.get("answer", "")

    score = await my_metric.ascore(
        llm=llm,
        response=answer or " ",
        grading_notes=row["grading_notes"],
    )
    rule_res = await rule_metric.ascore(
        response=answer,
        grading_notes=row["grading_notes"],
    )

    return {
        **row,
        "response": answer,
        "score": score.value,
        "reason": getattr(score, "reason", "") or "",
        "keypoint_coverage": float(rule_res.value),
        "log_file": response.get("logs", ""),
    }


async def main():
    dataset = load_dataset()
    print(f"1) 测试集已加载并落盘：{len(dataset)} 条样本 -> evals/datasets/test_dataset.csv")

    experiment_results = await run_experiment.arun(dataset)
    experiment_results.save()
    csv_path = resolve_experiment_csv_path(experiment_results.name)

    rows = [dict(r) for r in experiment_results]
    pass_count = sum(1 for r in rows if r.get("score") == "pass")
    print(f"\n2) 实验执行完成！通过 {pass_count}/{len(rows)} 条（含 1 条刻意设计的超纲拒答负样本）：")
    for idx, r in enumerate(rows, 1):
        print(
            f"   [{idx}] {r.get('sample_type', '')} | 问题：{r.get('question')}\n"
            f"       裁判：{r.get('score')}（规则覆盖率 {r.get('keypoint_coverage', 0.0):.2f}）| "
            f"理由：{str(r.get('reason', '')).strip()[:80]}"
        )
    print(f"\n3) 实验明细 CSV 已保存至：{csv_path}")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
