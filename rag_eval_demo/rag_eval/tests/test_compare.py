"""验证 P0-a：跑一次真实 A/B 对比（2 条样本），检查指标方向是否合理"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app  # noqa: E402
from compare_versions import run_ab_comparison  # noqa: E402

KEYS = (
    "n_contexts",
    "context_precision",
    "context_recall",
    "faithfulness",
    "answer_relevancy",
    "keypoint_coverage",
)


async def main() -> None:
    samples = [app.SAMPLE_CASES[0], app.SAMPLE_CASES[3]]
    print(f"对比样本：{len(samples)} 条 × 2 配置\n")
    out = await run_ab_comparison(app.llm, app.rag_client, samples)

    print(out["table_md"])
    print(f"\n耗时：{out['elapsed']:.1f}s")
    print("实验文件：")
    for p in out["paths"]:
        print("  ", p)

    print("\n--- 每行明细 ---")
    for cid, rows in out["results"].items():
        for r in rows:
            detail = {k: r.get(k) for k in KEYS}
            print(f"[{cid}] {r['question'][:18]:<20} {detail}")


if __name__ == "__main__":
    asyncio.run(main())
