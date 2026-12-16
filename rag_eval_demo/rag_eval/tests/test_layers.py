"""分层指标评测验证：样本1（有参考答案）+ 样本3（无参考答案），检查容错与耗时。"""
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app  # noqa: E402
from metrics_layer import evaluate_layers, format_layer  # noqa: E402


async def main() -> None:
    for idx, use_ref in ((0, True), (2, False)):
        q, notes, ref, _hint = app.SAMPLE_CASES[idx]
        docs = app.rag_client.retrieve_documents(q, 3)
        result = app.rag_client.query(q, 3)
        contexts = [d["content"] for d in docs]

        t0 = time.time()
        out = await evaluate_layers(
            llm=app.llm,
            question=q,
            answer=result["answer"],
            contexts=contexts,
            reference=ref if use_ref else "",
        )
        cost = time.time() - t0

        print(f"=== 样本{idx + 1}（{'有' if use_ref else '无'}参考答案）耗时 {cost:.1f}s")
        print("【检索质量】")
        print(format_layer(out, "retrieval"))
        print("【生成质量】")
        print(format_layer(out, "generation"))
        print()


if __name__ == "__main__":
    asyncio.run(main())
