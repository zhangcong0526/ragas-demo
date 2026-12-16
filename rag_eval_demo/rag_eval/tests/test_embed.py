"""嵌入源自检：确认当前用的是百炼云端还是本地 bge，并验证相似度是否合理。

用法：.venv/Scripts/python.exe test_embed.py
"""
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

import metrics_layer  # noqa: E402


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


async def main() -> None:
    print("启用来源 :", "阿里百炼云端" if metrics_layer.USE_CLOUD else "本地")
    print("模型     :", metrics_layer.EMBED_MODEL)
    if not metrics_layer.USE_CLOUD:
        print("\n[提示] .env 中 DASHSCOPE_API_KEY 为空，当前走本地 bge。")

    emb = metrics_layer.get_embeddings()

    q = "拉格是如何演奏的？"
    relevant = "拉格的演奏需要在既定结构内进行即兴发挥，也可以用各种乐器演奏或人声吟唱。"
    irrelevant = "今天天气不错，适合出门散步。"

    vq, vr, vi = await asyncio.gather(
        emb.aembed_text(q), emb.aembed_text(relevant), emb.aembed_text(irrelevant)
    )
    print("\n维度     :", len(vq))
    print("相关文本 :", round(cosine(vq, vr), 3), "（期望 > 0.5）")
    print("无关文本 :", round(cosine(vq, vi), 3), "（期望明显更低）")

    from metrics_layer import embed_status

    print("\n状态     :", embed_status())


if __name__ == "__main__":
    asyncio.run(main())
