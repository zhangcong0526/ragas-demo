"""RAGAS 原生四指标分层评测（ragas 0.4.4 collections 异步 API）

分层设计（这是 RAG 评测的标准骨架）：
  检索质量：Context Precision（需参考答案） / Context Recall（需参考答案）
  生成质量：Faithfulness / Answer Relevancy（需嵌入模型）

稳定性设计：
  - 四个指标并发执行，单个失败只影响自己（return_exceptions=True）
  - 嵌入模型懒加载 + 后台预热，首次点击不卡顿
  - 无参考答案时，检索两项给出明确提示而非报错
"""

import asyncio
import os
import threading
from typing import Any, Dict, List, Optional

import httpx
from ragas.embeddings import BaseRagasEmbedding, HuggingFaceEmbeddings
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
)

# ---- 嵌入模型配置：云端（阿里百炼）优先，本地 bge 兜底 ----
CLOUD_API_KEY = (os.environ.get("DASHSCOPE_API_KEY") or "").strip()
CLOUD_BASE_URL = (
    os.environ.get("DASHSCOPE_BASE_URL")
    or "https://dashscope.aliyuncs.com/compatible-mode/v1"
).rstrip("/")
CLOUD_EMBED_MODEL = os.environ.get("DASHSCOPE_EMBED_MODEL", "text-embedding-v3")
LOCAL_EMBED_MODEL = os.environ.get("RAGAS_EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
USE_CLOUD = bool(CLOUD_API_KEY)

EMBED_MODEL = CLOUD_EMBED_MODEL if USE_CLOUD else LOCAL_EMBED_MODEL


class DashScopeEmbeddings(BaseRagasEmbedding):
    """阿里百炼（DashScope）OpenAI 兼容 embedding。

    为什么自己实现而不用 ragas 的 OpenAIEmbeddings：
      1. 百炼 text-embedding-v3 单次请求限 10 条，必须分批；
      2. 自建 client 避免 AsyncOpenAI 连接池绑定事件循环，在 Gradio 多次请求下更稳。
    """

    BATCH_SIZE = 10
    TIMEOUT = 60

    def __init__(
        self,
        api_key: str,
        model: str = CLOUD_EMBED_MODEL,
        base_url: str = CLOUD_BASE_URL,
    ) -> None:
        super().__init__(cache=None)
        self.api_key = api_key
        self.model = model
        self.url = f"{base_url}/embeddings"

    # ---- 内部工具 ----
    @property
    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _payload(self, texts: List[str]) -> Dict[str, Any]:
        return {"model": self.model, "input": texts, "encoding_format": "float"}

    @staticmethod
    def _extract(resp_json: Dict[str, Any]) -> List[List[float]]:
        data = resp_json.get("data") or []
        data = sorted(data, key=lambda d: d.get("index", 0))
        return [d["embedding"] for d in data]

    # ---- 同步接口（Gradio 用不到，保留契约） ----
    def embed_text(self, text: str, **kwargs: Any) -> List[float]:
        return self.embed_texts([text], **kwargs)[0]

    def embed_texts(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
        texts = [t for t in texts if t is not None]
        if not texts:
            return []
        out: List[List[float]] = []
        with httpx.Client(timeout=self.TIMEOUT) as client:
            for i in range(0, len(texts), self.BATCH_SIZE):
                resp = client.post(
                    self.url,
                    headers=self._headers,
                    json=self._payload(texts[i : i + self.BATCH_SIZE]),
                )
                resp.raise_for_status()
                out.extend(self._extract(resp.json()))
        return out

    # ---- 异步接口（指标实际走这里） ----
    async def aembed_text(self, text: str, **kwargs: Any) -> List[float]:
        return (await self.aembed_texts([text], **kwargs))[0]

    async def aembed_texts(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
        texts = [t for t in texts if t is not None]
        if not texts:
            return []
        out: List[List[float]] = []
        async with httpx.AsyncClient(timeout=self.TIMEOUT) as client:
            for i in range(0, len(texts), self.BATCH_SIZE):
                resp = await client.post(
                    self.url,
                    headers=self._headers,
                    json=self._payload(texts[i : i + self.BATCH_SIZE]),
                )
                resp.raise_for_status()
                out.extend(self._extract(resp.json()))
        return out


_embeddings: Optional[BaseRagasEmbedding] = None
_embed_error: Optional[str] = None
_lock = threading.Lock()


def get_embeddings() -> BaseRagasEmbedding:
    global _embeddings, _embed_error
    with _lock:
        if _embeddings is None:
            if USE_CLOUD:
                _embeddings = DashScopeEmbeddings(api_key=CLOUD_API_KEY)
            else:
                _embeddings = HuggingFaceEmbeddings(model=LOCAL_EMBED_MODEL)
        return _embeddings


def warmup() -> None:
    """预热嵌入。

    云端（百炼）：一次轻量请求即可，同步执行，让启动时状态显示准确；
    本地（bge）：模型加载慢，放后台线程，不阻塞页面启动。
    """

    def _run() -> None:
        global _embed_error
        try:
            get_embeddings().embed_text("预热")
        except Exception as e:  # 下载失败/离线/Key 无效：仅记录，不抛
            _embed_error = f"{type(e).__name__}: {e}"

    if USE_CLOUD:
        _run()
    else:
        threading.Thread(target=_run, daemon=True).start()


def embed_status() -> str:
    source = "阿里百炼云端" if USE_CLOUD else "本地"
    if _embeddings is not None:
        return f"嵌入模型就绪（{source}）：{EMBED_MODEL}"
    if _embed_error:
        return f"嵌入模型不可用（{source}）：{_embed_error[:120]}"
    return f"嵌入模型加载中（{source}）：{EMBED_MODEL}"


def build_metrics(llm) -> Dict[str, Any]:
    emb = get_embeddings()
    return {
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=emb),
    }


async def evaluate_layers(
    llm,
    question: str,
    answer: str,
    contexts: List[str],
    reference: str = "",
) -> Dict[str, Any]:
    """并发跑四个指标，返回检索层/生成层的分数与理由。

    稳定性处理：
      - 无检索上下文时跳过 Faithfulness（语义上无法评估）
      - 无参考答案时跳过 Context Precision / Recall
      - Answer Relevancy 偶发结构化输出解析失败会返回 0，命中 0 时重试一次
    """
    metrics = build_metrics(llm)
    has_ref = bool((reference or "").strip())
    has_ctx = bool(contexts)

    calls: Dict[str, Any] = {
        "answer_relevancy": metrics["answer_relevancy"].ascore(
            user_input=question, response=answer
        ),
    }
    if has_ctx:
        calls["faithfulness"] = metrics["faithfulness"].ascore(
            user_input=question, response=answer, retrieved_contexts=contexts
        )
    if has_ref:
        calls["context_precision"] = metrics["context_precision"].ascore(
            user_input=question, reference=reference, retrieved_contexts=contexts
        )
        calls["context_recall"] = metrics["context_recall"].ascore(
            user_input=question, retrieved_contexts=contexts, reference=reference
        )

    keys = list(calls)
    results = await asyncio.gather(*calls.values(), return_exceptions=True)

    scored: Dict[str, Dict[str, Any]] = {}
    for key, res in zip(keys, results):
        if isinstance(res, Exception):
            scored[key] = {
                "value": None,
                "reason": f"{type(res).__name__}: {str(res)[:150]}",
            }
        else:
            try:
                value = float(res.value)
            except (TypeError, ValueError):
                value = None
            scored[key] = {
                "value": value,
                "reason": (getattr(res, "reason", "") or "")[:200],
            }

    # Answer Relevancy 对结构化输出解析敏感：0 分可能是解析全失败，重试一次
    ar = scored.get("answer_relevancy", {})
    if ar.get("value") == 0.0:
        try:
            retry = await metrics["answer_relevancy"].ascore(
                user_input=question, response=answer
            )
            retry_value = float(retry.value)
            if retry_value > 0:
                note = "（首次解析失败，已重试）"
            else:
                note = "（重试一致：回答未正面回应问题，指标判 0 属正常语义）"
            scored["answer_relevancy"] = {"value": retry_value, "reason": note}
        except Exception as e:
            scored["answer_relevancy"]["reason"] = f"重试失败：{type(e).__name__}"

    # Faithfulness 同理：上下文非空且有回答时判 0，几乎一定是解析失败（实测 0.75 与 0.00 会跳）
    fa = scored.get("faithfulness", {})
    if has_ctx and fa.get("value") == 0.0:
        try:
            retry = await metrics["faithfulness"].ascore(
                user_input=question, response=answer, retrieved_contexts=contexts
            )
            retry_value = float(retry.value)
            if retry_value > 0:
                note = "（首次解析失败，已重试）"
            else:
                note = "（重试一致：回答中的陈述确实无法被上下文支持，0 分属正常判定）"
            scored["faithfulness"] = {"value": retry_value, "reason": note}
        except Exception as e:
            scored["faithfulness"]["reason"] = f"重试失败：{type(e).__name__}"

    if not has_ctx:
        scored["faithfulness"] = {"value": None, "reason": "skip: 无检索上下文"}
    if not has_ref:
        for k in ("context_precision", "context_recall"):
            scored[k] = {"value": None, "reason": "skip: 需参考答案"}

    return {
        "retrieval": {
            k: scored.get(k, {"value": None, "reason": "未运行"})
            for k in ("context_precision", "context_recall")
        },
        "generation": {
            k: scored.get(k, {"value": None, "reason": "未运行"})
            for k in ("faithfulness", "answer_relevancy")
        },
        "has_reference": has_ref,
    }


def format_layer(result: Dict[str, Any], layer: str) -> str:
    """把某一层的分数渲染成终端/文本框友好的文本（含 10 格进度条）。"""
    labels = {
        "context_precision": "上下文精确度 Context Precision",
        "context_recall": "上下文召回率 Context Recall",
        "faithfulness": "忠实度 Faithfulness",
        "answer_relevancy": "答案相关性 Answer Relevancy",
    }
    parts: List[str] = []
    for key, item in result.get(layer, {}).items():
        name = labels.get(key, key)
        value = item.get("value")
        reason = item.get("reason") or ""
        if value is None:
            if reason.startswith("skip:"):
                parts.append(f"• {name}：— {reason.replace('skip: ', '')}")
            elif reason == "未运行":
                parts.append(f"• {name}：— 未运行")
            else:
                parts.append(f"• {name}：⚠️ 失败（{reason[:80]}）")
            continue
        bars = int(round(value * 10))
        bar = "█" * bars + "░" * (10 - bars)
        parts.append(f"• {name}：{value:.2f} {bar}")
        if reason:
            parts.append(f"　　{reason.replace(chr(10), ' ')[:90]}")
    if not parts:
        return "（未运行）"
    return "\n".join(parts)
