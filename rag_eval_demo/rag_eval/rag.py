import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from openai import OpenAI

# LLM model name, configurable via env (defaults to DeepSeek chat model)
MODEL_NAME = os.environ.get("RAGAS_MODEL_NAME", "deepseek-chat")

DOCUMENTS = [
    "拉格（Raga）是印度古典音乐中的旋律框架。",
    "拉格有许多种类，每一种都有其独特的情绪和演奏时段。",
    "拉格用于唤起听众内心的特定情感。",
    "拉格的演奏需要在既定结构内进行即兴发挥。",
    "拉格可以用各种乐器演奏，也可以人声吟唱。",
]

# 每篇知识库文档的人话主题短标签（与 DOCUMENTS 下标一一对应，方便小白看懂检索变化）
DOCUMENT_LABELS = [
    "定义与印度",
    "种类与时段",
    "唤起情感",
    "即兴演奏",
    "乐器与人声",
]


def doc_label(doc_id: int) -> str:
    """将文档下标转换为小白易懂的主题短标签。"""
    if 0 <= doc_id < len(DOCUMENT_LABELS):
        return DOCUMENT_LABELS[doc_id]
    return f"Doc {doc_id}"

# 默认生成模板：{query} / {context} 为必填占位符（界面修改 System Prompt 时据此校验）
DEFAULT_SYSTEM_PROMPT = """请根据以下文档回答问题。如果文档中没有相关信息，请如实说明无法回答，不要编造。
问题: {query}
文档:
{context}
回答:"""


@dataclass
class TraceEvent:
    """Single event in the RAG application trace"""

    event_type: str
    component: str
    data: Dict[str, Any]


class BaseRetriever:
    """
    Base class for retrievers.
    Subclasses should implement the fit and get_top_k methods.
    """

    def __init__(self):
        self.documents = []

    def fit(self, documents: List[str]):
        """Store the documents"""
        self.documents = documents

    def get_top_k(self, query: str, k: int = 3) -> List[tuple]:
        """Retrieve top-k most relevant documents for the query."""
        raise NotImplementedError("Subclasses should implement this method.")


class SimpleKeywordRetriever(BaseRetriever):
    """Ultra-simple keyword matching retriever"""

    def __init__(self):
        super().__init__()

    def _count_keyword_matches(self, query: str, document: str) -> int:
        """Count how many query words appear in the document (CJK-aware)"""
        def normalize(text: str) -> str:
            # 中文字符之间插入空格，使其可按空白分词
            return "".join(
                f" {ch} " if "\u4e00" <= ch <= "\u9fff" else ch for ch in text
            ).lower()

        query_words = normalize(query).split()
        document_words = normalize(document).split()
        matches = 0
        for word in query_words:
            if word in document_words:
                matches += 1
        return matches

    def get_top_k(self, query: str, k: int = 3) -> List[tuple]:
        """Get top k documents by keyword match count"""
        scores = []

        for i, doc in enumerate(self.documents):
            match_count = self._count_keyword_matches(query, doc)
            scores.append((i, match_count))

        # Sort by match count (descending)
        scores.sort(key=lambda x: x[1], reverse=True)

        return scores[:k]


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """余弦相似度：向量重排的打分依据（0~1，越高语义越近）"""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class EmbeddingRetriever(BaseRetriever):
    """向量语义检索器：按「问题-文档」嵌入余弦相似度（0~1）排序。

    教学点：语义检索能接住换问法（字面不撞词也能召回），但没有关键词模式
    「0 命中」的概念——超纲问题也会捞回弱相关文档，更依赖生成层诚实拒答。
    嵌入不可用时 fit() 抛异常，由调用方决定降级（见 app._switch_retriever）。
    """

    def __init__(self):
        super().__init__()
        self._vectors: List[List[float]] = []

    def fit(self, documents: List[str]):
        from metrics_layer import get_embeddings  # 延迟导入：rag.py 仍可独立使用

        self.documents = documents
        self._vectors = get_embeddings().embed_texts(documents)

    def get_top_k(self, query: str, k: int = 3) -> List[tuple]:
        from metrics_layer import get_embeddings

        query_vec = get_embeddings().embed_texts([query])[0]
        scores = [
            (i, _cosine_similarity(query_vec, vec))
            for i, vec in enumerate(self._vectors)
        ]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]


class HybridRetriever(BaseRetriever):
    """混合检索器：融合分 = 关键词命中数 + 语义相似度（clamp 到 ≥0），兼顾字面与语义。"""

    def __init__(self):
        super().__init__()
        self._keyword = SimpleKeywordRetriever()
        self._embedding = EmbeddingRetriever()

    def fit(self, documents: List[str]):
        self.documents = documents
        self._keyword.fit(documents)
        self._embedding.fit(documents)

    def get_top_k(self, query: str, k: int = 3) -> List[tuple]:
        n = len(self.documents)
        kw_scores = dict(self._keyword.get_top_k(query, k=n))
        vec_scores = dict(self._embedding.get_top_k(query, k=n))
        scores = [
            (i, max(kw_scores.get(i, 0), 0) + max(vec_scores.get(i, 0), 0))
            for i in range(n)
        ]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]


class ExampleRAG:
    """
    Simple RAG system that:
    1. accepts a llm client
    2. uses simple keyword matching to retrieve relevant documents
    3. uses the llm client to generate a response based on the retrieved documents when a query is made
    """

    def __init__(
        self,
        llm_client,
        retriever: Optional[BaseRetriever] = None,
        system_prompt: Optional[str] = None,
        logdir: str = "logs",
    ):
        """
        Initialize RAG system

        Args:
            llm_client: LLM client with a generate() method
            retriever: Document retriever (defaults to SimpleKeywordRetriever)
            system_prompt: System prompt template for generation
            logdir: Directory for trace log files
        """
        self.llm_client = llm_client
        self.retriever = retriever or SimpleKeywordRetriever()
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.documents = []
        self.is_fitted = False
        self.traces = []
        self.logdir = logdir

        # Create log directory if it doesn't exist
        os.makedirs(self.logdir, exist_ok=True)

        # Initialize tracing
        self.traces.append(
            TraceEvent(
                event_type="init",
                component="rag_system",
                data={
                    "retriever_type": type(self.retriever).__name__,
                    "system_prompt_length": len(self.system_prompt),
                    "logdir": self.logdir,
                },
            )
        )

    def add_documents(self, documents: List[str]):
        """Add documents to the knowledge base"""
        self.traces.append(
            TraceEvent(
                event_type="document_operation",
                component="rag_system",
                data={
                    "operation": "add_documents",
                    "num_new_documents": len(documents),
                    "total_documents_before": len(self.documents),
                    "document_lengths": [len(doc) for doc in documents],
                },
            )
        )

        self.documents.extend(documents)
        # Refit retriever with all documents
        self.retriever.fit(self.documents)
        self.is_fitted = True

        self.traces.append(
            TraceEvent(
                event_type="document_operation",
                component="retriever",
                data={
                    "operation": "fit_completed",
                    "total_documents": len(self.documents),
                    "retriever_type": type(self.retriever).__name__,
                },
            )
        )

    def set_documents(self, documents: List[str]):
        """Set documents (replacing any existing ones)"""
        old_doc_count = len(self.documents)

        self.traces.append(
            TraceEvent(
                event_type="document_operation",
                component="rag_system",
                data={
                    "operation": "set_documents",
                    "num_new_documents": len(documents),
                    "old_document_count": old_doc_count,
                    "document_lengths": [len(doc) for doc in documents],
                },
            )
        )

        self.documents = documents
        self.retriever.fit(self.documents)
        self.is_fitted = True

        self.traces.append(
            TraceEvent(
                event_type="document_operation",
                component="retriever",
                data={
                    "operation": "fit_completed",
                    "total_documents": len(self.documents),
                    "retriever_type": type(self.retriever).__name__,
                },
            )
        )

    def rerank_documents(self, question: str, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """向量重排（Reranker 教学演示）：只对已选出的候选按「问题-文档」语义相似度重新排序。

        约定：不增减候选（Recall 不变），只改顺序（Context Precision 变化）。
        嵌入模型复用 metrics_layer 的懒加载封装（百炼优先 / 本地 BGE 兜底）；
        嵌入不可用时降级为原顺序，保证演示不中断。
        """
        if len(docs) <= 1:
            return docs
        try:
            from metrics_layer import get_embeddings  # 延迟导入：rag.py 仍可独立使用

            vectors = get_embeddings().embed_texts(
                [question] + [d["content"] for d in docs]
            )
        except Exception as e:
            self.traces.append(
                TraceEvent(
                    event_type="error",
                    component="reranker",
                    data={"operation": "embedding_rerank", "error": str(e)[:200]},
                )
            )
            return docs

        query_vec = vectors[0]
        rescored = []
        for doc, vec in zip(docs, vectors[1:]):
            item = dict(doc)
            item["semantic_score"] = _cosine_similarity(query_vec, vec)
            rescored.append(item)
        rescored.sort(key=lambda d: d["semantic_score"], reverse=True)

        self.traces.append(
            TraceEvent(
                event_type="rerank",
                component="reranker",
                data={
                    "operation": "embedding_rerank",
                    "before_ids": [d["document_id"] for d in docs],
                    "after_ids": [d["document_id"] for d in rescored],
                    "semantic_scores": [round(d["semantic_score"], 4) for d in rescored],
                },
            )
        )
        return rescored

    def retrieve_documents(
        self, query: str, top_k: int = 3, rerank: bool = False, min_score: int = 0
    ) -> List[Dict[str, Any]]:
        """
        Retrieve top-k most relevant documents for the query

        Args:
            query: Search query
            top_k: Number of documents to retrieve

        Returns:
            List of dictionaries containing document info
        """
        if not self.is_fitted:
            raise ValueError(
                "No documents have been added. Call add_documents() or set_documents() first."
            )

        self.traces.append(
            TraceEvent(
                event_type="retrieval",
                component="retriever",
                data={
                    "operation": "retrieve_start",
                    "query": query,
                    "query_length": len(query),
                    "top_k": top_k,
                    "total_documents": len(self.documents),
                },
            )
        )

        top_docs = self.retriever.get_top_k(query, k=top_k)

        retrieved_docs = []
        for idx, score in top_docs:
            if score > 0:  # Only include documents with positive similarity scores
                retrieved_docs.append(
                    {
                        "content": self.documents[idx],
                        "similarity_score": score,
                        "document_id": idx,
                    }
                )

        self.traces.append(
            TraceEvent(
                event_type="retrieval",
                component="retriever",
                data={
                    "operation": "retrieve_complete",
                    "num_retrieved": len(retrieved_docs),
                    "scores": [doc["similarity_score"] for doc in retrieved_docs],
                    "document_ids": [doc["document_id"] for doc in retrieved_docs],
                },
            )
        )

        # 阈值过滤插入点：剔除关键词命中数低于阈值的陪跑文档（0 = 关闭，默认）
        # 教学点：候选变少后 Context Precision 通常上涨、Context Recall 可能下跌（跷跷板）
        if min_score > 0 and retrieved_docs:
            before_ids = [d["document_id"] for d in retrieved_docs]
            retrieved_docs = [
                d for d in retrieved_docs if d["similarity_score"] >= min_score
            ]
            self.traces.append(
                TraceEvent(
                    event_type="retrieval",
                    component="retriever",
                    data={
                        "operation": "threshold_filter",
                        "min_score": min_score,
                        "before_ids": before_ids,
                        "after_ids": [d["document_id"] for d in retrieved_docs],
                    },
                )
            )

        # Reranker 插入点：在「检索选出候选」之后、「送入生成」之前，只改顺序不增减
        if rerank and retrieved_docs:
            retrieved_docs = self.rerank_documents(query, retrieved_docs)

        return retrieved_docs

    def generate_response(
        self,
        query: str,
        top_k: int = 3,
        rerank: bool = False,
        min_score: int = 0,
        temperature: float = 0.0,
    ) -> str:
        """
        Generate response to query using retrieved documents

        Args:
            query: User query
            top_k: Number of documents to retrieve
            temperature: Sampling temperature (0 = deterministic, demo default)

        Returns:
            Generated response
        """
        if not self.is_fitted:
            raise ValueError(
                "No documents have been added. Call add_documents() or set_documents() first."
            )

        # Retrieve relevant documents
        retrieved_docs = self.retrieve_documents(
            query, top_k, rerank=rerank, min_score=min_score
        )

        if not retrieved_docs:
            return "知识库中未检索到与问题相关的文档，无法回答该问题。"

        # Build context from retrieved documents
        context_parts = []
        for i, doc in enumerate(retrieved_docs, 1):
            context_parts.append(f"Document {i}:\n{doc['content']}")

        context = "\n\n".join(context_parts)

        # Generate response using LLM client
        prompt = self.system_prompt.format(query=query, context=context)

        self.traces.append(
            TraceEvent(
                event_type="llm_call",
                component="openai_api",
                data={
                    "operation": "generate_response",
                    "model": MODEL_NAME,
                    "query": query,
                    "prompt_length": len(prompt),
                    "context_length": len(context),
                    "num_context_docs": len(retrieved_docs),
                    "temperature": temperature,
                },
            )
        )

        try:
            response = self.llm_client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
            )

            response_text = response.choices[0].message.content.strip()

            self.traces.append(
                TraceEvent(
                    event_type="llm_response",
                    component="openai_api",
                    data={
                        "operation": "generate_response",
                        "response_length": len(response_text),
                        "usage": (
                            response.usage.model_dump() if response.usage else None
                        ),
                        "model": MODEL_NAME,
                    },
                )
            )

            return response_text

        except Exception as e:
            self.traces.append(
                TraceEvent(
                    event_type="error",
                    component="openai_api",
                    data={"operation": "generate_response", "error": str(e)},
                )
            )
            return f"Error generating response: {str(e)}"

    def query(
        self,
        question: str,
        top_k: int = 3,
        rerank: bool = False,
        min_score: int = 0,
        run_id: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Complete RAG pipeline: retrieve documents and generate response

        Args:
            question: User question
            top_k: Number of documents to retrieve
            run_id: Optional run ID for tracing (auto-generated if not provided)

        Returns:
            Dictionary containing response and retrieved documents
        """
        # Generate run_id if not provided
        if run_id is None:
            run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hash(question) % 10000:04d}"

        # Reset traces for this query
        self.traces = []

        self.traces.append(
            TraceEvent(
                event_type="query_start",
                component="rag_system",
                data={
                    "run_id": run_id,
                    "question": question,
                    "question_length": len(question),
                    "top_k": top_k,
                    "total_documents": len(self.documents),
                },
            )
        )

        try:
            retrieved_docs = self.retrieve_documents(
                question, top_k, rerank=rerank, min_score=min_score
            )
            response = self.generate_response(
                question, top_k, rerank=rerank, min_score=min_score,
                temperature=temperature,
            )

            result = {"answer": response, "run_id": run_id}

            self.traces.append(
                TraceEvent(
                    event_type="query_complete",
                    component="rag_system",
                    data={
                        "run_id": run_id,
                        "success": True,
                        "response_length": len(response),
                        "num_retrieved": len(retrieved_docs),
                    },
                )
            )

            logs_path = self.export_traces_to_log(run_id, question, result)
            return {"answer": response, "run_id": run_id, "logs": logs_path}

        except Exception as e:
            self.traces.append(
                TraceEvent(
                    event_type="error",
                    component="rag_system",
                    data={"run_id": run_id, "operation": "query", "error": str(e)},
                )
            )

            # Return error result
            logs_path = self.export_traces_to_log(run_id, question, None)
            return {
                "answer": f"Error processing query: {str(e)}",
                "run_id": run_id,
                "logs": logs_path,
            }

    def export_traces_to_log(
        self,
        run_id: str,
        query: Optional[str] = None,
        result: Optional[Dict[str, Any]] = None,
    ):
        """Export traces to a log file with run_id"""
        timestamp = datetime.now().isoformat()
        log_filename = (
            f"rag_run_{run_id}_{timestamp.replace(':', '-').replace('.', '-')}.json"
        )
        log_filepath = os.path.join(self.logdir, log_filename)

        log_data = {
            "run_id": run_id,
            "timestamp": timestamp,
            "query": query,
            "result": result,
            "num_documents": len(self.documents),
            "traces": [asdict(trace) for trace in self.traces],
        }

        with open(log_filepath, "w", encoding="utf-8") as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)

        print(f"RAG traces exported to: {log_filepath}")
        return log_filepath


def default_rag_client(llm_client, logdir: str = "logs") -> ExampleRAG:
    """
    Create a default RAG client with OpenAI LLM and optional retriever.

    Args:
        retriever: Optional retriever instance (defaults to SimpleKeywordRetriever)
        logdir: Directory for trace logs
    Returns:
        ExampleRAG instance
    """
    retriever = SimpleKeywordRetriever()
    client = ExampleRAG(llm_client=llm_client, retriever=retriever, logdir=logdir)
    client.add_documents(DOCUMENTS)  # Add default documents
    return client


if __name__ == "__main__":
    from pathlib import Path
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent / ".env")
    api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("错误：未检测到 DEEPSEEK_API_KEY 或 OPENAI_API_KEY，请先检查 .env 配置。")
        raise SystemExit(1)

    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
    llm = OpenAI(api_key=api_key, base_url=base_url)
    rag_client = default_rag_client(llm_client=llm, logdir="evals/logs")

    query = "拉格是如何演奏的？"
    print(f"问题: {query}")
    response = rag_client.query(query, top_k=3)

    print("RAG 回答:", response["answer"])
    print(f"Trace 日志文件: {response['logs']}")
