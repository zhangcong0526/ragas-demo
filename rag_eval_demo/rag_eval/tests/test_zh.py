"""汉化后全链路验证：跑 4 个内置样本，检查判分解析与中文理由。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app  # noqa: E402  (仅导入，不 launch)

for i, (q, notes, ref, expect) in enumerate(app.SAMPLE_CASES, 1):
    answer, docs, score, zh, log, state = app.run_rag_and_eval(q, notes, 3)
    lines = [l for l in score.split("\n") if l.strip()]
    verdict = lines[0] if lines else "(空)"
    reason = lines[1] if len(lines) > 1 else "(无理由)"
    print(f"样本{i} | 预期: {expect}")
    print(f"  判分: {verdict}")
    print(f"  理由: {reason[:100]}")
    print(f"  RAG回答: {answer[:70]}...")
    print()
