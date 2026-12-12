"""自定义指标（P0-b）：继承 ragas BaseMetric 的确定性规则指标

为什么需要它 —— 与 LLM-as-judge 形成对照：
  DiscreteMetric（LLM 判分）：贵、慢、有波动，但能理解语义，适合"回答质量"这类模糊判断
  KeyPointCoverageMetric（本文件）：免费、<1ms、完全可复现，适合"要点是否覆盖"这类可枚举判断

AI 测试的实务判断：能用确定性断言的地方就不要用 LLM 判分——
规则指标当"门禁"（每次提交都跑，快且不会漂），LLM 指标当"体检"（发版前跑，看质量趋势）。

实现要点（对应 ragas collections 的指标契约）：
  - 继承 BaseMetric，自动获得 ascore / abatch_score / score / batch_score 四件套
  - allowed_values=(0,1) 由基类做范围校验，越界直接报错
  - 返回 MetricResult(value, reason)，reason 会被 UI 直接展示
"""

import re
from typing import Dict, List

from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.result import MetricResult

# 高频虚词 2-gram：从匹配中剔除，避免"需要""可以"这类泛词把覆盖率抬高
_STOP_GRAMS = {
    "可以", "需要", "进行", "的是", "以及", "或者", "也可", "以使", "这个", "那个",
    "一个", "我们", "他们", "的是", "在于", "并且", "如果", "因为", "所以", "就是",
    "提供", "包含", "包括", "如下", "以上", "注意", "例如", "the", "and", "for",
    "with", "that", "this", "from", "are", "was", "has", "have",
}


def _grams(text: str) -> set:
    """把文本切成可比较的最小单元：英文按词、中文按 2 字滑窗（无需分词器）"""
    text = (text or "").lower()
    grams = set()
    for token in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text):
        if token[0].isascii():
            if len(token) > 1:
                grams.add(token)
        elif len(token) == 1:
            grams.add(token)
        else:
            grams.update(token[i : i + 2] for i in range(len(token) - 1))
    return {g for g in grams if g not in _STOP_GRAMS}


def split_key_points(grading_notes: str) -> List[str]:
    """把 grading_notes 拆成要点列表

    支持四种写法（演示里常见）：
      行首 "- xxx"（多行列表）
      同行 " - xxx"（前后带空格的连字符，避免破坏 top-k / pass-fail 这类词）
      汉字之间的连字符（如「即兴发挥-必须由三人合奏」，两侧空格可有可无——
        小白手输常漏空格，静默合并成一条会产生误导性的单要点分数）
      分号 / 换行分隔
    """
    notes = (grading_notes or "").strip()
    if not notes:
        return []
    parts = re.split(
        r"(?:^|[\n；;])\s*[-•*]\s+"
        r"|\s+[-•*]\s+"
        r"|(?<=[\u4e00-\u9fff])\s*[-•*]\s*(?=[\u4e00-\u9fff])"
        r"|\n|；|;",
        notes,
    )
    points = [p.strip(" -•*\t") for p in parts]
    return [p for p in points if len(p) >= 2]


class KeyPointCoverageMetric(BaseMetric):
    """关键要点覆盖率（确定性指标，不调用 LLM）

    score = 每个要点被回答覆盖的比例的均值
      要点 i 的覆盖率 = 回答命中该要点的 2-gram 数 / 该要点的 2-gram 总数

    为什么用均值而不是"全中才算过"：均值能体现"覆盖了 2/3 要点"的渐进差异，
    更适合做回归门禁的阈值判断（比如要求 >= 0.7）。
    """

    def __init__(self, name: str = "keypoint_coverage", **kwargs) -> None:
        super().__init__(name=name, allowed_values=(0.0, 1.0), **kwargs)

    async def ascore(self, response: str, grading_notes: str) -> MetricResult:
        points = split_key_points(grading_notes)
        if not points:
            return MetricResult(value=0.0, reason="评分标准为空，无法计算覆盖率")

        answer_grams = _grams(response)
        details: List[str] = []
        ratios: List[float] = []

        for idx, point in enumerate(points, 1):
            point_grams = _grams(point)
            if not point_grams:
                continue
            hit = point_grams & answer_grams
            ratio = len(hit) / len(point_grams)
            ratios.append(ratio)
            mark = "✅" if ratio >= 0.6 else ("🟡" if ratio >= 0.3 else "❌")
            details.append(f"{mark} 要点{idx} {ratio:.0%}：{point[:32]}")

        if not ratios:
            return MetricResult(value=0.0, reason="要点提取为空")

        value = sum(ratios) / len(ratios)
        reason = f"覆盖 {len(ratios)} 个要点，均值 {value:.2f}｜" + "；".join(details)
        return MetricResult(value=round(value, 4), reason=reason)


def point_detail(response: str, grading_notes: str) -> Dict[str, object]:
    """供 UI 展示：逐要点命中情况（同步版，纯规则计算）"""
    points = split_key_points(grading_notes)
    answer_grams = _grams(response or "")
    rows = []
    for idx, point in enumerate(points, 1):
        pg = _grams(point)
        ratio = len(pg & answer_grams) / len(pg) if pg else 0.0
        rows.append({"index": idx, "point": point, "ratio": ratio})
    avg = sum(r["ratio"] for r in rows) / len(rows) if rows else 0.0
    return {"points": rows, "value": avg}


if __name__ == "__main__":
    # 自测：不需要任何 API Key
    notes = "- 演奏需要在既定结构内进行即兴发挥 - 可以用乐器演奏，也可以人声吟唱"
    full = "拉格的演奏需要在既定结构内进行即兴发挥，也可以用各种乐器演奏或人声吟唱。"
    half = "拉格的演奏需要在既定结构内进行即兴发挥。"
    empty = "知识库中未检索到相关文档。"

    m = KeyPointCoverageMetric()
    for label, ans in (("完整回答", full), ("只覆盖一个要点", half), ("拒答", empty)):
        r = m.score(response=ans, grading_notes=notes)
        print(f"{label}: {r.value:.2f} | {r.reason}")
    print("\n批量计算（batch_score）:")
    print(m.batch_score([
        {"response": full, "grading_notes": notes},
        {"response": empty, "grading_notes": notes},
    ]))
