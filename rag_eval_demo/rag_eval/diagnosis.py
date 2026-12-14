"""评测结果解读与工程结论诊断引擎（纯确定性逻辑，零 LLM 额外开销）

面向初学者的核心问题：
  “拿到 5 个指标分数和一张 A/B 对比表后，到底怎么看懂谁在拖后腿？怎么下结论？下一步改哪里？”

本模块提供两套确定性诊断：
  1. diagnose_single_eval / format_single_diagnosis：
     把单条问答的「端到端判分 + 检索层两指标 + 生成层两指标 + 规则覆盖率」组合成明确的故障画像与调优动作。
  2. build_sample_detail_table / diagnose_ab_comparison / format_ab_diagnosis：
     把 A/B 版本对比拆成「逐样本明细 + 分层归因 + 上线/迭代决策建议」。
"""

from typing import Any, Dict, List, Optional

from metrics_custom import _grams, split_key_points

REFUSAL_MARKERS = (
    "无法回答",
    "不能回答",
    "未检索到与问题相关的文档",
    "文档中没有关于",
    "文档中没有相关",
    "没有相关信息",
    "无相关信息",
    "未提及相关",
    "cannot answer",
    "no relevant information",
)


def _normalize_verdict(judge_verdict: Optional[str]) -> Optional[str]:
    if not judge_verdict:
        return None
    text = str(judge_verdict).strip().lower()
    if text == "pass" or "✅" in text or ("通过" in text and "不通过" not in text):
        return "pass"
    if text == "fail" or "❌" in text or "不通过" in text:
        return "fail"
    return None


def _get_metric_val(layers: Dict[str, Any], group: str, key: str) -> Optional[float]:
    item = (layers or {}).get(group, {}).get(key, {})
    val = item.get("value") if isinstance(item, dict) else None
    return float(val) if isinstance(val, (int, float)) else None


def is_refusal_answer(answer: str) -> bool:
    text = (answer or "").strip().lower()
    if not text:
        return False
    return any(marker in text for marker in REFUSAL_MARKERS)


def _fmt_score(val: Optional[float]) -> str:
    return "—（未算）" if val is None else f"{val:.2f}"


def _retrieval_upgrade_action(retriever_mode: Optional[str]) -> str:
    """按当前检索方式给出不同的召回优化建议（写死文案在混合模式下会自相矛盾）"""
    if retriever_mode == "向量语义":
        return (
            "当前已是「向量语义」检索（按语义相近匹配，换问法也能召回）：升级检索器的空间已用完，"
            "召回仍不足时优先调大 top-k，并确认知识库原文确实包含该信息——语义检索解决「换问法找不到」，"
            "解决不了「知识库没有」。"
        )
    if retriever_mode == "关键词+向量混合":
        return (
            "当前已是「关键词+向量混合」检索（字面命中与语义理解双保险）：检索器升级空间已用完，"
            "召回仍不足时优先调大 top-k、检查知识库覆盖，并确认页面底部嵌入模型状态是否就绪。"
        )
    return (
        "换个更聪明的找资料方式：现在的检索只认「问题里出现过的字」，换个问法就找不到资料。"
        "升级为按语义找——向量检索（Embedding，按意思相近匹配），或混合检索（BM25 + 向量，字面命中与语义理解双保险）。"
    )


def diagnose_single_eval(
    question: str,
    answer: str,
    contexts: List[str],
    layers: Dict[str, Any],
    rule_score: Optional[float] = None,
    judge_verdict: Optional[str] = None,
    retriever_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """根据单条样本的多维指标组合，给出确定性的故障定位与行动结论。"""
    cp = _get_metric_val(layers, "retrieval", "context_precision")
    cr = _get_metric_val(layers, "retrieval", "context_recall")
    fa = _get_metric_val(layers, "generation", "faithfulness")
    ar = _get_metric_val(layers, "generation", "answer_relevancy")
    verdict = _normalize_verdict(judge_verdict)
    refusal = is_refusal_answer(answer)

    # 检查 LLM 评委与确定性规则指标是否出现明显分歧
    has_disagreement = False
    disagreement_note = ""
    if verdict == "pass" and rule_score is not None and rule_score < 0.40:
        has_disagreement = True
        disagreement_note = (
            f"LLM 裁判判为【通过】，但确定性规则要点覆盖率仅 {rule_score:.2f}。"
            "常见原因：① 模型使用了同义改写（意思对了但字面词没撞上，规则太死）；"
            "② LLM 评委放水误判。建议人工抽查 1 眼该条回答与评委理由。"
        )
    elif verdict == "fail" and rule_score is not None and rule_score >= 0.75:
        has_disagreement = True
        disagreement_note = (
            f"规则字面要点覆盖率达 {rule_score:.2f}，但 LLM 裁判判为【不通过】。"
            "常见原因：回答虽然提到了关键词，但遗漏了某条硬性子要点，或语义方向相反。"
            "请重点核对评委理由与 grading_notes 是否写得过严。"
        )

    # 分层现状一句话读数（教小白每个数字在说什么）
    layer_readings = [
        (
            f"检索层：精确度 {_fmt_score(cp)}（找来的文档里有用占比）、"
            f"召回率 {_fmt_score(cr)}（标准答案所需信息找回来多少），"
            f"本次共喂给模型 {len(contexts or [])} 篇文档。"
        ),
        (
            f"生成层：忠实度 {_fmt_score(fa)}（回答是否有上下文依据、不瞎编）、"
            f"相关性 {_fmt_score(ar)}（回答是否正面回应问题）。"
        ),
        (
            f"结果核对：LLM 裁判 = {verdict or '未运行'}，"
            f"规则要点覆盖率 = {_fmt_score(rule_score)}。"
        ),
    ]

    # 按工程优先级匹配的 6 类诊断画像
    if refusal and verdict != "pass" and (rule_score is None or rule_score < 0.35):
        pattern = "uncovered_refusal"
        headline = "🛡️ 知识库未覆盖 · 模型诚实拒答（防幻觉防线工作正常）"
        conclusion = (
            "这次【不通过】属于良性信号：检索层没有找到能回答该问题的资料，模型严格遵守了“无依据就如实拒答、不瞎编”的底线，"
            "裁判也准确识别出回答未包含目标知识点。系统防线完全正常，不是模型坏了。"
        )
        next_actions = [
            "若该问题属于业务应该回答的范围：去【补充知识库文档】或检查文档切分/入库，不要改生成模型。",
            "若该问题本就是超纲测试题（负样本）：当前“诚实拒答”就是满分表现，可将该样本的评分标准改为“- 如实说明文档无相关信息，不编造”。",
        ]
    elif (not contexts and not refusal and (answer or "").strip()) or (
        fa is not None and fa < 0.60 and not refusal
    ):
        pattern = "hallucination_risk"
        headline = "🚨 高危幻觉风险：模型在脱离检索上下文编造内容"
        conclusion = (
            f"忠实度偏低（{_fmt_score(fa)}）或无上下文却强行作答，说明模型没有严格受限于检索文档，"
            "用自身预训练记忆“脑补”了文档里没有的说法。这是 RAG 上线前必须拦截的一号风险。"
        )
        next_actions = [
            "优先收紧生成 System Prompt：明确要求“仅依据给定文档回答，文档未提及的内容一律回答无法确认”。",
            "调低生成模型的 temperature（如设为 0~0.2），减少自由发挥。",
            "检查检索回来的文档是否混入了容易误导模型的噪声段落。",
        ]
    elif cr is not None and cr < 0.70 and (fa is None or fa >= 0.65):
        pattern = "retrieval_bottleneck"
        headline = "🔍 瓶颈定位在【检索召回不足】：生成很稳，但关键资料没找全"
        conclusion = (
            f"生成层忠实度（{_fmt_score(fa)}）表现正常，说明模型没有乱编；"
            f"但检索召回率仅 {_fmt_score(cr)}，属于“巧妇难为无米之炊”——资料没喂全，换再贵的大模型也没用。"
        )
        next_actions = [
            "优先调大检索 top-k（例如从 1 调到 3~5），看召回率是否立刻回升。",
            _retrieval_upgrade_action(retriever_mode),
            "检查知识库分块（Chunking）是否把同一知识点的上下文切碎了。",
        ]
    elif cp is not None and cp < 0.70 and (cr is None or cr >= 0.70) and (fa is None or fa >= 0.65):
        pattern = "retrieval_noise"
        headline = "🧹 瓶颈定位在【检索排序与噪声】：资料找全了，但混入太多无关文档"
        conclusion = (
            f"检索召回率（{_fmt_score(cr)}）已达标，但上下文精确度仅 {_fmt_score(cp)}，"
            "说明真正有用的文档排得靠后，或者 top-k 太大塞进了无关陪跑文档（既浪费 Token 又容易干扰生成）。"
        )
        next_actions = [
            "在检索后增加一层重排器（Reranker），把最相关的文档顶到第 1 位——本项目可在 Tab ① 勾选「启用向量重排」亲手对比效果（只改顺序不增减候选，Recall 不变、Context Precision 提升）；真实大规模知识库收益更大。",
            "适当调小 top-k 或增加命中数过滤，剔除低分陪跑文档——本项目可在 Tab ① 拖动「命中数过滤」滑杆（0 = 不过滤）或调小 top-k 亲手体验「精确度涨、召回率跌」的跷跷板。",
        ]
    elif (
        (ar is not None and ar < 0.65)
        or verdict == "fail"
        or (rule_score is not None and rule_score < 0.50 and verdict is None)
    ):
        pattern = "generation_or_rubric_gap"
        headline = "✍️ 瓶颈定位在【生成切题度 / 评分标准对齐】：资料到了但没答到点上"
        conclusion = (
            "检索层没有明显短板、模型也没有严重幻觉，但回答未能满足问题焦点或评分标准（grading_notes）。"
            "只可能是两件事之一：① 生成 Prompt 没引导模型把关键点说全；② 评分标准本身写进了知识库里根本没有的苛刻要求。"
        )
        next_actions = [
            "先核对 grading_notes：确认每条评分要点在知识库原文里确实有据可查（排除“标准写歪”）。",
            "优化生成 Prompt 的回答结构要求（如要求分点完整覆盖文档中的方式/条件），避免模型概括过度漏掉细节。",
        ]
    else:
        pattern = "healthy"
        headline = "✅ 全链路表现健康：检索找得准、生成答得稳"
        if cp is None and cr is None:
            conclusion = (
                "生成层忠实度与相关性均处于健康区间（当前未提供参考答案 reference，因此跳过了检索层两项指标）。"
                "整体回答切题且有上下文支撑。"
            )
        else:
            conclusion = (
                "检索层（精确度/召回率）与生成层（忠实度/相关性）均处于健康区间（≥0.70），"
                "说明当前“知识库 + 检索策略 + 生成 Prompt”在这条样本上配合良好。"
            )
        next_actions = [
            "可将该样本沉淀进黄金回归测试集（Golden Dataset），作为后续修改代码时的防退化基线。",
            "单条通过不代表全局过关：继续前往 Tab ③ 用 @experiment 跑多样本 A/B 批量对比，验证统计稳定性。",
        ]

    return {
        "question": question,
        "pattern": pattern,
        "headline": headline,
        "layer_readings": layer_readings,
        "conclusion": conclusion,
        "next_actions": next_actions,
        "has_disagreement": has_disagreement,
        "disagreement_note": disagreement_note,
    }


def format_single_diagnosis(diag: Dict[str, Any]) -> str:
    """将单条诊断字典渲染为小白易读的 Markdown 结论卡。"""
    lines = [
        f"### 🩺 自动诊断结论：{diag['headline']}",
        "",
        "**1️⃣ 先读数据（三层信号分别在说什么）**",
    ]
    for item in diag.get("layer_readings", []):
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "**2️⃣ 怎么下结论（根因归属）**",
            f"- {diag['conclusion']}",
        ]
    )

    if diag.get("has_disagreement") and diag.get("disagreement_note"):
        lines.extend(
            [
                "",
                f"> ⚠️ **裁判 vs 规则分歧提醒**：{diag['disagreement_note']}",
            ]
        )

    lines.extend(["", "**3️⃣ 下一步行动建议（按优先级）**"])
    for idx, act in enumerate(diag.get("next_actions", []), 1):
        lines.append(f"{idx}. {act}")

    return "\n".join(lines)


def _mean_valid(values: List[Optional[float]]) -> Optional[float]:
    nums = [float(v) for v in values if isinstance(v, (int, float))]
    return (sum(nums) / len(nums)) if nums else None


def _short_cell(va: Optional[float], vb: Optional[float]) -> str:
    sa = "—" if va is None else f"{va:.2f}"
    sb = "—" if vb is None else f"{vb:.2f}"
    if va is None or vb is None:
        return f"{sa} → {sb}"
    diff = vb - va
    if diff > 0.02:
        return f"{sa} → **{sb}** (▲+{diff:.2f})"
    if diff < -0.02:
        return f"{sa} → {sb} (▼{diff:.2f})"
    return f"{sa} → {sb} (＝)"


def _miss_detail(hit: set, point_grams: set) -> str:
    """把「命中/没命中哪些字」翻译成小白能读懂的短语。"""
    h, n = len(hit), len(point_grams)
    if h == 0:
        return "一片都没撞上"
    if h == n:
        return "全部撞中"
    missed = sorted(point_grams - hit)
    shown = "、".join(missed[:3])
    more = "…" if len(missed) > 3 else ""
    return f"缺「{shown}{more}」"


def _rule_coverage_explain_cell(ra: Dict[str, Any], rb: Dict[str, Any]) -> str:
    """规则覆盖率「怎么算的」一格：写清要点原文 + 切片数 + A/B 各撞中几片、缺哪些片。

    这是 5 项指标里唯一零 LLM、可逐字复现的一列——把 0.08 → 1.00 的分子分母直接摊开。
    缺评分标准或回答时回退为占位符，不影响旧数据渲染。
    """
    notes = (ra.get("grading_notes") or rb.get("grading_notes") or "").strip()
    if not notes:
        return "—"
    points = split_key_points(notes)
    if not points:
        return "—"
    grams_a = _grams(ra.get("answer") or "")
    grams_b = _grams(rb.get("answer") or "")
    segs: List[str] = []
    for idx, point in enumerate(points, 1):
        point_grams = _grams(point)
        if not point_grams:
            continue
        hit_a, hit_b = point_grams & grams_a, point_grams & grams_b
        n = len(point_grams)
        name = "评分要点" if len(points) == 1 else f"要点{idx}"
        segs.append(
            f"{name}「{point}」按每 2 字切成 {n} 片："
            f"A 撞中 {len(hit_a)}/{n}（{_miss_detail(hit_a, point_grams)}）、"
            f"B 撞中 {len(hit_b)}/{n}（{_miss_detail(hit_b, point_grams)}）"
        )
    return "；".join(segs) if segs else "—"


def _align_ab_pairs(
    rows_a: List[Dict[str, Any]], rows_b: List[Dict[str, Any]]
) -> List[tuple]:
    """按样本 question 对齐 A/B 结果行，避免 @experiment 异步完成顺序不一致导致错位。"""
    unused_b = list(rows_b)
    pairs: List[tuple] = []
    for idx, ra in enumerate(rows_a):
        qa = ra.get("question")
        match_pos = None
        if qa is not None:
            for j, rb in enumerate(unused_b):
                if rb.get("question") == qa:
                    match_pos = j
                    break
        if match_pos is None and unused_b:
            match_pos = 0
        if match_pos is not None:
            pairs.append((ra, unused_b.pop(match_pos)))
    return pairs


def _parse_doc_labels(raw: Any) -> List[str]:
    """把 CSV / 行字典里的文档短标签字段解析为列表（兼容字符串与列表）。"""
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    text = str(raw).strip()
    if not text or text in ("nan", "None", "—", "（无）"):
        return []
    return [part.strip() for part in text.split("、") if part.strip()]


def _format_retrieval_change(ra: Dict[str, Any], rb: Dict[str, Any]) -> str:
    """把 A→B 的检索结果变化翻译成小白一眼能看懂的人话（保留 `A → B 篇` 前缀）。"""
    ca, cb = int(ra.get("n_contexts", 0) or 0), int(rb.get("n_contexts", 0) or 0)
    prefix = f"{ca} → {cb} 篇"
    la = _parse_doc_labels(ra.get("retrieved_doc_labels"))
    lb = _parse_doc_labels(rb.get("retrieved_doc_labels"))

    # 兼容未携带标签字段的旧数据或精简单测
    if "retrieved_doc_labels" not in ra and "retrieved_doc_labels" not in rb:
        return prefix

    if not la and not lb:
        return f"{prefix}（均未找到相关文档）"
    if la == lb:
        joined = "」「".join(la)
        return f"{prefix}（无变化，均找到「{joined}」）"

    added = [x for x in lb if x not in la]
    removed = [x for x in la if x not in lb]
    parts: List[str] = []
    if la:
        parts.append(f"原「{'」「'.join(la)}」")
    else:
        parts.append("原未命中")
    if added:
        parts.append(f"新增「{'」「'.join(added)}」")
    if removed:
        parts.append(f"减少「{'」「'.join(removed)}」")
    if not added and not removed:
        parts.append(f"顺序变为「{'」「'.join(lb)}」")
    return f"{prefix}：{'，'.join(parts)}"


def build_sample_detail_table(
    results: Dict[str, List[Dict[str, Any]]], configs: List[Dict[str, Any]]
) -> str:
    """渲染 A/B 实验的逐样本明细表，防止平均值掩盖单样本真实变化。"""
    if len(configs) < 2:
        return ""
    a, b = configs[0], configs[1]
    pairs = _align_ab_pairs(results.get(a["id"], []), results.get(b["id"], []))
    if not pairs:
        return ""

    # 第一层 ↔ 第二层 的桥梁：第一层每格 = 本表同一列（同一配置）各行分数的平均，
    # 现场用忠实度按 A/B 两列各算一次给小白看
    bridge = ""
    fa_a_vals = [p[0].get("faithfulness") for p in pairs]
    fa_b_vals = [p[1].get("faithfulness") for p in pairs]
    if fa_a_vals and all(isinstance(v, (int, float)) for v in fa_a_vals + fa_b_vals):
        a_mean = sum(fa_a_vals) / len(fa_a_vals)
        b_mean = sum(fa_b_vals) / len(fa_b_vals)
        a_txt = "、".join(f"{v:.2f}" for v in fa_a_vals)
        b_txt = "、".join(f"{v:.2f}" for v in fa_b_vals)
        bridge = (
            f"**和第一层均值表的关系**：第一层每一格 = 本表同一列（同一配置）各行分数的平均。"
            f"例如忠实度：A 列 = 本表 A 的 {len(pairs)} 行（{a_txt}）的平均 = {a_mean:.2f}，"
            f"正是第一层 A 那格；B 列 = {len(pairs)} 行（{b_txt}）的平均 = {b_mean:.2f}，"
            f"正是第一层 B 那格。"
        )

    lines = [
        "#### 🔎 第二层：逐样本明细拆解（排障永远先看明细，别被平均分骗了）",
        "",
    ]
    if bridge:
        lines += [bridge, ""]
    lines += [
        f"| # | 样本问题 | 检索结果变化 ({a['id']}→{b['id']}) | 精确度 Precision | 召回率 Recall | 忠实度 Faithfulness | 相关性 Relevancy | 规则覆盖率 | 单条变化解读 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    rule_calc_notes: List[str] = []
    for idx, (ra, rb) in enumerate(pairs, 1):
        q = str(ra.get("question", ""))
        q_short = q if len(q) <= 16 else (q[:15] + "…")
        ca, cb = ra.get("n_contexts", 0), rb.get("n_contexts", 0)
        retrieval_change = _format_retrieval_change(ra, rb)
        cp_a, cp_b = ra.get("context_precision"), rb.get("context_precision")
        cr_a, cr_b = ra.get("context_recall"), rb.get("context_recall")
        fa_a, fa_b = ra.get("faithfulness"), rb.get("faithfulness")
        ar_a, ar_b = ra.get("answer_relevancy"), rb.get("answer_relevancy")
        ru_a, ru_b = ra.get("keypoint_coverage"), rb.get("keypoint_coverage")
        rule_calc = _rule_coverage_explain_cell(ra, rb)
        if rule_calc != "—":
            rule_calc_notes.append(f"- **#{idx} {q_short}**：{rule_calc}")

        if ca == cb:
            if (cr_b is not None and cr_b == 0.0) and (ru_b is not None and ru_b < 0.2):
                note = "超纲/无匹配样本（两配置均拒答，拉低绝对均值但属正常防线）"
            else:
                note = f"仅命中 {ca} 篇文档，不受 top-k 改动影响（稀释均值差异）"
        elif isinstance(ru_a, (int, float)) and isinstance(ru_b, (int, float)) and (ru_b - ru_a) > 0.1:
            note = "多召回关键文档 → 直接带动下游回答覆盖率大幅提升"
        elif (
            isinstance(cr_a, (int, float))
            and isinstance(cr_b, (int, float))
            and (cr_b - cr_a) > 0.05
            and isinstance(cp_a, (int, float))
            and isinstance(cp_b, (int, float))
            and (cp_b - cp_a) < -0.05
        ):
            note = "经典跷跷板：多找回资料让召回率上涨，但混入陪跑文档拉低了精确度"
        elif isinstance(cr_a, (int, float)) and isinstance(cr_b, (int, float)) and (cr_b - cr_a) > 0.05:
            note = "检索召回率提升，给生成层补充了有效上下文"
        elif isinstance(cp_a, (int, float)) and isinstance(cp_b, (int, float)) and (cp_b - cp_a) < -0.05:
            note = "新增文档多为陪跑噪声，精确度下降（说明 top-k 不是越大越好）"
        elif isinstance(fa_a, (int, float)) and isinstance(fa_b, (int, float)) and (fa_b - fa_a) < -0.15:
            note = "多召回文档引入了噪声，导致忠实度回落"
        else:
            note = "检索篇数变化，但核心得分基本持平（±0.1 内属评委正常波动）"

        lines.append(
            f"| {idx} | {q_short} | {retrieval_change} | {_short_cell(cp_a, cp_b)} | {_short_cell(cr_a, cr_b)} | "
            f"{_short_cell(fa_a, fa_b)} | {_short_cell(ar_a, ar_b)} | {_short_cell(ru_a, ru_b)} | {note} |"
        )

    if rule_calc_notes:
        lines += [
            "",
            "<details>",
            "<summary>🔍 选看：展开查看「规则覆盖率」逐题 2-gram 算术拆解（零 LLM、可逐字复现）</summary>",
            "",
            *rule_calc_notes,
            "",
            "</details>",
        ]

    lines += [
        "",
        "**🧮 分数从哪来（按列一句话）**",
        "- **检索结果变化**：展示调大 top-k 后「原先找到哪些主题文档 → 新增了哪些主题文档」。如果新增的正好是回答需要的文档，**召回率 Recall** 会涨；如果新增的是无关陪跑文档，**精确度 Precision** 就会被拉低。",
        "- **精确度 Precision / 召回率 Recall**：精确度看「找来的文档里有用的排得靠不靠前、噪声多不多」，召回率看「参考答案需要的关键信息找全了没有」——两者常呈跷跷板关系，±0.02 内浮动属裁判正常抖动。",
        "- **忠实度 / 相关性**：忠实度 = 裁判把「回答」拆成一句句陈述、数有上下文依据的占比；相关性 = 嵌入模型量「回答与问题」的语义贴合度。",
        "- **规则覆盖率（唯一可逐字复现）**：把评分要点按每 2 字滑窗切片，数回答撞中了多少片再算占比（点击上方折叠区可查看每题的精确分子分母）。",
    ]
    return "\n".join(lines)


def diagnose_ab_comparison(
    results: Dict[str, List[Dict[str, Any]]], configs: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """对 A/B 实验结果做分层归因，并输出工程准入/迭代决策。"""
    a, b = configs[0], configs[1]
    rows_a = results.get(a["id"], [])
    rows_b = results.get(b["id"], [])
    pairs = _align_ab_pairs(rows_a, rows_b)
    n = len(pairs)
    aligned_a = [p[0] for p in pairs]
    aligned_b = [p[1] for p in pairs]

    keys = (
        "context_precision",
        "context_recall",
        "faithfulness",
        "answer_relevancy",
        "keypoint_coverage",
    )
    deltas: Dict[str, Optional[float]] = {}
    improved_count = 0
    declined_count = 0
    for k in keys:
        va = _mean_valid([r.get(k) for r in aligned_a])
        vb = _mean_valid([r.get(k) for r in aligned_b])
        if va is None or vb is None:
            deltas[k] = None
            continue
        d = vb - va
        deltas[k] = d
        if d > 0.02:
            improved_count += 1
        elif d < -0.02:
            declined_count += 1

    diluted_count = sum(
        1 for ra, rb in pairs if ra.get("n_contexts") == rb.get("n_contexts")
    )

    ret_deltas = [
        d for d in (deltas.get("context_precision"), deltas.get("context_recall")) if d is not None
    ]
    gen_deltas = [
        d for d in (deltas.get("faithfulness"), deltas.get("answer_relevancy")) if d is not None
    ]
    ret_avg_delta = (sum(ret_deltas) / len(ret_deltas)) if ret_deltas else 0.0
    gen_avg_delta = (sum(gen_deltas) / len(gen_deltas)) if gen_deltas else 0.0
    rule_delta = deltas.get("keypoint_coverage") or 0.0
    faith_delta = deltas.get("faithfulness") or 0.0

    # 分层归因判断
    if ret_avg_delta > 0.05 and (rule_delta > 0.05 or gen_avg_delta > 0.05):
        attribution = (
            f"检索层先行改善（平均 +{ret_avg_delta:.2f}），并同步带动确定性规则覆盖率（+{rule_delta:.2f}）"
            f"与生成层指标上涨 —— 铁证表明此前系统的瓶颈在【检索召回不足】，调大检索范围命中了真病灶。"
        )
    elif ret_avg_delta > 0.05 and faith_delta < -0.12:
        attribution = (
            f"检索层召回虽然上升（+{ret_avg_delta:.2f}），但生成忠实度下跌（{faith_delta:.2f}）——"
            "说明多塞进来的文档混入了干扰噪声，下一步需要加 Rerank 重排或收紧生成提示词。"
        )
    elif abs(ret_avg_delta) <= 0.02 and abs(rule_delta) <= 0.02:
        attribution = (
            "检索层与确定性规则指标均无实质变化，仅有个别 LLM 指标在 ±0.10 区间轻微浮动 ——"
            "这属于 LLM 裁判的固有随机抖动，说明当前改动的参数并不是系统瓶颈。"
        )
    else:
        attribution = (
            f"检索层平均变化 {ret_avg_delta:+.2f}，生成层平均变化 {gen_avg_delta:+.2f}，"
            f"零抖动规则指标变化 {rule_delta:+.2f}。"
        )

    # 工程准入决策
    if (improved_count >= 3 and rule_delta >= 0.0) or (improved_count >= 2 and rule_delta > 0.10):
        decision = "recommend_b"
        verdict_title = f"✅ 工程决策：推荐采纳【{b['label']}】（有效改进）"
        next_step = (
            f"确定性规则指标与多数分层指标同向提升（{improved_count} 升 / {declined_count} 降），"
            f"可以采纳 {b['label']} 作为新基线；若要上生产环境，建议扩充到 30～50 条业务样本并连跑 2～3 次确认均值稳定。"
        )
    elif declined_count >= 3 or (rule_delta < -0.05 and declined_count >= 2):
        decision = "keep_a"
        verdict_title = f"⛔ 工程决策：保留【{a['label']}】，回滚或重调【{b['label']}】（发生退化）"
        next_step = (
            f"{b['label']} 在 {declined_count} 项指标上出现回退，不建议切换；"
            "请结合上方「逐样本明细」定位掉分最严重的那条样本，打开其 Trace JSON 排查原因。"
        )
    else:
        decision = "inconclusive"
        verdict_title = "⚖️ 工程决策：两套配置差异不显著（维持原配置或换方向优化）"
        next_step = (
            "指标涨跌互现或幅度落在 LLM 评委 ±0.10 抖动带内，说明当前改动的参数没有触及核心瓶颈；"
            "建议保持简单配置，转去优化知识库覆盖度、向量检索或生成提示词。"
        )

    return {
        "decision": decision,
        "verdict_title": verdict_title,
        "attribution": attribution,
        "next_step": next_step,
        "improved_count": improved_count,
        "declined_count": declined_count,
        "diluted_count": diluted_count,
        "total_samples": n,
        "deltas": deltas,
    }


def format_ab_diagnosis(ab_diag: Dict[str, Any]) -> str:
    """将 A/B 诊断结果格式化为小白友好的『三步读表下结论』卡片。"""
    lines = [
        "#### 🩺 第三层：怎么看这张对比表并下工程结论？（三步读表法）",
        "",
        f"1. **看大盘方向与零抖动锚点**：5 项评分指标共 **{ab_diag['improved_count']} 项上升、{ab_diag['declined_count']} 项下降**；"
        f"其中不受 LLM 随机性影响的「规则要点覆盖率」变化 **{(ab_diag['deltas'].get('keypoint_coverage') or 0.0):+.2f}**"
        "（只要它与多数 LLM 指标同向，就能排除“评委手抖”导致的假象）。",
        f"2. **看分层归因（到底哪一层立功/背锅）**：{ab_diag['attribution']}",
    ]
    if ab_diag.get("diluted_count"):
        lines.append(
            f"   - *稀释效应提醒*：共有 **{ab_diag['diluted_count']}/{ab_diag['total_samples']} 条样本**在两套配置下检索到的文档篇数完全一致，"
            "它们会冲淡平均分涨幅——所以工程汇报时一定要同时给上面那张「逐样本明细表」。"
        )
    lines.extend(
        [
            f"3. **{ab_diag['verdict_title']}**：{ab_diag['next_step']}",
        ]
    )
    return "\n".join(lines)
