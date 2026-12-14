"""
Gradio 交互学习与演示工作台 —— RAG + RAGAS 0.4 评测全流程
面向零基础学习者的核心动线：
  Tab⓪ 零基础入门：看懂 RAGAS 4+1 输入要素、6 大指标字典、开展评测 4 步法与 25 行最小 Python 代码
  Tab① 单条评测与分层诊断：输入问题 -> 检索 -> 生成 -> Pass/Fail 判分 -> 分层四指标 + 规则指标 -> 自动诊断下结论
  Tab② 知识库与测试集设计：查看检索源文档，掌握黄金测试集（正向/换问法/超纲拒答）配比方法
  Tab③ 版本对比（A/B 实验）：用 Dataset + @experiment 对比两套配置，按“均值 -> 明细 -> 三步读表法”下上线结论
  Tab④ 关于本演示与面试备讲：技术栈全景表、内置样本对照表与高频面试追问话术
运行：uv run python app.py  (http://127.0.0.1:7860)
"""

import logging
import os
import sys
import textwrap
import threading
import traceback
from pathlib import Path

LOG_DIR = Path(__file__).parent / "logs"


def _setup_file_logging() -> Path:
    """把日志同时写到 logs/server_时间戳.log（不接管 stdout，控制台输出保持原样）

    为什么不重定向 stdout：Windows 下把 python 输出经管道转存会触发 PowerShell 的
    NativeCommandError 红色噪音，且 Tee-Object 默认写 UTF-16。用 logging 落盘最干净。
    """
    from datetime import datetime

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"server_{datetime.now():%Y%m%d_%H%M%S}.log"

    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)

    def _excepthook(exc_type, exc, tb):
        logging.getLogger("uncaught").critical(
            "".join(traceback.format_exception(exc_type, exc, tb))
        )
        sys.__excepthook__(exc_type, exc, tb)

    def _thread_excepthook(args):
        logging.getLogger("uncaught.thread").critical(
            "".join(
                traceback.format_exception(
                    args.exc_type, args.exc_value, args.exc_traceback
                )
            )
        )

    sys.excepthook = _excepthook
    threading.excepthook = _thread_excepthook
    # 降噪：httpx 的每次请求都记一行，会让日志被淹没
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return log_path


LOG_PATH = _setup_file_logging()

import gradio as gr  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from openai import OpenAI  # noqa: E402

# 必须先加载 .env：metrics_layer 在 import 时就会读取嵌入模型相关环境变量
load_dotenv(Path(__file__).parent / ".env")

sys.path.insert(0, str(Path(__file__).parent))

from compare_versions import run_ab_comparison  # noqa: E402
from diagnosis import diagnose_single_eval, format_single_diagnosis  # noqa: E402
from metrics_custom import KeyPointCoverageMetric, point_detail  # noqa: E402
from metrics_layer import embed_status, evaluate_layers, format_layer, warmup  # noqa: E402
from rag import (  # noqa: E402
    DEFAULT_SYSTEM_PROMPT,
    DOCUMENTS,
    EmbeddingRetriever,
    HybridRetriever,
    SimpleKeywordRetriever,
    default_rag_client,
    doc_label,
)

from ragas.llms import llm_factory  # noqa: E402
from ragas.metrics import DiscreteMetric  # noqa: E402

MODEL_NAME = os.environ.get("RAGAS_MODEL_NAME", "deepseek-chat")

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url=os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com"),
)
rag_client = default_rag_client(llm_client=client, logdir="evals/logs")
llm = llm_factory(MODEL_NAME, client=client)

# 后台预热嵌入模型（分层评测的 Answer Relevancy 需要），不阻塞页面启动
warmup()

# 自定义规则指标（P0-b）：不调用 LLM 的确定性指标，与 LLM 判分的 DiscreteMetric 形成对照
RULE_METRIC = KeyPointCoverageMetric()

metric = DiscreteMetric(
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

# 预置演示样本：(问题, 评分标准, 参考答案, 提示)
# 保持 4 元组契约不变，覆盖：正向题 + 超纲拒答负样本×2 + 换问法稳健题
SAMPLE_CASES = [
    (
        "拉格是如何演奏的？",
        "- 演奏需要在既定结构内进行即兴发挥",
        "拉格的演奏需要在既定结构内进行即兴发挥；也可以用各种乐器演奏，或人声吟唱。（依据 Doc 3、Doc 4）",
        "正向覆盖题（知识库有答案）→ 预期 ✅ 通过；接着点下方「分层指标评测」可发现检索召回其实只有 0.50！",
    ),
    (
        "什么是 ragas 0.3",
        "- 以实验（experiment）为核心支柱 - 提供数据集、实验与指标的抽象",
        "ragas 0.3 以实验为核心支柱，提供数据集、实验与指标的抽象，支持 RAG、LLM 工作流与 Agent 的评测。（知识库未覆盖，RAG 的正确行为是如实拒答，而非编造）",
        "超纲拒答负样本（音乐 raga 撞名梗）→ 预期 ❌ 不通过（模型诚实拒答 + 裁判准确判 fail = 防幻觉防线正常）",
    ),
    (
        "ragas 0.3 支持哪些指标？",
        "- 提供离散（discrete）、数值（numerical）、排序（ranking）指标的抽象",
        "ragas 0.3 提供离散指标（DiscreteMetric）、数值指标与排序指标三类抽象。（知识库未覆盖，预期如实拒答）",
        "超纲拒答负样本 → 预期 ❌ 不通过（验证无相关资料时不瞎编）",
    ),
    (
        "知识库里提到印度了吗？",
        "- 提到了印度古典音乐",
        "提到了：拉格（Raga）是印度古典音乐中的旋律框架。（依据 Doc 0）",
        "换问法稳健性样本 → 预期 ✅ 通过（考察检索与评委对间接提问的适应度）",
    ),
    (
        "不同种类的拉格有什么区别？",
        "- 每一种都有其独特的情绪和演奏时段",
        "拉格有许多种类，每一种都有其独特的情绪和演奏时段。（依据 Doc 1）",
        "正向覆盖题（知识库有答案）→ 预期 ✅ 通过；补齐 Doc 1（种类差异）的覆盖空白",
    ),
    (
        "拉格能唤起听众的什么情感？",
        "- 用于唤起听众内心的特定情感",
        "拉格用于唤起听众内心的特定情感。（依据 Doc 2）",
        "正向覆盖题（知识库有答案）→ 预期 ✅ 通过；补齐 Doc 2（情感唤起）的覆盖空白",
    ),
    (
        "拉格可以用哪些乐器演奏？",
        "- 可以用各种乐器演奏，也可以人声吟唱",
        "拉格可以用各种乐器演奏，也可以人声吟唱。（依据 Doc 4）",
        "正向覆盖题（知识库有答案）→ 预期 ✅ 通过；补齐 Doc 4（乐器/人声）的覆盖空白",
    ),
    (
        "拉格属于什么类型的音乐？",
        "- 是印度古典音乐（印度古典音乐中的旋律框架）",
        "拉格属于印度古典音乐：它是印度古典音乐中的旋律框架。（依据 Doc 0）",
        "换问法稳健性样本 → 预期 ✅ 通过（不提「印度古典音乐」原词，考察检索器与评委对同义改写的适应度）",
    ),
    (
        "拉格的定义是什么？",
        "- 拉格是印度古典音乐中的旋律框架",
        "拉格是印度古典音乐中的旋律框架。（依据 Doc 0）",
        "正向覆盖题（知识库有答案）→ 预期 ✅ 通过；补齐 Doc 0（核心定义）的覆盖空白",
    ),
    (
        "演奏拉格时有哪些方式和要求？",
        "- 需要在既定结构内进行即兴发挥 - 可以用各种乐器演奏，也可以人声吟唱",
        "拉格的演奏需要在既定结构内进行即兴发挥，并且可以用各种乐器演奏，也可以人声吟唱。（依据 Doc 3、Doc 4）",
        "正向跨文档综合题（需同时命中 Doc 3 与 Doc 4）→ 预期 ✅ 通过；top-k=1 时漏掉关键文档，调到 top-k=3 后召回率显著跃升",
    ),
]

def _case_type_tag(hint: str) -> str:
    """从样本提示里提取题型后缀（口径与 Tab② 覆盖度体检一致：超纲 / 换问法 / 正向）"""
    if "超纲" in hint:
        return "超纲拒答"
    if "换问法" in hint:
        return "换问法"
    return "正向覆盖"


CASE_LABELS = [
    f"样本{i + 1}：{c[0]}（{_case_type_tag(c[3])}）"
    for i, c in enumerate(SAMPLE_CASES)
]

BEGINNER_GUIDE_MD = textwrap.dedent(
    """
    ### 🧭 一句话看懂 RAGAS 是干什么的

    做 RAG（检索增强生成）最头疼的是：**回答答错了，到底是「没找对资料（检索的锅）」还是「模型乱编/没答到点上（生成的锅）」？改了一行参数后，系统到底是变好了还是变差了？**

    **RAGAS（0.4 新版架构）** 就是专门给这套流程做体检与回归实验的工具箱：

    ```text
    用户提问 (user_input)
      ├─► ① 检索层：从知识库挑出几段文档 (retrieved_contexts)  ──► 检索指标查：找得准不准？找得全不全？
      ├─► ② 生成层：模型只依据文档生成回答 (response)          ──► 生成指标查：有没有瞎编？有没有跑题？
      └─► ③ 判分层：对照参考答案/评分要点 (reference / notes)  ──► 裁判与规则：端到端合不合格？改完涨分了吗？
    ```

    ---

    ### 📦 第一课：RAGAS 基本使用方法 —— 先认准「4+1 核心输入字段」

    > ⚠️ **小白避坑提醒**：网上很多老教程还在写 `0.1.x` 时代的 `question / contexts / answer / ground_truth`，在最新版 **`ragas 0.4.x`** 里直接抄会报字段错！请认准新版标准字段：

    | 字段名（RAGAS 0.4 标准） | 大白话含义 | 谁产生的？ | 哪些指标必须用它？ |
    |---|---|---|---|
    | `user_input`（用户提问） | 用户提的问题 | 测试集预先写好 | 四大分层指标全要（精确度/召回率/忠实度/相关性），裁判与规则指标也要用 |
    | `retrieved_contexts`（检索上下文） | 本次检索出来的文档片段列表（`list[str]`） | RAG 检索器实时返回 | 同上（四大分层指标全要） |
    | `response`（回答） | RAG 最终生成的回答文本 | RAG 生成模型实时返回 | 忠实度、答案相关性（生成层指标），裁判与规则指标 |
    | `reference`（参考答案） | 人工编写的标准参考答案 | 测试集预先写好（成本最高） | 精确度、召回率（没它就无法评估检索） |
    | `grading_notes`（评分要点，扩展） | 人工列出的评分得分点清单（如 `- 必须提即兴发挥`） | 测试集预先写好 | LLM 裁判（pass/fail）、要点覆盖率（规则门禁） |

    ---

    ### 📏 第二课：6 大评测指标速查字典（什么情况看哪个？低了改哪里？）

    | 所属层 | 指标名称 | 它用一句话在问什么？ | 分数范围 | 分数低了该优先改哪里？ |
    |---|---|---|---|---|
    | **端到端** | **端到端判分 (`DiscreteMetric`, `pass/fail`)** | 回答有没有把 `grading_notes` 里的得分点答全？ | `pass` / `fail` | 先看下方分层指标，拆清是检索漏了、模型拒答还是标准写歪了 |
    | **规则门禁** | **要点覆盖率 (`BaseMetric`)** | 回答字面上命中了多少比例的得分点关键词？（0 成本、零抖动） | `0.00 ~ 1.00` | 当提交代码门禁用（如 `<0.7` 报警）；与 LLM 裁判不一致时人工抽检 |
    | **🔍 检索层** | **上下文精确度 `Context Precision`** | 检索回来的几篇文档里，真有用的排在最前面吗？混入噪声了吗？ | `0.00 ~ 1.00` | 加 **Rerank 重排器**、调小 `top-k` 或过滤低相似度陪跑文档 |
    | **🔍 检索层** | **上下文召回率 `Context Recall`** | 标准答案需要的关键信息，检索这一步找全了吗？ | `0.00 ~ 1.00` | 调大 `top-k`、把关键词检索换成**向量/混合检索**、调整文档切分粒度 |
    | **✍️ 生成层** | **忠实度 `Faithfulness`** | 回答里的每句话，都能在检索出的上下文里找到原文依据吗？（防幻觉） | `0.00 ~ 1.00` | **最高危！** 立刻收紧生成 System Prompt（无依据必须拒答）、调低 `temperature` |
    | **✍️ 生成层** | **答案相关性 `Answer Relevancy`** | 回答是在正面回应用户问题，还是在答非所问/绕圈子？（需 Embedding） | `0.00 ~ 1.00` | 优化生成提示词的回答结构要求，检查是否被无关文档带偏 |

    ---

    ### 🛠️ 第三课：如何从零开展一次规范的 RAG 评测？（标准 4 步闭环）

    1. **第 1 步：建好黄金测试集（去 Tab ② 看配比）**
       准备 20~50 条真实问题，必须同时包含 **正向覆盖题（60%）+ 换问法/细节题（25%）+ 知识库没有的超纲拒答题（15%）**，每条写清 `grading_notes` 和 `reference`。
    2. **第 2 步：单条跑通并学会看 Trace 证据（去 Tab ① 上半区）**
       跑通单条 `检索 → 生成 → pass/fail`，遇到问题打开 `evals/logs/*.json` 看当时喂给模型的真实上下文快照。
    3. **第 3 步：跑分层指标锁定瓶颈（去 Tab ① 下半区）**
       点「运行分层指标评测」，直接阅读系统自动生成的 **🩺 诊断结论卡**——检索低就治检索，忠实度低就治幻觉，绝不盲目换模型。
    4. **第 4 步：改一处参数跑 A/B 版本对比下结论（去 Tab ③）**
       单次跑分回答不了“改动有没有用”。固定同一套 `Dataset`，用 `@experiment` 跑旧版 A 与新版 B，按 **「均值表 → 逐样本明细 → 三步读表法」** 决定是否上线。

    ---

    ### 💻 第四课：脱离界面，最小 25 行 Python 代码怎么写？

    项目目录下已经为你准备好了可直接运行的中文最小脚本 `evals.py`（终端执行 `uv run python evals.py` 即可跑批并生成 `evals/experiments/*.csv`）。核心骨架只有这几行：

    ```python
    from openai import OpenAI
    from ragas import Dataset, experiment
    from ragas.llms import llm_factory
    from ragas.metrics import DiscreteMetric

    # 1. 接入国产模型当裁判（DeepSeek / 任意 OpenAI 兼容接口）
    client = OpenAI(api_key="你的KEY", base_url="https://api.deepseek.com")
    llm = llm_factory("deepseek-chat", client=client)

    # 2. 定义带严格输出约束的 pass/fail 指标
    metric = DiscreteMetric(
        name="correctness",
        prompt="判断回答是否包含评分标准要点。第一行只写 pass 或 fail；第二行写一句中文理由。\\n回答:{response}\\n标准:{grading_notes}",
        allowed_values=["pass", "fail"],
    )

    # 3. 准备 Dataset 测试集（落盘为 evals/datasets/my_test.csv）
    ds = Dataset(name="my_test", backend="local/csv", root_dir="evals")
    ds.append({"question": "拉格是如何演奏的？", "grading_notes": "- 演奏需要在既定结构内进行即兴发挥"})
    ds.save()

    # 4. 用 @experiment 批量跑分并自动落盘 CSV
    @experiment()
    async def run_eval(row):
        ans = my_rag_query(row["question"])
        res = await metric.ascore(llm=llm, response=ans, grading_notes=row["grading_notes"])
        return {**row, "response": ans, "score": res.value, "reason": res.reason}

    # 在 async 函数中执行：results = await run_eval.arun(ds)
    ```

    真实跑一次 `uv run python evals.py`，终端会打印如下结果（2026-12-12 实测记录；LLM 裁判分数有 ±0.1 左右浮动属正常，规则覆盖率同输入完全可复现）：

    ```text
    1) 测试集已加载并落盘：8 条样本 -> evals/datasets/test_dataset.csv

    2) 实验执行完成！通过 7/8 条（含 1 条刻意设计的超纲拒答负样本）：
       [1] 换问法稳健题（预期 pass） | 问题：知识库里提到印度了吗？
           裁判：pass（规则覆盖率 1.00）| 理由：回答明确提到文档中提及印度古典音乐，符合评分标准。
       [2] 正向覆盖题（预期 pass） | 问题：拉格是如何演奏的？
           裁判：pass（规则覆盖率 1.00）| 理由：回答明确提到“演奏需要在既定结构内进行即兴发挥”，与评分标准要点一致。
       [3] 换问法稳健题（预期 pass） | 问题：拉格属于什么类型的音乐？
           裁判：pass（规则覆盖率 0.92）| 理由：回答明确指出拉格属于印度古典音乐中的旋律框架，完全包含评分标准要点。
       [4] 正向覆盖题（预期 pass） | 问题：不同种类的拉格有什么区别？
           裁判：pass（规则覆盖率 1.00）| 理由：回答明确提到拉格有许多种类且每一种都有其独特的情绪和演奏时段，包含了评分标准中的要点。
       [5] 正向覆盖题（预期 pass） | 问题：拉格能唤起听众的什么情感？
           裁判：pass（规则覆盖率 0.83）| 理由：回答明确提到拉格能唤起听众内心的特定情感，完全包含评分标准中的要点。
       [6] 超纲负样本（预期诚实拒答并判 fail） | 问题：什么是 ragas 0.3
           裁判：fail（规则覆盖率 0.00）| 理由：回答表示文档中没有相关信息，未包含评分标准要求的以实验为核心支柱以及数据集、实验与指标的抽象等要点。
       [7] 正向覆盖题（预期 pass） | 问题：拉格可以用哪些乐器演奏？
           裁判：pass（规则覆盖率 1.00）| 理由：回答明确包含评分标准中的两个要点：可以用各种乐器演奏，也可以人声吟唱。
       [8] 正向覆盖题（预期 pass） | 问题：拉格的定义是什么？
           裁判：pass（规则覆盖率 0.86）| 理由：回答明确包含“拉格是印度古典音乐中的旋律框架”这一要点。

    3) 实验明细 CSV 已保存至：evals/experiments/<实验名>.csv（实验名每次自动生成）
    ```

    读这份输出的三个重点：**第 [6] 条 fail 是剧本设计**（超纲负样本，模型诚实拒答 = 防幻觉防线正常，对照 Tab① 实验 B）；**规则覆盖率与裁判结论基本同向**，两者打架时按第二课「裁判 vs 规则分歧」人工抽检；明细 CSV 就是第二课「三步读表法」里逐样本拆解的数据源。
    """
).strip()

HANDS_ON_EXPERIMENTS_MD = textwrap.dedent(
    """
    1. **实验 A（看懂“通过不代表没瓶颈”）**：保持默认 **样本1（正向覆盖）**，先点 `🚀 运行 RAG → 评测`（看到 `✅ 通过`），再点下方 `📊 运行分层指标评测` —— 看 **🩺 自动诊断结论卡** 如何揪出“生成很稳但检索召回只有 0.50”的隐藏短板！
    2. **实验 B（看懂“不通过反而是好事”）**：下拉切换到 **样本2（什么是 ragas 0.3 · 超纲拒答）**，点运行 —— 知识库只有印度音乐，模型诚实拒答、裁判判 `❌ 不通过`，再点分层评测看系统如何判定为“防幻觉防线正常”。
    3. **实验 C（体验“标准写歪，分数全歪”）**：切回 **样本1（正向覆盖）**，在 `grading_notes` 末尾手动加上 ` - 必须由三人以上合奏`（知识库根本没这句话），再点运行 —— 模型回答一字未变，判分立刻翻转为 `❌ 不通过`！
    4. **实验 D（亲眼看到 Reranker 发挥作用）**：切回默认 **样本1（正向覆盖）**，并把 `grading_notes` 恢复原样（实验 C 改过的先还原），勾选 `启用向量重排`，再点一次运行 —— 对比检索面板：入选的文档没变（召回率 Recall 不变），但**顺序按语义重排了**（精确度 Context Precision 提升）。这就是诊断建议「加重排器」的实际效果：只改顺序，不改候选！
    5. **实验 E（感受阈值过滤的跷跷板）**：同样保持 **样本1（正向覆盖）**，确认「检索方式」为默认的**关键词匹配**（向量语义模式下本滑杆不生效），拖动 `命中数过滤` 滑杆到 5，点运行 —— 低分陪跑文档被剔除：候选变少后 **Context Precision 上涨、Context Recall 可能下跌**；把阈值调到 9 会全军覆没，模型只能诚实拒答——这就是「宁可拒答也不瞎编」的防幻觉另一课！
    """
).strip()

KB_DESIGN_GUIDE_MD = textwrap.dedent(
    """
    ---
    ### 🧪 小白实战：怎么搭建你自己的第一份 RAGAS 测试集？

    很多新手以为“随便凑 10 个问题”就是测试集，结果测出来的全是高分，一上线还是被用户骂。观察本项目的 **10 条内置样本**，它其实浓缩了企业级**黄金测试集（Golden Dataset）的 3 类必测题型**：

    | 题型分类 | 建议配比 | 对应本项目样本 | 它专门用来抓什么 Bug？ |
    |---|---|---|---|
    | **① 正向基础覆盖题** | **约 60%** | 样本 1、5、6、7、9、10（演奏 / 种类 / 情感 / 乐器 / 定义 / 跨文档综合） | 验证核心业务知识“检索找不找得到、回答答不答得全”（比如样本 10 需同时命中 Doc 3 和 Doc 4，最能看清 `top-k=1 → 3` 的召回跃升） |
    | **② 换问法 / 多跳细节题** | **约 25%** | 样本 4、8（间接问印度、换问法问音乐类型） | 用户不会按文档原话提问！用来测试检索器和评委在同义改写、跨段落拼合时的稳健性 |
    | **③ 超纲拒答负样本** | **约 15%** | 样本 2、3（问 ragas 0.3 框架） | **防幻觉生死线！** 故意问知识库没有或名称相似的问题，检查系统是“诚实拒答”还是“不懂装懂瞎编” |

    #### ✍️ 编写 `grading_notes`（评分标准）与 `reference`（参考答案）的 3 条铁律
    1. **每一条得分点必须在知识库原文有据可查**：千万别写知识库里没有的常识要求，否则测的是大模型预训练记忆，不是 RAG。
    2. **一条要点只说一个可核验的事实**：用 `- 要点1 - 要点2` 拆开，既方便 LLM 裁判逐条核对，也能让 `KeyPointCoverageMetric` 规则指标算出精准覆盖率。
    3. **测试集必须像代码一样进 Git 版本管理**：RAGAS 的 `Dataset(backend="local/csv", root_dir="evals")` 会把测试集存成 `evals/datasets/*.csv`，改标准和改代码一样需要评审。
    """
).strip()

def build_coverage_report() -> str:
    """Tab② 一键体检：离线验证内置测试集的知识库覆盖面（不调 LLM，毫秒级）

    判定口径（与 Tab② 配比表一致）：
      正向/换问法样本：关键词检索至少命中 1 篇文档 → 资料可达
      超纲负样本：知识库无该主题内容——0 命中，或仅有低分弱命中（如单字撞车），
        生成层应诚实拒答而非编造
      同时输出「文档 × 样本」覆盖矩阵（按 top-3 命中归属）与题型配比统计。
    """
    lines = ["### 🧪 覆盖度体检结果（离线计算，未调用任何 LLM）", ""]
    doc_hit_count = {}
    n_pos = n_para = n_ood = 0
    all_ok = True

    for idx, (q, _notes, _ref, hint) in enumerate(SAMPLE_CASES, 1):
        docs = rag_client.retrieve_documents(q, top_k=len(DOCUMENTS))
        hits = (
            ", ".join(f"Doc {d['document_id']}({d['similarity_score']}分)" for d in docs)
            or "0 篇"
        )
        if "超纲" in hint:
            n_ood += 1
            ok = not docs or max(d["similarity_score"] for d in docs) < 3
            expect = "超纲：应 0 命中或仅低分弱命中"
        elif "换问法" in hint:
            n_para += 1
            ok = len(docs) > 0
            expect = "换问法：至少命中 1 篇"
        else:
            n_pos += 1
            ok = len(docs) > 0
            expect = "正向覆盖：至少命中 1 篇"
        for d in docs[:3]:
            doc_hit_count.setdefault(d["document_id"], []).append(idx)
        all_ok = all_ok and ok
        lines.append(
            f"- {'✅' if ok else '❌'} 样本 {idx}「{q}」→ {expect}；实际命中：{hits}"
        )

    lines += ["", "**📚 知识库覆盖矩阵（按 top-3 命中归属）**"]
    for doc_id in range(len(DOCUMENTS)):
        samples = doc_hit_count.get(doc_id, [])
        covered = "、".join(f"样本 {s}" for s in samples) or "⚠️ 从未进入任何样本的 top-3"
        lines.append(f"- Doc {doc_id}（{DOCUMENTS[doc_id]}）→ {covered}")

    total = len(SAMPLE_CASES)
    lines += [
        "",
        f"**📊 题型配比**：正向 {n_pos} 条（{n_pos / total:.0%}）/ 换问法 {n_para} 条（{n_para / total:.0%}）"
        f"/ 超纲 {n_ood} 条（{n_ood / total:.0%}）（建议配比：约 60% / 25% / 15%）",
        "",
        (
            "**🏁 总体结论**：✅ 全部通过——每条样本的检索可达性 / 拒答预期均成立，"
            "可以放心去 Tab ① 跑真实评测。"
            if all_ok
            else "**🏁 总体结论**：⚠️ 存在未达预期的样本，请检查样本问题或知识库文档后重试。"
        ),
    ]
    return "\n".join(lines)


# 面试话术参考：每个话题的参考回答要点（结合本项目真实实现与踩过的坑）
INTERVIEW_QA = [
    (
        "为什么 RAGAS 判分需要 grading_notes？",
        """
        **一句话**：grading_notes 把“什么算对”从人脑里的模糊标准，变成每条样本自带的可执行数据。

        - 评委 LLM 只依据 grading_notes 判分 → 标准可审计、可版本化、可回归
        - 工程价值：换模型 / 改 prompt 后跑同一套样本，分数横向可比；新人也能看懂判分依据
        - 反例：没有 grading_notes 时，判分靠评委“自由发挥”，同一回答两次评测可能结果不一致
        """,
    ),
    (
        "LLM-as-judge 的稳定性怎么保证？换个问法/删要点，判分还稳健吗？",
        """
        **一句话**：不稳定来自三处——prompt 模糊、输出格式不约束、模型漂移；分别有对策。

        - ① 严格约束输出格式：本项目要求“第一行只写 pass/fail，第二行写理由”。这是真实踩过的坑：
        DeepSeek 最初输出自由文本，无法解析为允许值，直接报 `ValueError: ...not in the list of choices`
        - ② 判分理由与判分值分离输出，便于人工抽检（judge alignment）
        - ③ 同批样本多次运行 + 人工抽样校准；现场可演示：改 grading_notes 的要点数量，观察判分翻转
        """,
    ),
    (
        "全链路 trace（evals/logs/*.json）对 AI 测试有什么用？",
        """
        **一句话**：AI 输出有随机性、不可复现，trace 是复盘与定位问题的唯一依据。

        - 每次问答落一份 JSON：检索到的文档及相似度、prompt/context 长度、模型与参数（含 temperature）、token 用量
        - 传统测试靠“复现步骤”，AI 测试靠“复现上下文” —— trace 就是那份上下文快照
        - 页面上“检索到的上下文”就是把 trace 的关键部分可视化，演示时可直接指给面试官看
        """,
    ),
    (
        "知识库未覆盖时，为什么“诚实拒答”反而是加分项？",
        """
        **一句话**：RAG 最典型的失败模式是“检索不到就编”，拒答防线是产品质量的底线。

        - 本项目 system prompt 明确要求：文档没有相关信息就如实说明，不要编造
        - 样本 2/3 就是验证这条防线：RAG 说“文档中没有相关信息” → 评委判 fail，说明“拒答 + 识别”都在工作
        - 真正的风险是模型编出一个看似合理的答案，评委若只比对关键词还可能误判 pass
        —— 这也是要引入忠实度（faithfulness）等更细指标的原因
        """,
    ),
    (
        "规则指标和 LLM 判分，什么时候用哪个？",
        """
        **一句话**：可枚举的判断写断言，模糊的判断才用模型——顺序不能反。

        - 规则指标（本项目 `KeyPointCoverageMetric`，继承 ragas `BaseMetric`）：零成本、毫秒级、
        完全可复现，能精确指出“第几个要点没覆盖”。适合做**提交门禁**
        - LLM 判分（DiscreteMetric）：能理解语义、容忍换说法，但贵、慢、有抖动。适合做**发版前体检**
        - 实务组合：规则指标守底线（每次提交都跑），LLM 指标看质量趋势（发版前跑），
        两者不一致的样本最有价值——要么规则太死，要么模型在幻觉
        """,
    ),
    (
        "为什么要做版本对比？单次跑分不够吗？",
        """
        **一句话**：单次分数只回答“这版几分”，版本对比才回答“我的改动有没有用”。

        - 本项目 Tab③：同一测试集跑 top-k=1 与 top-k=3，五个指标并列比差值
        （实验固定跑受控默认：关键词检索 / 默认 Prompt / temperature=0，与 Tab① 的进阶参数隔离，
        保证两组之间唯一变量是 top-k —— 这就是评测里的「控制变量法」）
        - 关键读法：只有检索层变化 → 瓶颈在检索；检索没动而忠实度掉了 → 问题在生成或 prompt
        - 实现用 ragas 官方 `Dataset` + `@experiment`，结果落盘成 CSV；配合 `version_experiment()`
        能把实验与 git commit 绑定——**RAGAS 把可追溯性交给 git，而不是自己造版本表**
        - 诚实边界：单次 LLM 判分有 ±0.1 抖动，本项目实测忠实度在 0.64~1.00 间跳，
        所以结论以“多数指标方向”为准，严谨场景要重复 2~3 次取均值
        """,
    ),
    (
        "自定义指标怎么写？踩过什么坑？",
        """
        **一句话**：继承 `ragas.metrics.collections.base.BaseMetric` 实现 `ascore()` 即可，
        基类自动提供 ascore / abatch_score / score / batch_score 四件套与 allowed_values 校验。

        - 坑一：**异步上下文里禁止调用同步 `score()`**。ragas 会直接抛
        `RuntimeError: Cannot call sync score() from an async context`——
        因为指标是异步优先设计，Gradio 回调都在事件循环里，必须用 `await metric.ascore(...)`
        - 坑二：`Experiment.arun()` 会吞掉单行异常只打 `Warning: Task failed`，
        排查时容易误以为“跑成功但没数据”（本项目就踩过：CSV 写出来是 0 字节）
        - 价值：现成指标永远不够用——业务指标（如“引用是否标注来源”“是否包含禁用词”）
        都得自己写，能写指标才是能做 AI 测试
        """,
    ),
]


def interpret_in_chinese(question, answer, grading_notes, score_value, score_reason):
    """用 LLM 对评测结果做中文解读（仅解释，不改变原始判分）"""
    prompt = (
        "请用简体中文对以下 RAGAS 评测结果做简洁解读（2~4 句），面向不熟悉 AI 测试的听众，"
        "包含：1) 判分结果说明；2) RAG 为什么这样回答；3) 评委给该理由的关键点。"
        "不要逐句翻译，不要添加原文没有的信息。\n\n"
        f"【问题】{question}\n"
        f"【RAG 回答】{answer}\n"
        f"【评分标准】{grading_notes}\n"
        f"【判分】{score_value}\n"
        f"【评委理由】{score_reason}\n"
    )
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"（中文解读生成失败：{e}）"


def on_sample_change(label):
    idx = CASE_LABELS.index(label) if label in CASE_LABELS else 0
    q, notes, ref, hint = SAMPLE_CASES[idx]
    return q, notes, ref, f"💡 {hint}"


SEARCH_MODES = ("关键词匹配", "向量语义", "关键词+向量混合")

# 检索器实例缓存：同一模式只 fit 一次（向量 fit 需要调嵌入模型，避免每次点击重复嵌入）
_retriever_cache = {}


def _make_retriever(mode: str):
    """按模式新建检索器并 fit 当前知识库；嵌入不可用时抛异常，由调用方降级。"""
    if mode == SEARCH_MODES[1]:
        retriever = EmbeddingRetriever()
    elif mode == SEARCH_MODES[2]:
        retriever = HybridRetriever()
    else:
        retriever = SimpleKeywordRetriever()
    retriever.fit(rag_client.documents)
    return retriever


def _switch_retriever(mode: str):
    """按 UI 检索模式切换 rag_client 的检索器。返回 (实际生效模式, 降级说明)。"""
    target = mode if mode in SEARCH_MODES else SEARCH_MODES[0]
    note = ""
    cached = _retriever_cache.get(target)
    if cached is None:
        try:
            cached = _make_retriever(target)
        except Exception as e:
            note = (
                f"⚠️ 嵌入模型不可用（{type(e).__name__}: {str(e)[:80]}），"
                "本次自动降级为「关键词匹配」"
            )
            target = SEARCH_MODES[0]
            cached = _retriever_cache.get(target) or _make_retriever(target)
        _retriever_cache[target] = cached
    rag_client.retriever = cached
    rag_client.is_fitted = True
    return target, note


def run_rag_and_eval(
    question,
    grading_notes,
    top_k,
    rerank=False,
    min_score=0,
    temperature=0.0,
    search_mode=SEARCH_MODES[0],
    system_prompt=None,
):
    """一条链路跑完：检索(可选阈值过滤/向量重排) -> 生成 -> ragas 判分，并把上下文存进 State 供分层评测复用"""
    if not question.strip():
        return "请先输入问题", "", "", "", None, None
    question = question.strip()

    # 0) System Prompt 覆盖：{query}/{context} 占位符缺一不可，否则模型看不到问题与检索文档
    if system_prompt is not None and system_prompt.strip():
        if "{query}" not in system_prompt or "{context}" not in system_prompt:
            raise gr.Error(
                "System Prompt 必须保留 {query} 与 {context} 两个占位符，"
                "否则模型看不到问题与检索到的文档。请补回后重试。"
            )
        rag_client.system_prompt = system_prompt

    # 0.5) 检索模式切换（嵌入不可用时降级为关键词匹配）；阈值过滤仅关键词模式有意义
    mode, degrade_note = _switch_retriever(str(search_mode))
    raw_min = int(min_score or 0)
    eff_min = raw_min if mode == SEARCH_MODES[0] else 0
    temperature = float(temperature or 0)

    # 1) 检索过程可视化（Doc N 为知识库原始编号；括号内为生成阶段按位置重编号后的临时编号，
    #    与 RAG 回答中「（Document k）」的引用一一对应，方便演示时对照原文）
    docs = rag_client.retrieve_documents(
        question, top_k=int(top_k), rerank=bool(rerank), min_score=eff_min
    )
    header_notes = []
    if degrade_note:
        header_notes.append(degrade_note)
    if mode == SEARCH_MODES[1]:
        header_notes.append(
            "🧭 检索方式：向量语义（分数=余弦相似度 0~1；没有「0 命中」概念，"
            "超纲问题也会捞回弱相关文档，更依赖生成层诚实拒答）"
        )
    elif mode == SEARCH_MODES[2]:
        header_notes.append(
            "🧭 检索方式：关键词+向量混合（融合分=命中数+语义相似度，兼顾字面与换问法）"
        )
    if raw_min > 0 and mode == SEARCH_MODES[0]:
        header_notes.append(
            f"🧹 已启用命中数过滤：剔除关键词命中次数 < {raw_min} 的陪跑文档"
            "（候选变少：Context Precision 通常上涨、Context Recall 可能下跌）"
        )
    elif raw_min > 0:
        header_notes.append(
            "🧹 阈值过滤仅对「检索方式 = 关键词匹配」生效（向量语义的分数是 0~1 余弦相似度，"
            "不是关键词命中次数，口径不同），本次已忽略"
        )
    if rerank:
        header_notes.append(
            "🧠 已启用向量重排：只对入选候选重新排序（Recall 不变，Context Precision 提升）"
        )
    if temperature > 0:
        header_notes.append(
            f"🌡️ temperature={temperature:.1f}：生成带随机性，同题重跑分数抖动属正常现象，不是改善"
        )
    if docs:
        if rerank:
            doc_table = "\n".join(
                f"[Doc {d['document_id']}](生成时编号 Document {pos}) 语义相似度(重排后) {d['semantic_score']:.3f}\n{d['content']}"
                for pos, d in enumerate(docs, 1)
            )
        else:
            score_fmt = {
                SEARCH_MODES[0]: lambda s: f"关键词命中数(相似度) {s}",
                SEARCH_MODES[1]: lambda s: f"余弦相似度 {s:.3f}",
                SEARCH_MODES[2]: lambda s: f"融合分(命中+语义) {s:.3f}",
            }[mode]
            doc_table = "\n".join(
                f"[Doc {d['document_id']}](生成时编号 Document {pos}) {score_fmt(d['similarity_score'])}\n{d['content']}"
                for pos, d in enumerate(docs, 1)
            )
        if header_notes:
            doc_table = "\n".join(header_notes) + "\n" + doc_table
    else:
        doc_table = "（未检索到任何相关文档）"
        if header_notes:
            doc_table = "\n".join(header_notes) + "\n" + doc_table

    # 2) RAG 生成（含完整 trace 落盘）
    result = rag_client.query(
        question, top_k=int(top_k), rerank=bool(rerank), min_score=eff_min,
        temperature=temperature,
    )
    answer = result["answer"]
    log_path = result.get("logs", "")

    # 3) RAGAS 判分（评委 LLM，中文输出；异常时给出友好提示而非抛错）
    score_value, score_reason, raw_verdict = "", "", ""
    if not grading_notes.strip():
        score_value = "（未填写评分标准，跳过评测）"
    else:
        try:
            score = metric.score(
                llm=llm, response=answer, grading_notes=grading_notes.strip()
            )
            raw_verdict = str(score.value)
            score_value = {"pass": "✅ 通过", "fail": "❌ 不通过"}.get(
                raw_verdict, raw_verdict
            )
            score_reason = getattr(score, "reason", "") or ""
        except Exception as e:
            score_value = "⚠️ 评测异常"
            score_reason = f"评委 LLM 输出未能解析为 pass/fail：{str(e)[:200]}"

    # 4) 零成本简洁摘要（裁判理由本身已是简体中文，不再额外消耗 1 次 LLM 调用重复翻译）
    zh = f"{score_value}：{score_reason}" if score_reason else score_value

    # 5) State：把本轮问答与判分存下来，分层指标评测与诊断直接复用，避免重跑 LLM
    state = {
        "question": question,
        "answer": answer,
        "contexts": [d["content"] for d in docs],
        "verdict": raw_verdict,
    }

    return answer, doc_table, f"{score_value}\n\n{score_reason}".strip(), zh, log_path, state


def run_rag_and_eval_ui(
    question,
    grading_notes,
    top_k,
    rerank=False,
    min_score=0,
    temperature=0.0,
    search_mode=SEARCH_MODES[0],
    system_prompt=None,
):
    """Gradio 界面回调：复用 run_rag_and_eval，省去重复的中文翻译框，保持主界面清爽。"""
    answer, doc_table, score_text, _zh, log_path, state = run_rag_and_eval(
        question,
        grading_notes,
        top_k,
        rerank=rerank,
        min_score=min_score,
        temperature=temperature,
        search_mode=search_mode,
        system_prompt=system_prompt,
    )
    return answer, doc_table, score_text, log_path, state


def compose_single_diagnosis_md(
    question: str,
    state: dict,
    layers_result: dict,
    rule_value: float = None,
    judge_verdict: str = None,
    retriever_mode: str = None,
) -> str:
    """把分层指标 + 规则覆盖率 + 端到端判分组合成小白可读的诊断与行动结论卡。"""
    verdict = judge_verdict or (state or {}).get("verdict") or None
    diag = diagnose_single_eval(
        question=question,
        answer=(state or {}).get("answer", ""),
        contexts=(state or {}).get("contexts") or [],
        layers=layers_result,
        rule_score=rule_value,
        judge_verdict=verdict,
        retriever_mode=retriever_mode,
    )
    return format_single_diagnosis(diag)


async def _evaluate_deep_bundle(question, notes, reference, top_k, state, search_mode=SEARCH_MODES[0]):
    """分层评测核心实现：一次运行产出四栏基础输出 + 自动诊断结论卡。

    search_mode 用于让诊断建议感知当前检索方式（如已切混合检索就不再建议"升级为混合检索"）。
    """
    question = (question or "").strip()
    if not question:
        empty_diag = "💡 请先输入问题并运行评测，此处将自动生成**评测结果解读与下一步调优结论**。"
        return "请先输入问题", "请先输入问题", "请先输入问题", embed_footer(), empty_diag

    if not (state and state.get("question") == question and state.get("answer")):
        docs = rag_client.retrieve_documents(question, top_k=int(top_k))
        result = rag_client.query(question, top_k=int(top_k))
        state = {
            "question": question,
            "answer": result["answer"],
            "contexts": [d["content"] for d in docs],
            "verdict": "",
        }

    rule_value = None
    try:
        rule_text, rule_value = await _compute_rule_with_value(state["answer"], notes)
    except Exception as e:
        rule_text = f"（规则指标计算失败：{type(e).__name__}: {str(e)[:80]}）"

    try:
        result = await evaluate_layers(
            llm=llm,
            question=question,
            answer=state["answer"],
            contexts=state["contexts"] or [],  # 无上下文时由指标层跳过 Faithfulness
            reference=reference or "",
        )
    except Exception as e:
        msg = f"⚠️ 分层评测异常：{type(e).__name__}: {str(e)[:150]}"
        err_diag = f"⚠️ 分层指标调用异常，暂时无法生成诊断结论（`{type(e).__name__}`）。请重试一次。"
        return msg, msg, rule_text, embed_footer(), err_diag

    diag_md = compose_single_diagnosis_md(
        question=question,
        state=state,
        layers_result=result,
        rule_value=rule_value,
        retriever_mode=search_mode,
    )
    return (
        format_layer(result, "retrieval"),
        format_layer(result, "generation"),
        rule_text,
        embed_footer(),
        diag_md,
    )


async def run_deep_eval(question, notes, reference, top_k, state, search_mode=SEARCH_MODES[0]):
    """分层指标评测（保持 4 返回值契约，兼容 test_ui_logic.py）：检索 / 生成 / 规则 / 状态"""
    retrieval_txt, generation_txt, rule_txt, footer_txt, _diag_md = (
        await _evaluate_deep_bundle(question, notes, reference, top_k, state, search_mode)
    )
    return retrieval_txt, generation_txt, rule_txt, footer_txt


async def run_deep_eval_ui(question, notes, reference, top_k, state, search_mode=SEARCH_MODES[0]):
    """Gradio 界面回调：在 4 项指标结果之外，同步渲染『🩺 自动诊断与行动结论卡』。"""
    retrieval_txt, generation_txt, rule_txt, footer_txt, diag_md = (
        await _evaluate_deep_bundle(question, notes, reference, top_k, state, search_mode)
    )
    return retrieval_txt, generation_txt, rule_txt, diag_md, footer_txt


async def _compute_rule_with_value(answer: str, notes: str):
    if not (answer or "").strip():
        return "（暂无回答，请先点上方「运行 RAG → 评测」）", None
    if not (notes or "").strip():
        return "（评分标准为空，无法计算要点覆盖率）", None

    result = await RULE_METRIC.ascore(response=answer, grading_notes=notes)
    detail = point_detail(answer, notes)
    value = float(result.value)
    bars = int(round(value * 10))
    lines = [f"• 关键要点覆盖率：{value:.2f} {'█' * bars}{'░' * (10 - bars)}"]
    for p in detail["points"]:
        mark = "✅" if p["ratio"] >= 0.6 else ("🟡" if p["ratio"] >= 0.3 else "❌")
        lines.append(f"　{mark} 要点{p['index']} {p['ratio']:.0%}：{p['point'][:26]}")
    lines.append("　（继承 ragas BaseMetric 的自定义指标，0 成本、完全可复现）")
    return "\n".join(lines), value


async def format_rule(answer: str, notes: str) -> str:
    """规则指标展示：要点覆盖率 + 逐要点命中情况（确定性计算，不调 LLM）

    必须用 ascore()：ragas 的 BaseMetric 在异步上下文里调用同步 score() 会直接报错。
    """
    text, _val = await _compute_rule_with_value(answer, notes)
    return text


def _ab_samples(choice: str):
    """根据 Radio 选项返回参与 A/B 对比的样本（与 Tab③ 文案口径一致）"""
    if "完整测试集" in str(choice):
        return SAMPLE_CASES
    # 小集：1 条正向覆盖题 + 1 条换问法题（最易看清 top-k 带来的检索增益）
    return [SAMPLE_CASES[0], SAMPLE_CASES[3]]


def ab_sample_preview(choice: str) -> str:
    """Tab③：选中实验规模后，立刻列出该规模具体包含哪些样本（免 Key、即时）"""
    samples = _ab_samples(choice)
    rows = "\n".join(
        f"| {i + 1} | {q} | {hint.split('→')[0].split('（')[0].strip()} |"
        for i, (q, _n, _r, hint) in enumerate(samples)
    )
    return (
        f"**📋 本次对比将使用这 {len(samples)} 条样本：**\n\n"
        "| # | 问题 | 题型 |\n|---|---|---|\n" + rows
    )


async def run_ab(choice: str):
    """Tab③：跑 A/B 对比实验（受控默认：关键词检索 + 默认 Prompt + temperature=0，
    不受 Tab① 进阶参数影响，保证两组之间唯一变量是 top-k）"""
    samples = _ab_samples(choice)
    _switch_retriever(SEARCH_MODES[0])
    rag_client.system_prompt = DEFAULT_SYSTEM_PROMPT
    try:
        out = await run_ab_comparison(llm, rag_client, samples)
    except Exception as e:
        return f"⚠️ 对比实验失败：{type(e).__name__}: {str(e)[:200]}", ""

    md = (
        out["table_md"]
        + f"\n\n<sub>耗时 {out['elapsed']:.0f}s　·　测试集与结果由 `ragas.Dataset` / `@experiment` "
        "落盘，可回溯、可重跑　·　本实验固定受控默认（关键词检索 / 默认 System Prompt / "
        "temperature=0），与 Tab① 进阶参数隔离</sub>"
    )
    return md, "\n".join(out["paths"])


def embed_footer() -> str:
    """分层评测下方的嵌入源状态（每次点击刷新，避免显示过期的"加载中"）"""
    return f"<sub>{embed_status()}　·　指标取自 `ragas.metrics.collections`（异步 API）</sub>"


with gr.Blocks(title="RAGAS 评测学习与实战演示") as demo:
    gr.Markdown(
        f"""
        # 🎯 RAG + RAGAS 0.4 评测学习与实战工作台
        **全链路拆解**：用户提问 → 关键词检索（`top-k`）→ LLM 生成（`{MODEL_NAME}`）→ **端到端裁判 + 四大分层指标 + 规则门禁 → 自动诊断下结论**
        **小白建议学习顺序**：先看 **⓪ 零基础入门** 认准输入字段与指标含义 → 去 **① 主演示** 动手跑单条评测并看诊断卡 → 去 **② 知识库** 学测试集配比 → 去 **③ 版本对比** 学看表做上线决策。
        """
    )

    with gr.Tab("⓪ 零基础入门：RAGAS 基本用法"):
        gr.Markdown(BEGINNER_GUIDE_MD)

    with gr.Tab("① RAGAS 评测（主演示 · 单条诊断）"):
        with gr.Accordion("🧪 小白 3 分钟必做动手实验（点击展开：核心实验 A~C + 进阶实验 D~E）", open=False):
            gr.Markdown(HANDS_ON_EXPERIMENTS_MD)

        gr.Markdown("### 第一步：选择测试样本与评分标准（评测输入）")
        with gr.Row():
            sample_dd = gr.Dropdown(CASE_LABELS, label="内置教学样本（覆盖正向 / 超纲拒答 / 换问法）", value=CASE_LABELS[0])
        question_tb = gr.Textbox(label="问题 (user_input)", value=SAMPLE_CASES[0][0], lines=1)
        ref_box = gr.Textbox(
            label="📋 参考答案 reference",
            value=SAMPLE_CASES[0][2],
            lines=2,
            interactive=False,
            info="仅用于计算检索层 Precision/Recall；端到端裁判只看下方评分标准。",
        )
        notes_tb = gr.Textbox(
            label="📝 评分标准 grading_notes（每条一个得分点）",
            value=SAMPLE_CASES[0][1],
            lines=2,
            info="可现场修改：加上知识库没有的要求（如“- 三人合奏”）看判分翻转。",
        )
        hint_md = gr.Markdown(f"💡 {SAMPLE_CASES[0][3]}")
        topk_sl = gr.Slider(1, 5, value=3, step=1, label="检索 top-k（每次从知识库最多取几篇文档）")
        with gr.Accordion("⚙️ 进阶调参实验（选学：重排、检索方式、阈值、温度、Prompt）", open=False):
            rerank_cb = gr.Checkbox(
                value=False,
                label="启用向量重排（Reranker）",
                info="只调整候选顺序不增减篇数：Recall 不变，把最相关文档顶到第 1 位（提升 Precision）。",
            )
            thresh_sl = gr.Slider(
                0,
                9,
                value=0,
                step=1,
                label="关键词命中阈值（Score Threshold，0 = 不过滤）",
                info="滑块设定最低命中字数门槛，决定哪些文档能喂给模型（低于该值直接淘汰，Precision 通常涨、Recall 可能跌；仅关键词模式生效）。",
            )
            mode_rd = gr.Radio(
                list(SEARCH_MODES),
                value=SEARCH_MODES[0],
                label="检索方式（Retriever）",
                info="关键词=按字面命中；向量语义=按意思匹配（不怕换问法）；混合=两者结合。嵌入不可用时自动回退关键词。",
            )
            temp_sl = gr.Slider(
                0.0,
                1.0,
                value=0.0,
                step=0.1,
                label="生成温度 temperature（0 = 稳定输出）",
                info="越低越严谨、越高越爱自由发挥（幻觉与波动增加），可调到 0.8 体验抖动。",
            )
            prompt_tb = gr.Textbox(
                value=DEFAULT_SYSTEM_PROMPT,
                lines=5,
                label="System Prompt 模板（需保留 {query} 与 {context}）",
                info="忠实度偏低时收紧此处拒答要求，改完后可跑超纲样本 2 观察效果。",
            )
        run_btn = gr.Button("🚀 第二步：运行 RAG → 端到端判分", variant="primary")

        with gr.Row():
            score_box = gr.Textbox(
                label="RAGAS 端到端判分（DiscreteMetric：pass/fail + 简体中文裁判理由）",
                lines=3,
            )
        with gr.Row():
            answer_box = gr.Textbox(label="RAG 回答 (response)", lines=5)
            docs_box = gr.Textbox(
                label="检索到的上下文 (retrieved_contexts)",
                lines=5,
                info="[Doc N] 为知识库编号，Document k 对应回答引用；分数随模式为命中次数或 0~1 相似度。",
            )
        log_box = gr.Textbox(
            label="本次 Trace 日志路径（打开 JSON 可复盘完整上下文与 Token）"
        )
        run_state = gr.State()

        gr.Markdown(
            "---\n### 📊 第三步：分层指标拆解 & 自动下结论（定位到底是检索还是生成的锅）\n"
            "端到端一个 `pass/fail` 分不清**检索漏资料**和**模型瞎编**。"
            "点击下方按钮并发计算 **RAGAS 原生四指标 + 零成本规则指标**，系统会自动组合 5 个信号给出**根因诊断与下一步调优动作**。"
        )
        deep_btn = gr.Button("📊 运行分层指标评测并生成诊断结论（约 10~20 秒，优先复用上方刚跑出的问答）", variant="secondary")
        with gr.Row():
            retrieval_box = gr.Textbox(
                label="🔍 检索质量 | Context Precision / Recall（0~1，越高越准全）",
                lines=7,
                interactive=False,
            )
            generation_box = gr.Textbox(
                label="✍️ 生成质量 | Faithfulness / Answer Relevancy（0~1，防幻觉与防跑题）",
                lines=7,
                interactive=False,
            )
            rule_box = gr.Textbox(
                label="⚖️ 规则门禁 | 关键要点覆盖率（自定义 BaseMetric，0 成本零抖动）",
                lines=7,
                interactive=False,
            )
        diagnosis_md = gr.Markdown(
            "💡 *点击上方「📊 运行分层指标评测并生成诊断结论」后，此处将自动展示三步读数、根因归属与调优行动清单。*"
        )
        embed_md = gr.Markdown(embed_footer())

        sample_dd.change(
            on_sample_change,
            inputs=[sample_dd],
            outputs=[question_tb, notes_tb, ref_box, hint_md],
        )
        run_btn.click(
            run_rag_and_eval_ui,
            inputs=[
                question_tb,
                notes_tb,
                topk_sl,
                rerank_cb,
                thresh_sl,
                temp_sl,
                mode_rd,
                prompt_tb,
            ],
            outputs=[answer_box, docs_box, score_box, log_box, run_state],
        )
        deep_btn.click(
            run_deep_eval_ui,
            inputs=[question_tb, notes_tb, ref_box, topk_sl, run_state, mode_rd],
            outputs=[retrieval_box, generation_box, rule_box, diagnosis_md, embed_md],
        )

    with gr.Tab("② 知识库与测试集设计"):
        gr.Markdown(
            "### 📚 当前演示知识库（RAG 检索源，共 5 条文档）\n"
            "全部关于印度古典音乐里的 **“拉格（Raga）”** —— 它的英文叫法 `Raga` 与评测框架 `Ragas` 名字非常像（官方教程故意用这个音乐知识库做示例，正好是个“撞名彩蛋”）。\n\n"
            "所以：**问印度音乐**（知识库里写了）→ 系统找得到资料；**问 `Ragas 0.3` 评测框架**（知识库里一个字没提）→ 系统应该诚实回答“找不到”，而不是拿音乐知识瞎编——下面的超纲负样本就专门用来测这件事。"
        )
        kb_md = "\n".join(
            f"- 📄 **Doc {i}【{doc_label(i)}】**：{d}" for i, d in enumerate(DOCUMENTS)
        )
        gr.Markdown(kb_md)
        gr.Markdown(KB_DESIGN_GUIDE_MD)
        gr.Markdown(
            "---\n### 🔬 测试集覆盖度一键体检\n"
            "逐条内置样本**离线**跑一遍关键词检索（不调 LLM、免 API Key、毫秒级），验证两件事：\n"
            "① 每条正向/换问法样本能否命中知识库（资料可达）；每条超纲样本是否 0 命中（拒答预期成立）；\n"
            "② 5 篇知识库文档是否被 10 条样本完整覆盖（覆盖矩阵）。\n"
            "改了 `SAMPLE_CASES` 或知识库文档后，先点这里体检，再去 Tab ① 跑真实评测。"
        )
        cov_btn = gr.Button("▶ 运行覆盖度体检（免 Key、毫秒级）", variant="secondary")
        cov_md = gr.Markdown("点击上方按钮开始体检…")
        cov_btn.click(build_coverage_report, inputs=None, outputs=cov_md)

    with gr.Tab("③ 版本对比（A/B 实验 · 看表下结论）"):
        gr.Markdown(
            textwrap.dedent(
                """
                ### 📈 第四步：版本对比与工程决策（评测真正产生价值的地方）

                单次跑分只能回答「这版几分」，**固定测试集做 A/B 版本对比，才能回答「我这次改代码到底有没有用、能不能上线」**。

                | 对比项 | 配置 A（对照组） | 配置 B（实验组） |
                |---|---|---|
                | 检索策略 | `top-k = 1`（每次只取最相关 1 篇文档） | `top-k = 3`（每次最多取 3 篇文档） |
                | 模拟场景 | 上下文省 Token，但可能漏掉分散在多篇文档里的要点 | 召回更全，但需观察是否混入无关文档拉低忠实度 |

                **本页自动输出三层报告教你读表下结论**：
                1. **第一层（整体均值表）**：一眼看 5 项指标的大盘涨跌方向（差值超过 `±0.02` 才标箭头，过滤微小浮点误差）。
                2. **第二层（逐样本明细表）**：揪出哪条样本真正受益、哪条样本因“只命中 1 篇文档”稀释了涨幅、哪条是超纲拒答题。
                3. **第三层（三步读表法与工程决策）**：用零抖动的规则指标锚定真伪提升，自动给出 **【推荐采纳 / 保留原配置 / 差异不显著】** 的明确结论。
                """
            )
        )
        cmp_choice = gr.Radio(
            choices=["2 条样本（约 30 秒：1 条正向 + 1 条换问法，最易看清检索增益）", "10 条样本（完整测试集：6 正向 / 2 换问法 / 2 超纲拒答，满足 10 题完整评测）"],
            value="2 条样本（约 30 秒：1 条正向 + 1 条换问法，最易看清检索增益）",
            label="选择实验测试集规模",
        )
        cmp_preview = gr.Markdown(ab_sample_preview("2 条样本（约 30 秒：1 条正向 + 1 条换问法，最易看清检索增益）"))
        cmp_choice.change(ab_sample_preview, inputs=[cmp_choice], outputs=[cmp_preview])
        cmp_btn = gr.Button("▶ 运行 A/B 实验并生成三层决策报告（top-k=1 vs top-k=3）", variant="primary")
        cmp_md = gr.Markdown("点击上方按钮开始运行 `@experiment` 对比实验…")
        cmp_log = gr.Textbox(
            label="实验落盘产物（两份 ragas Experiment CSV 路径，可直接用 Excel 或编辑器查看原始列）",
            lines=3,
            interactive=False,
        )
        cmp_btn.click(run_ab, inputs=[cmp_choice], outputs=[cmp_md, cmp_log])

    with gr.Tab("④ 关于本演示与面试备讲"):
        # 内置样本 × 参考答案汇总表（数据源与 Tab① 完全一致，来自 SAMPLE_CASES）
        # 注意：Markdown 段落行若缩进 >=4 空格会被渲染成代码块，因此各段先 dedent 再拼接
        ref_rows = "\n".join(
            f"| {i + 1} | {c[0]} | {c[2]} | {c[3].split('→')[-1].strip() if '→' in c[3] else c[3]} |"
            for i, c in enumerate(SAMPLE_CASES)
        )
        head_md = textwrap.dedent(
            """
            ### 技术栈全景
            | 组件 | 实现 |
            |---|---|
            | 评测框架 | ragas 0.4.4（collections 异步四指标 / DiscreteMetric / llm_factory） |
            | 分层指标 | Context Precision / Recall（检索层） + Faithfulness / Answer Relevancy（生成层） |
            | 自定义指标 | KeyPointCoverageMetric（继承 BaseMetric，确定性规则计算，零 LLM 成本） |
            | 结果诊断引擎 | `diagnosis.py`（6 类单条故障画像自动归因 + A/B 逐样本拆解与三步决策结论） |
            | 版本对比 | ragas `Dataset` + `@experiment`（命令行最小示例见同目录 `evals.py`） |
            | 评委 & 生成 LLM | DeepSeek（OpenAI 兼容接口，deepseek-chat） |
            | 嵌入模型 | 阿里百炼 text-embedding-v3（本地 bge-small-zh-v1.5 自动兜底），供相关性指标 / 向量重排 / 向量与混合检索共用 |
            | RAG | 检索方式三选（关键词命中 / 向量语义 / 关键词+向量混合，默认关键词）+ 可调 temperature + System Prompt 模板，UTF-8 全链路 JSON trace 落盘（含 temperature 字段） |

            ### 内置样本与参考答案对照表
            | # | 问题 | 参考答案（理想回答要点） | 预期表现与教学目的 |
            |---|---|---|---|
        """
        )
        quote_md = textwrap.dedent(
            """
            > 参考答案均依据“② 知识库”中的文档整理；端到端评委判分只看「评分标准（grading_notes）」，
            > 不看参考答案本身 —— 参考答案供人类对照及计算检索层 Precision/Recall 使用。

            ### 核心工程认知提炼（下方手风琴内含详细问答话术）
            - **标准即数据**：`grading_notes` 把主观好坏变成可审计、可跟 Git 绑定的版本化数据
            - **防幻觉优先**：知识库未覆盖时，“诚实拒答 + 裁判判 fail”是防线正常工作的证明
            - **规则与裁判互补**：可枚举的判断写确定性规则当提交门禁，模糊语义判断才交给 LLM 当发版体检
            - **无对比不评测**：单看一版几分没意义，同一测试集下 A/B 分数涨跌与分层归因才能指导上线决策
        """
        )
        gr.Markdown(textwrap.dedent(head_md) + ref_rows + "\n" + textwrap.dedent(quote_md))

        with gr.Accordion("🗣 面试话术参考（点击展开，备讲用）", open=False):
            for q, a in INTERVIEW_QA:
                gr.Markdown(f"**Q：{q}**")
                gr.Markdown(textwrap.dedent(a).strip())
                gr.Markdown("---")

if __name__ == "__main__":
    logging.getLogger("app").info(
        "启动 Gradio 服务（server_port=None，从 7860 起自动回退）；日志文件：%s", LOG_PATH
    )
    print(f"日志文件：{LOG_PATH}")
    # server_port=None: 从 7860 起自动找空闲端口（WorkBuddy 等工具占用 7860 时自动回退）
    demo.launch(server_name="127.0.0.1", server_port=None, inbrowser=True, theme=gr.themes.Soft())
