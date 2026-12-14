# RAGAS 0.4 小白实战学习指南：从基本用法、开展评测到看表下结论

> 这份指南专门回答初学者的三个核心问题：
> 1. **RAGAS 基本怎么用？**（喂什么数据、调哪几个类、怎么避开网上旧教程的坑）
> 2. **怎么从零开展一次规范的 RAG 评测？**（测试集怎么设计、先跑什么后跑什么）
> 3. **拿到一堆分数后怎么解读、怎么下结论？**（到底是检索的锅、生成的锅还是标准写歪了？改完能不能上线？）

---

## 一、RAGAS 基本使用方法（先立骨架，不背概念）

### 1. 先把被测系统和裁判分开

任何 RAG 应用加上评测后，都分成清清楚楚的三段：

```text
【被测 RAG 系统】
  1. 检索（Retrieval）：拿着用户问题 user_input，去知识库挑出 top-k 条文档 retrieved_contexts
  2. 生成（Generation）：让大模型只依据这几条文档写出回答 response

【RAGAS 评测系统】
  3. 判分（Evaluation）：拿上面的输入/输出，对照人类准备的参考标准（reference / grading_notes），
     从不同维度打分并把证据落盘成 CSV / JSON
```

记住第一条工程铁律：**RAGAS 测的永远是「这套知识库 + 这套检索策略 + 这版提示词/模型」的组合表现，从来不是单独测某个大模型聪不聪明。**

### 2. 认准 RAGAS `0.4.x` 的「4+1 核心输入字段」（避开旧版断代坑）

网上很多中文文章停留在 `ragas 0.1.x`（写着 `question / contexts / answer / ground_truth` + `Dataset.from_dict`），装了新版 `ragas>=0.4` 照抄会直接报字段或异步错误。

在新版 `ragas 0.4.4`（本项目版本）中，所有输入就围绕下面 **4+1 个字段**：

| 字段名 | 中文含义 | 来源 | 哪些指标依赖它？ |
| :--- | :--- | :--- | :--- |
| `user_input` | 用户提出的问题 | 测试集预先写好 | `Context Precision`、`Context Recall`、`Faithfulness`、`Answer Relevancy` |
| `retrieved_contexts` | 本次检索出的文档列表（`list[str]`） | RAG 检索器运行时返回 | `Context Precision`、`Context Recall`、`Faithfulness`、`Answer Relevancy` |
| `response` | RAG 生成的最终回答 | RAG 生成模型运行时返回 | `Faithfulness`、`Answer Relevancy`、`DiscreteMetric`、自定义规则指标 |
| `reference` | 人工编写的标准参考答案 | 测试集预先写好 | **检索层专属**：`Context Precision`、`Context Recall`（没有它就无法衡量“该找的找回来没有”） |
| `grading_notes` | 人工拆解的得分要点（如 `- 即兴发挥`） | 测试集预先写好 | `DiscreteMetric`（pass/fail 裁判）、`KeyPointCoverageMetric`（规则覆盖率） |

### 3. 国内环境零门槛接入：为什么 LLM 和 Embedding 要分开配？

在代码里你会看到两套模型配置（见 `app.py` 与 `metrics_layer.py`）：

1. **裁判与生成 LLM（`llm_factory`）**：使用 DeepSeek（`deepseek-chat`，兼容 OpenAI 接口）。
2. **向量嵌入模型（`BaseRagasEmbedding`）**：**DeepSeek 官方没有提供 Embedding 接口**，而 `Answer Relevancy`（答案相关性）底层必须把“反推问题”和“原问题”转成向量算余弦相似度。如果只配 DeepSeek Key 不配 Embedding，跑 `Answer Relevancy` 必报 `404/401`！
   - 本项目在 `metrics_layer.py` 中实现了**阿里百炼 `text-embedding-v3` 优先 + 本地 `BAAI/bge-small-zh-v1.5` 自动兜底**，有网没网都能跑通。

### 4. 最小可运行 Python 代码模板（对应 `evals.py`）

脱离 Gradio 界面，你在自己的项目里用 RAGAS 只需要掌握这 4 个积木（完整可运行代码见 `rag_eval_demo/rag_eval/evals.py`）：

```python
import asyncio
from openai import OpenAI
from ragas import Dataset, experiment
from ragas.llms import llm_factory
from ragas.metrics import DiscreteMetric

# 积木 1：初始化裁判模型
client = OpenAI(api_key="你的_DEEPSEEK_KEY", base_url="https://api.deepseek.com")
judge_llm = llm_factory("deepseek-chat", client=client)

# 积木 2：定义离散判分指标（务必严控输出格式，防止自由文本解析报错！）
correctness = DiscreteMetric(
    name="correctness",
    prompt=(
        "判断【回答】是否包含【评分标准】中的要点。\n"
        "严格遵守格式：第一行只写 pass 或 fail；第二行用一句简体中文写理由。\n"
        "回答: {response}\n评分标准: {grading_notes}"
    ),
    allowed_values=["pass", "fail"],
)

# 积木 3：用 Dataset 管理并落盘测试集（自动写入 evals/datasets/my_testset.csv）
dataset = Dataset(name="my_testset", backend="local/csv", root_dir="evals")
dataset.append({
    "question": "拉格是如何演奏的？",
    "grading_notes": "- 演奏需要在既定结构内进行即兴发挥",
})
dataset.save()

# 积木 4：用 @experiment 装饰单行评测逻辑（注意：async 函数内必须用 await metric.ascore()！）
@experiment()
async def run_eval(row):
    rag_out = my_rag_pipeline(row["question"])
    score = await correctness.ascore(
        llm=judge_llm,
        response=rag_out["answer"],
        grading_notes=row["grading_notes"],
    )
    return {
        **row,
        "response": rag_out["answer"],
        "score": score.value,
        "reason": score.reason,
    }

# 运行实验：自动并发执行并把结果写入 evals/experiments/<实验名>.csv
# asyncio.run(run_eval.arun(dataset))
```

> **必记防坑点**：在 `async def`（如 Gradio 异步回调或 `@experiment` 函数）内部，**严禁调用同步的 `metric.score()`**（会抛 `RuntimeError: Cannot call sync score() from an async context`，且 `@experiment` 会吞掉异常写出 0 字节 CSV），**必须调用 `await metric.ascore(...)`**！

---

## 二、如何开展一次规范的 RAG 评测？（标准 4 步工作流）

拿到一个业务知识库问答系统后，不要一上来就跑几百条全量指标（又慢又费 Token）。按下面 4 步走：

### 第 1 步：搭建「黄金测试集（Golden Dataset）」—— 按 `60 / 25 / 15` 配比选题

哪怕第一版只写 **20 条测试题**，也必须包含这 3 类样本（对应界面 **Tab ②**）：

1. **60% 正向基础覆盖题**（如样本 1 *“拉格是如何演奏的？”*）：答案明确写在 1~2 篇文档里，测常规召回与生成完整性。
2. **25% 换问法 / 跨段细节题**（如样本 4 *“知识库里提到印度了吗？”*）：故意不用文档原词提问，测检索器泛化能力与评委对同义表达的容忍度。
3. **15% 超纲拒答负样本**（如样本 2、3 *“什么是 ragas 0.3”*）：故意问知识库没收录或容易重名混淆的问题——**测系统在找不到资料时能不能守住“诚实拒答、绝不瞎编”的红线**。

### 第 2 步：单条端到端冒烟 + 检查 Trace 证据（对应界面 Tab ① 上半区）

先挑 3~5 条典型题跑 `检索 → 生成 → DiscreteMetric(pass/fail)`，同时养成**打开 `evals/logs/rag_run_*.json` 看证据**的习惯：
- 检索到底捞出了哪几篇文档？排序对不对？
- 喂给大模型的 `context_length` 有没有超长截断？
- **动手验证标准合理性**：像演示实验 C 那样故意改一下 `grading_notes`，确认评委确实是按你的标准在判分，且你的标准在知识库原文里句句有据可查。

### 第 3 步：跑分层指标 + 规则门禁，锁定真正瓶颈（对应界面 Tab ① 下半区）

当发现回答不够好（甚至端到端虽然 `pass` 但回答不完整）时，用 `metrics_layer.py` 中的 **RAGAS 四大分层指标 + `KeyPointCoverageMetric` 规则指标** 做体检：
- **规则指标（`BaseMetric`）**：免费、`<1ms`、100% 可复现，适合放进日常每次改代码的快速门禁（如低于 `0.70` 报警）。
- **四大分层指标**：拆清到底是**检索层**（`Context Precision` / `Context Recall`）没喂好料，还是**生成层**（`Faithfulness` / `Answer Relevancy`）瞎编或跑题。

### 第 4 步：一次只改一个变量，跑 `@experiment` 做 A/B 版本对比（对应界面 Tab ③）

比如你想知道“把 `top-k` 从 1 改成 3”或者“换一版 System Prompt”到底有没有收益：
- 固定同一份 `Dataset`；
- 分别跑配置 A（旧基线）和配置 B（新改动），生成两份 `evals/experiments/*.csv`；
- 看指标差值、逐样本明细和分层归因，再决定合入还是回滚。

> 注意：界面 Tab③ 的 A/B 实验固定跑**受控默认**（关键词检索 / 默认 System Prompt / `temperature=0`），与 Tab① 的进阶参数（温度、检索方式、Prompt 模板）相互隔离——这是故意的，保证两组对比之间**唯一变量是 `top-k`**。想对比“换 Prompt / 换温度”的收益，就按第 4 步脚本自己写两个配置跑。

---

## 三、评测结果如何解读 & 如何根据结果下结论？（核心决策手册）

这一节是最核心的工程实战经验，本项目已将整套判断逻辑编码进 `diagnosis.py`，并在界面自动渲染结论卡。

### 1. 单条评测：看到这 6 种分数组合，直接按表下结论

| 典型分数组合（症状） | 根因诊断结论（是谁的锅？） | 下一步行动优先级（该改哪里？） |
| :--- | :--- | :--- |
| **端到端 `fail` + 回答明确说“文档无相关信息/无法回答” + `Recall` 极低**（如样本 2） | **🛡️ 良性 Fail（防幻觉防线正常）**<br>不是模型坏了！检索没资料，模型守住了不瞎编底线，裁判也诚实判未答出知识点。 | 1. 若业务该答此题：**扩充知识库文档**；<br>2. 若本就是超纲负样本：将评分标准改为*“- 如实拒答不编造”*即可变 `pass`。 |
| **`Faithfulness < 0.60`（且非拒答）**，或零检索文档却强行作答 | **🚨 高危幻觉警报（生成失控）**<br>模型脱离上下文用自身记忆“脑补”了原文没有的事实，**严禁带病上线**。 | 1. 收紧生成 System Prompt（强调仅限文档、无依据必须拒答）；<br>2. 调低 `temperature`（`0 ~ 0.2`）；<br>3. 排查上下文是否混入误导噪声。 |
| **`Faithfulness ≥ 0.70`（生成很稳），但 `Context Recall < 0.70`**（如样本 1 默认跑出的 `Recall=0.50, Faith=0.83`） | **🔍 瓶颈在【检索召回不足】**<br>模型很老实没乱编，但资料没找全（巧妇难为无米之炊）。**此时换更贵的大模型纯属浪费钱！** | 1. 调大检索 `top-k`（如 `1 → 3/5`）；<br>2. 把关键词检索升级为**向量检索或混合检索**（界面 Tab①「检索方式」单选可直接切换实测）；<br>3. 检查文档 Chunk 切分是否切断了上下文。 |
| **`Context Recall ≥ 0.70`（找全了），但 `Context Precision < 0.70`** | **🧹 瓶颈在【检索排序与噪声】**<br>真正有用的文档排得太靠后，或塞进了太多无关陪跑文档（费钱且易干扰生成）。 | 1. 在检索后加一层 **Reranker 重排模型**；<br>2. 适当调小 `top-k` 或设命中数过滤（Tab① 滑杆，仅「关键词匹配」检索方式生效——向量模式分数口径不同）。 |
| **检索 `≥ 0.70` + `Faithfulness ≥ 0.70`，但 `Answer Relevancy < 0.65` 或端到端 `fail`** | **✍️ 瓶颈在【生成表达或标准写歪】**<br>资料喂到嘴边也没瞎编，但没答到焦点上，或评分标准本身超纲苛刻。 | 1. **先查 `grading_notes`** 是否写进了知识库根本没有的要求；<br>2. 优化生成 Prompt 的分点作答引导。 |
| **LLM 裁判 `pass` 但规则覆盖率 `< 0.40`**（或反过来：规则 `≥ 0.75` 但裁判 `fail`） | **⚠️ 裁判 vs 规则分歧预警**<br>前者多为“同义改写（规则字面没撞上）”或“评委放水”；后者多为“字面词都在但漏了硬性子条件”。 | **立刻人工抽检该条样本 1 分钟**：这类分歧样本是校准规则阈值或修正裁判 Prompt 含金量最高的数据。 |

---

### 2. A/B 版本对比：拿到对比表后，按「三步读表法」下上线结论

在 Tab ③ 跑完配置 A（`top-k=1`）与配置 B（`top-k=3`）后，不要只扫一眼最后一行平均分，严格按三步下结论：

#### 第一步：看大盘方向 + 盯住「零抖动锚点」
- **为什么要警惕单次小数？** LLM 当裁判存在 **±0.05 ~ ±0.10 的固有随机波动**（同一段回答连测两次，`Faithfulness` 从 `0.88` 跳到 `0.83` 完全正常，不算退化）。
- **怎么排除评委手抖？** 先看 **5 项指标的大多数方向**，并重点盯住第五项 **「要点覆盖率（确定性规则指标）」**——它完全不调大模型、零随机性。如果规则覆盖率从 `0.41` 涨到 `0.95`，同时 4 个 LLM 指标里有 3~4 个同步上涨，这就是**铁板钉钉的真实提升**。

#### 第二步：看「逐样本明细表」，剔除均值稀释假象
- 平均分最容易骗人！例如：
  - **无差异稀释样本**：样本 4 *“知识库里提到印度了吗？”* 在知识库里只有 `Doc 0` 含“印度”二字，不管 `top-k=1` 还是 `top-k=3` 都只检出 1 篇文档，得分永远一样，会把整体平均涨幅直接冲淡一半。
  - **超纲负样本拉低均值**：如果把样本 2、3（超纲拒答题，`Recall=0`）混进总表算平均分，全表均值上限直接腰斩——工程汇报时应当把**正向问答集得分**与**超纲拒答成功率**分桶统计！

#### 第三步：看「分层归因」拍板决策
- **情况 1（推荐采纳上线 ✅）**：检索层（`Recall` / `Precision`）先涨，并顺势带动生成层（`Relevancy` / 规则覆盖率）大涨，且 `Faithfulness` 未明显下跌 → **结论：改动精准命中检索瓶颈且无幻觉副作用，推荐采纳新配置**（正式上生产前，扩充至 30~50 条样本跑 2~3 次取均值即可）。
- **情况 2（发现副作用，需组合优化 ⚠️）**：`Recall` 涨了，但 `Faithfulness` 暴跌超过 `0.15` → **结论：`top-k` 调大后塞进了误导噪声导致模型开始乱编，不能单独上 `top-k`，必须配套加 Rerank 或收紧生成 Prompt**。
- **情况 3（差异不显著 / 发生退化 ⛔）**：检索层与规则指标纹丝不动，或 3 项以上指标下跌 → **结论：当前改的参数不是系统瓶颈（或改坏了），保留原配置，换方向优化**。

---

## 四、小白 30 分钟毕业通关清单

按顺序做完下面 4 件事，你就真正掌握了 RAGAS 评测从入门到落地的全闭环：

- [ ] **1. 界面开窍（10 分钟）**：启动 `app.py`，做完 Tab ① 顶部的 **实验 A（抓出检索 0.50 短板）、实验 B（看懂超纲良性 Fail）、实验 C（改标准看判分翻转）**。有余力再玩进阶参数：把 `temperature` 调到 0.8 连跑两次看判分抖动、把检索方式切到「向量语义」对比换问法样本的召回、改 System Prompt 跑超纲样本看拒答变化。
- [ ] **2. 读表拍板（5 分钟）**：在 Tab ③ 分别跑一次「2 条样本」和「10 条样本」的 A/B 对比，亲眼对比“小样本高均值”与“混入超纲负样本后均值被拉低”的差异，并在明细表里直接对照每题的「检索结果变化（新增了哪篇主题文档）」与 `Precision / Recall` 跷跷板变化。
- [ ] **3. 跑通代码（5 分钟）**：关掉网页或打开新终端，进入 `rag_eval_demo/rag_eval` 运行 `.\.venv\Scripts\python.exe evals.py`，打开生成的 `evals/experiments/*.csv` 和 `evals/logs/*.json` 查看原始落盘数据。
- [ ] **4. 自己动手改一题（10 分钟 · 毕业考）**：打开 `rag.py` 往 `DOCUMENTS` 里加 2 句你自己熟悉的产品/制度说明，再在 `evals.py` 的 `DEFAULT_SAMPLES` 里加 1 道正向题和 1 道超纲题，重跑 `evals.py` 并根据结果写出你的诊断结论！
