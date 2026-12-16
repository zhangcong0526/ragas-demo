# RAG + RAGAS 0.4 评测学习与实战工作台

面向零基础学习者与 AI 测试/工程实践者的 **RAGAS `0.4.4` 中文全流程实战项目**。无需 OpenAI 账号，开箱适配 **DeepSeek（生成 + 裁判）+ 阿里百炼 / 本地 BGE（向量嵌入）**，把以下三件事讲透、跑通：

1. **RAGAS 基本使用方法**：认准 `0.4.x` 标准「4+1 输入字段」，既能在可视化界面交互，也能一行命令跑通最小 Python 评测脚本 `evals.py`。
2. **如何开展一次规范评测**：从构建黄金测试集（正向题 / 换问法题 / 超纲拒答负样本）→ 单条判分与 Trace 留证 → 分层指标定位瓶颈 → `@experiment` A/B 版本对比。
3. **评测结果如何解读与下结论**：内置 `diagnosis.py` 确定性诊断引擎，自动把孤立指标组合翻译为**根因归属**与**下一步调优/上线决策**。

---

## 一、快速启动（两种方式）

### 方式 1：启动 Gradio 交互学习工作台（推荐小白第一步）

双击桌面快捷方式 `RAGAS_Demo`，或在当前目录（`d:\AICode\ragas-demo\rag_eval_demo\rag_eval`）执行：

```powershell
uv run python app.py
# 或直接使用虚拟环境：
.\.venv\Scripts\python.exe app.py
```

浏览器会自动打开 `http://127.0.0.1:7860`（若端口被占用会自动顺延至 `7861`，以控制台输出为准）：
- **Tab ⓪ 零基础入门**：一眼看懂 RAGAS `4+1` 输入字段、6 大指标速查表与 25 行最小代码。
- **Tab ① 单条评测与分层诊断**：5 个必做动手实验 + `DiscreteMetric` 判分 + 四大分层指标 + 规则覆盖率 + **🩺 自动诊断结论卡** + **检索方式三选（关键词 / 向量语义 / 混合）** + **生成温度 temperature 滑杆** + **System Prompt 现场编辑** + **向量重排（Reranker）对照开关** + **命中数过滤滑杆**。
- **Tab ② 知识库与测试集设计**：5 条检索源文档与黄金测试集 `60% / 25% / 15%` 题型配比法；内置「**测试集覆盖度一键体检**」——逐条样本离线验证检索可达性 / 超纲拒答预期 / 文档覆盖矩阵（免 Key、毫秒级）。
- **Tab ③ 版本对比（A/B 实验）**：`top-k=1` vs `top-k=3` 真实 `@experiment` 对比，自动输出**整体均值表 + 逐样本明细表 + 三步读表决策结论**。
- **Tab ④ 关于本演示与面试备讲**：技术栈对照与 7 个高频追问参考话术。

### 方式 2：命令行运行最小 Python 评测脚本（学写代码必看）

```powershell
# 1. 单独跑一次带 JSON Trace 的中文 RAG 问答
.\.venv\Scripts\python.exe rag.py

# 2. 单独跑零成本规则指标自测（无需任何 API Key）
.\.venv\Scripts\python.exe metrics_custom.py

# 3. 跑完整 RAGAS Dataset + @experiment 批量评测并导出 CSV
.\.venv\Scripts\python.exe evals.py
```

---

## 二、环境变量说明（`.env`）

在当前目录配置 `.env`：

```ini
# 必填：DeepSeek API（用于 RAG 生成与 RAGAS 评委打分）
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx
OPENAI_BASE_URL=https://api.deepseek.com
RAGAS_MODEL_NAME=deepseek-chat

# 选填：阿里百炼 Embedding（用于 Answer Relevancy 指标；留空则自动回退本地 BAAI/bge-small-zh-v1.5）
DASHSCOPE_API_KEY=sk-xxxxxxxxxxxxxxxx
```

---

## 三、目录与核心文件地图

```text
rag_eval/
├── app.py                # Gradio 交互学习与演示界面（Tab⓪~Tab④）
├── evals.py              # 最小命令行评测闭环：Dataset + DiscreteMetric + 规则指标 + @experiment
├── rag.py                # 被测 RAG 系统：5 条拉格音乐知识库 + 检索方式三选（关键词/向量语义/混合）+ 可调 temperature + UTF-8 JSON Trace 落盘
├── metrics_layer.py      # RAGAS 0.4 原生四指标异步并发评测 + 百炼/本地 BGE 嵌入封装（供相关性/重排/向量检索共用）+ 0 分解析重试
├── metrics_custom.py     # 自定义确定性指标 KeyPointCoverageMetric（继承 BaseMetric，零成本门禁）
├── diagnosis.py          # 评测结果解读与工程结论引擎（6 类单条故障画像 + A/B 明细拆解与三步决策）
├── compare_versions.py   # A/B 实验编排：同一测试集对比 top-k=1 与 top-k=3 并落盘 CSV
├── evals/
│   ├── datasets/         # ragas.Dataset 落盘的测试集 CSV
│   ├── experiments/      # @experiment 落盘的每次实验明细 CSV
│   └── logs/             # 每次 RAG 问答的完整上下文快照 JSON
└── tests/                # 7 个自动化验收与回归测试脚本（test_*.py）
```

---

## 四、一键自检与验收命令

```powershell
.\.venv\Scripts\python.exe tests\test_diagnosis.py      # 诊断与结论引擎单元测试（毫秒级，免 Key）
.\.venv\Scripts\python.exe tests\test_beginner_flow.py  # 最小 CLI 数据集、对比表与 UI 挂载测试
.\.venv\Scripts\python.exe tests\test_embed.py          # 验证百炼/本地嵌入模型可用性
.\.venv\Scripts\python.exe tests\test_zh.py             # 验证 8 条内置样本端到端判分与中文理由
.\.venv\Scripts\python.exe tests\test_layers.py         # 验证分层四指标并发与缺参考答案跳过容错
.\.venv\Scripts\python.exe tests\test_compare.py        # 验证 A/B 实验跑批与三层决策报告输出
.\.venv\Scripts\python.exe tests\test_ui_logic.py       # 验证 UI 回调契约与多次运行稳定性
```

配套复习与面试讲义请阅读仓库顶层 `docs/` 目录下的唯一终版文档：
- `docs/RAGAS_0.4_全链路实战与面试讲义.md`（零门槛独立讲义：原理 → 搭建 → 评测 → 读数决策 → 踩坑 → 工程落地与面试拷问 → RAGAS vs DeepEval）

---

## 五、常见疑问：`Doc N` 与 `Document k` 为什么对不上？

单条评测界面（Tab ①）会同时出现**两套编号**，它们指向的是**同一段原文**，只是所处阶段不同：

| 编号 | 出现位置 | 含义 |
|---|---|---|
| `Doc 0~4` | 「检索到的上下文」面板 | 知识库 5 条文档在 `DOCUMENTS` 列表中的**固定下标**（原始编号） |
| `Document 1..k` | RAG 回答中的「（Document k）」引用 | 生成时按**相似度排序后**的临时位置编号（LLM 只能看到这套） |

**对照方法**：检索面板每条已直接标注映射关系，例如：

```text
[Doc 3](生成时编号 Document 2) 关键词命中数(相似度) 5
拉格的演奏需要在既定结构内进行即兴发挥。
```

回答里写「（Document 2）」即对应知识库 `Doc 3` 的这段原文。

> 💡 为什么不直接让 LLM 引用 `Doc N`？因为 LLM 只能看见 prompt 里注入的上下文，感知不到知识库编号；按生成时的位置编号引用是所有 RAG 系统的通用做法，并非 bug。
