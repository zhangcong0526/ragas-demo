# RAGAS 可视化评测学习工作台

面向零基础学习者与 AI 测试/工程实践者的 **RAG + RAGAS `0.4.4` 中文全流程实战项目**。无需 OpenAI 账号，开箱适配 **DeepSeek（生成 + 裁判）+ 阿里百炼 / 本地 BGE（向量嵌入）**，把三件事讲透、跑通：

1. **RAGAS 基本用法**：认准 `0.4.x` 标准「4+1 输入字段」，可视化界面与命令行脚本双通道跑通
2. **如何开展一次规范评测**：黄金测试集（正向 / 换问法 / 超纲拒答负样本，约 `60% / 25% / 15%` 配比）→ 判分留证 → 分层指标定位瓶颈 → `@experiment` A/B 版本对比
3. **评测结果如何解读与下结论**：内置确定性诊断引擎，自动把孤立指标组合翻译为**根因归属**与**下一步调优动作**

## ✨ 核心特性

- 🖥️ **Gradio 可视化工作台**（5 个 Tab）：零基础入门 / 单条评测与诊断 / 知识库与测试集设计 / 面试备讲 / A/B 版本对比，含**检索方式三选（关键词 / 向量语义 / 混合）**、**生成温度 temperature 滑杆**、**System Prompt 现场编辑**、**向量重排（Reranker）对照开关**与**命中数过滤滑杆**——亲手体验「只改顺序：Recall 不变、CP 提升」与「剔除陪跑：CP/CR 跷跷板」
- ⌨️ **CLI 最小评测闭环**：`Dataset + DiscreteMetric + @experiment` 一分钟跑通并落盘 CSV
- 🩺 **自动诊断引擎**：6 类单条故障画像 + A/B 明细拆解与三步决策报告，调优建议**随当前检索方式动态生成**（已切向量/混合检索时不再建议「升级检索器」，转而给 top-k / 知识库覆盖方向的动作）
- 🔍 **全链路 Trace**：每次问答落盘 JSON 快照，演示时可直接展示检索与生成上下文
- 🧪 **7 个自动化回归测试脚本**，全部可一键自检

## 🚀 快速启动（从零到跑通，共 5 步）

主工程位于 [`rag_eval_demo/rag_eval/`](rag_eval_demo/rag_eval/)，完整说明见 **[rag_eval_demo/rag_eval/README.md](rag_eval_demo/rag_eval/README.md)**（环境变量、文件地图、自检命令、常见疑问均在其中）。

### 第 0 步：准备条件

- Windows 10/11，已安装 **Python 3.10+**（终端执行 `python --version` 确认）
- 一个 **DeepSeek API Key**（必填，生成与裁判都用它）：到 [platform.deepseek.com](https://platform.deepseek.com) 注册并创建，形如 `sk-xxxx`
- （选填）**阿里百炼 API Key**：用于云端向量嵌入；**不填也能跑**，会自动回退本地 BGE 嵌入（首次运行需下载模型）

### 第 1 步：安装包管理工具 uv（一次性）

打开 PowerShell 执行：

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

装完关闭并重新打开 PowerShell（让 `uv` 命令生效）。

### 第 2 步：获取代码并安装依赖

```powershell
# 克隆仓库（或直接在 GitHub 页面 Code → Download ZIP 解压）
git clone https://github.com/zhangcong0526/ragas-demo.git
cd ragas-demo\rag_eval_demo\rag_eval

# 一键创建虚拟环境并按 uv.lock 安装全部依赖（ragas/gradio/openai 等）
uv sync
```

### 第 3 步：配置密钥 `.env`

在 `rag_eval_demo/rag_eval/` 目录下新建一个名为 `.env` 的文本文件（注意无后缀名），内容如下：

```ini
# 必填：DeepSeek API Key（用于 RAG 生成 + RAGAS 裁判打分）
DEEPSEEK_API_KEY=sk-你的真实Key
OPENAI_BASE_URL=https://api.deepseek.com
RAGAS_MODEL_NAME=deepseek-chat

# 选填：阿里百炼 Key（用于 Answer Relevancy / 向量重排 / 向量与混合检索的云端嵌入；留空自动回退本地 BGE）
DASHSCOPE_API_KEY=sk-你的真实Key
```

> ⚠️ `.env` 已被 `.gitignore` 排除，永远不会被提交到 GitHub，请勿把它分享给别人。

### 第 4 步：启动可视化工作台

```powershell
uv run python app.py
```

浏览器会自动打开 `http://127.0.0.1:7860`（端口被占用会自动顺延到 `7861`，以控制台输出为准）。推荐上手路径：**Tab ⓪ 零基础入门 → Tab ① 跑一次单条评测看诊断卡 → Tab ③ 跑 A/B 对比**。以后想启动，也可以直接双击目录里的 `start_demo.bat`。

### 第 5 步（可选）：跑命令行最小评测闭环

```powershell
uv run python evals.py
```

会自动跑 8 条内置测试集 → 裁判打分 → 落盘 `evals/experiments/*.csv`，终端直接打印每条 pass/fail 与理由，1 分钟看懂 RAGAS 完整流程。

> 💡 内置测试集共 8 条样本：5 条正向覆盖 + 2 条换问法 + 1 条超纲拒答负样本，与知识库 5 条文档一一对应。

### 常见问题排查

| 现象 | 处理方式 |
|---|---|
| 启动报错「未检测到 DEEPSEEK_API_KEY」 | 第 3 步的 `.env` 没建好：确认文件名无 `.txt` 后缀、Key 无多余空格 |
| 首次启动卡在下载模型 | 未配百炼 Key 时本地 BGE 模型需下载一次（约百 MB），等待或改配云端 Key |
| 端口 7860 被占用 | 已自动顺延端口，看控制台输出的实际地址即可 |

## 📁 仓库结构

```text
ragas-demo/
├── rag_eval_demo/rag_eval/   # 主工程：Gradio 工作台 + CLI 评测闭环 + 测试 + 详细 README
├── docs/                     # 深度学习文档
│   ├── RAGAS小白实战学习指南.md   # 基本用法 → 开展评测 → 读数下结论
│   └── RAGAS演示讲解稿.md        # 演示与面试逐幕讲解稿
├── make_shortcut.py          # 生成桌面快捷方式
└── pyproject.toml            # 仓库级 Python 配置
```

## ❓ 常见疑问

- **回答里的 `Document 2` 和检索面板的 `Doc 3` 对不上？** 这是两套编号系统（知识库固定下标 vs 生成时临时编号），详见主工程 README 的[「Doc N 与 Document k 对照」章节](rag_eval_demo/rag_eval/README.md#五常见疑问doc-n-与-document-k-为什么对不上)。
- **端到端 pass/fail 和分层指标有什么区别？** 端到端只验收最终回答（快，适合门禁），分层评测能定位「检索漏资料还是模型瞎编」（详见 Tab ① 页面内说明）。

## 🔒 密钥安全

所有 API Key 仅通过本地 `.env` 注入（已被 `.gitignore` 排除，不入仓库），克隆后自行配置即可运行。
