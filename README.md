# RAGAS 可视化评测学习工作台

面向零基础学习者与 AI 测试/工程实践者的 **RAG + RAGAS `0.4.4` 中文全流程实战项目**。无需 OpenAI 账号，开箱适配 **DeepSeek（生成 + 裁判）+ 阿里百炼 / 本地 BGE（向量嵌入）**，把三件事讲透、跑通：

1. **RAGAS 基本用法**：认准 `0.4.x` 标准「4+1 输入字段」，可视化界面与命令行脚本双通道跑通
2. **如何开展一次规范评测**：黄金测试集（正向 / 换问法 / 超纲拒答负样本，约 `60% / 25% / 15%` 配比）→ 判分留证 → 分层指标定位瓶颈 → `@experiment` A/B 版本对比
3. **评测结果如何解读与下结论**：内置确定性诊断引擎，自动把孤立指标组合翻译为**根因归属**与**下一步调优动作**

## ✨ 核心特性

- 🖥️ **Gradio 可视化工作台**（5 个 Tab）：零基础入门 / 单条评测与诊断 / 知识库与测试集设计 / 面试备讲 / A/B 版本对比
- ⌨️ **CLI 最小评测闭环**：`Dataset + DiscreteMetric + @experiment` 一分钟跑通并落盘 CSV
- 🩺 **自动诊断引擎**：6 类单条故障画像 + A/B 明细拆解与三步决策报告
- 🔍 **全链路 Trace**：每次问答落盘 JSON 快照，演示时可直接展示检索与生成上下文
- 🧪 **7 个自动化回归测试脚本**，全部可一键自检

## 🚀 快速启动

主工程位于 [`rag_eval_demo/rag_eval/`](rag_eval_demo/rag_eval/)，完整说明见 **[rag_eval_demo/rag_eval/README.md](rag_eval_demo/rag_eval/README.md)**（环境变量、文件地图、自检命令、常见疑问均在其中）。

```powershell
cd rag_eval_demo/rag_eval

# 1) 配置密钥（先在 rag_eval_demo/rag_eval/ 下创建 .env，参考其 README 第二节）
#    DEEPSEEK_API_KEY / DASHSCOPE_API_KEY（选填，留空回退本地 BGE 嵌入）

# 2) 启动 Gradio 可视化工作台（浏览器自动打开 http://127.0.0.1:7860）
.\.venv\Scripts\python.exe app.py

# 3) 或跑命令行最小评测闭环
.\.venv\Scripts\python.exe evals.py
```

> 💡 内置测试集共 8 条样本：5 条正向覆盖 + 2 条换问法 + 1 条超纲拒答负样本，与知识库 5 条文档一一对应。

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
