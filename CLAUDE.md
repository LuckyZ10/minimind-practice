# MiniMind 学习实践区

> 这是我（学习者）跟随 **MiniMind** 项目「从 0 训练一个 LLM」的学习记录区。
> 本文件是**每次对话的上下文入口**——Claude 每次启动都会先读它，据此帮我推进学习、整理笔记、沉淀知识。

---

## 📚 学习背景

- **目标**：读懂 MiniMind **每一行核心代码** + 跑通**每一条训练/推理链路**（不是停在调库推理，而是理解底层）。
- **节奏**：4 周 / 28 天，每天约 40 分钟 ≈ 2 个学习单元。每周 6 天学习 + 1 天缓冲。
- **课表（权威来源，进度以此为准）**：[../github/minimind/CURRICULUM.md](../github/minimind/CURRICULUM.md)
- **源码仓库（只读参考）**：[../github/minimind/](../github/minimind/) ← **不要改动它**；我的所有实验、笔记、产出都放在本 `practice/` 目录。
- **开始日期**：2026-07-16

---

## 🗺️ 项目结构速查（源码在 `../github/minimind/`）

| 路径 | 作用 |
| --- | --- |
| [model/model_minimind.py](../github/minimind/model/model_minimind.py) | 主模型：Config / RMSNorm / RoPE / Attention / MLP / MoE / MiniMindForCausalLM |
| [model/model_lora.py](../github/minimind/model/model_lora.py) | LoRA 从 0 实现（W = W₀ + BA） |
| [model/tokenizer.json](../github/minimind/model/tokenizer.json) · [tokenizer_config.json](../github/minimind/model/tokenizer_config.json) | BPE + ByteLevel 分词器 |
| [dataset/lm_dataset.py](../github/minimind/dataset/lm_dataset.py) | PretrainDataset / SFTDataset / RL·Tool 数据加载 |
| [trainer/train_pretrain.py](../github/minimind/trainer/train_pretrain.py) · [train_full_sft.py](../github/minimind/trainer/train_full_sft.py) | 预训练 / 全参 SFT |
| [trainer/train_lora.py](../github/minimind/trainer/train_lora.py) · [train_dpo.py](../github/minimind/trainer/train_dpo.py) | LoRA 微调 / DPO 偏好对齐 |
| [trainer/train_ppo.py](../github/minimind/trainer/train_ppo.py) · [train_grpo.py](../github/minimind/trainer/train_grpo.py) · [train_agent.py](../github/minimind/trainer/train_agent.py) | 强化学习：PPO / GRPO / Agentic RL |
| [trainer/rollout_engine.py](../github/minimind/trainer/rollout_engine.py) · [trainer_utils.py](../github/minimind/trainer/trainer_utils.py) | rollout 生成后端 / LR调度·断点续训 |
| [trainer/train_distillation.py](../github/minimind/trainer/train_distillation.py) · [train_tokenizer.py](../github/minimind/trainer/train_tokenizer.py) | 白盒蒸馏 / 从 0 训分词器 |
| [scripts/serve_openai_api.py](../github/minimind/scripts/serve_openai_api.py) · [web_demo.py](../github/minimind/scripts/web_demo.py) | OpenAI 兼容服务 / Streamlit WebUI |
| [scripts/eval_toolcall.py](../github/minimind/scripts/eval_toolcall.py) · [chat_api.py](../github/minimind/scripts/chat_api.py) · [convert_model.py](../github/minimind/scripts/convert_model.py) | 工具调用评测 / API / 模型转换导出 |
| [eval_llm.py](../github/minimind/eval_llm.py) | 推理入口（`--load_from ./minimind-3`、`--weight full_sft`） |

---

## 🛠️ 本地环境（已就绪 · 2026-07-16）

- **Python**：3.14.4（系统全局，`D:\softwares\python314`）
- **虚拟环境**：`practice/.venv`（隔离）。所有命令用它，别用全局 python：
  - 跑脚本：`.venv/Scripts/python.exe <脚本>`
  - 装包：`.venv/Scripts/python.exe -m pip install <包>`
- **关键库**：torch `2.13.0+cu126`（**CUDA True**，RTX 4080 SUPER 16GB）/ transformers `5.14.1` / numpy `2.5.1` / einops / safetensors / accelerate
- **依赖清单**：[requirements_py314.txt](requirements_py314.txt)（分阶段、Python 3.14 兼容；原版旧 pin 如 `numpy==1.26.4` 在 3.14 无轮子，故放宽）
- **GitHub**：已推到自己私有仓库 https://github.com/LuckyZ10/minimind-practice（分支 `main`）
  - 推送已配 **Clash 代理 `http://127.0.0.1:7890`**（仓库本地配置；直连 github 被墙）。`git push` 直接可用。
  - 源码仓库 `../github/minimind/` 不受影响（它走 gitclone.com 镜像）。
- **后续按需装**：jieba/jsonlines/datasets（数据 Day11–16）、wandb 或 swanlab（训练日志 Day16）、streamlit/flask（部署 Day27）。

---

## 🎯 进度看板

> 每完成一天就把它标 `[x]`，并补上完成日期。`👉` 表示当前所在位置。

### W1 · 环境推理 + 模型结构（上）

- [x] ✅ Day 1 · 读 README 全链路 + 装环境 + 验证后端（CUDA True）— 完成 2026-07-16
- [ ] 👉 🔄 Day 2 · 下权重 + 跑 `eval_llm.py` 体验推理 + 目录对照表 — 之前由 Claude 代跑,**需自己重做才算完成**
- [ ] Day 3 · `MiniMindConfig` + `RMSNorm` + **RoPE**（手推旋转矩阵）
- [ ] Day 4 · `Attention`：Q/K/V、**GQA**、**KV Cache**、causal mask、FlashAttn
- [ ] Day 5 · `MLP`（SwiGLU）+ **MoE**（router / top-1 / 负载均衡 loss）
- [ ] Day 6 · notebook 动手：喂随机序列 print 每层 shape（懂了没的检验点）
- [ ] Day 7 · 🟢 缓冲日

### W2 · 模型结构（下）+ Tokenizer + 数据集

- [ ] Day 8 · `MiniMindModel` 主体 + `MiniMindForCausalLM`（lm_head / CE loss）
- [ ] Day 9 · 生成逻辑：GenerationMixin / chat template / sampling / `<think>`·`<tool_call>`
- [ ] Day 10 · 画完整结构图 + 前向数据流笔记 **【模型阶段自测】**
- [ ] Day 11 · `tokenizer_config.json` + `tokenizer.json` + `train_tokenizer.py`
- [ ] Day 12 · tokenizer 实操（中英文 token 比）+ `PretrainDataset`
- [ ] Day 13 · `SFTDataset`（**loss mask 只在 assistant 段**）+ RL/Tool 数据 **【数据阶段自测】**
- [ ] Day 14 · 🟢 缓冲日

### W3 · 预训练 + SFT + LoRA + DPO

- [ ] Day 15 · `trainer_utils.py` + 通读 `train_pretrain.py`
- [ ] Day 16 · 启动预训练看 loss + 通读 `train_full_sft.py`（关键差异 = loss mask）
- [ ] Day 17 · SFT 续训 + 用**自己训的权重**推理对比官方
- [ ] Day 18 · `model_lora.py`（从 0 推导）+ 通读 `train_lora.py`
- [ ] Day 19 · 跑 LoRA + 读 RLHF/RLAIF + `dpo.jsonl` 格式
- [ ] Day 20 · `train_dpo.py` + **手推 DPO 损失**
- [ ] Day 21 · 跑 DPO 看 reward_margin + `convert_model.py`

### W4 · 强化学习 + Agent + 蒸馏 + 部署（核心区，不压缩）

- [ ] Day 22 · `rollout_engine.py` + `train_grpo.py` 前半（组内相对优势）
- [ ] Day 23 · `train_grpo.py` 后半 + 跑 GRPO + ✍️ GRPO vs PPO
- [ ] Day 24 · `train_ppo.py`（critic / clipped obj / KL）+ ✍️ 三者对比 **【RL 阶段自测】**
- [ ] Day 25 · `train_agent.py`：多轮 Tool-Use 下的 Agentic RL
- [ ] Day 26 · `eval_toolcall.py` + `chat_api.py`（工具调用闭环）+ `train_distillation.py`
- [ ] Day 27 · `serve_openai_api.py` + `web_demo.py`（浏览器和自己模型聊天）
- [ ] Day 28 · ✍️ 毕业复盘：端到端架构图 + 拓展话题深入

---

## 🤝 给 Claude 的工作约定（**重要，每次都要遵守**）

> ⚠️ **最高原则（2026-07-16 学习者反馈，优先级最高）：我要自己动手学会，Claude 只做「引导 + 记录」，绝不代劳。**
> - **命令 / 代码由我亲自跑**：Claude 给出「该做什么、命令长什么样、预期看到什么」，让我执行；**不要替我 download / 跑脚本 / 写答案 / 抄代码**。
> - **我卡住或报错**：Claude 解释原因 + 把**错误点**记进 [知识沉淀.md → 踩坑记录](notes/知识沉淀.md) 和当日笔记「卡点」。
> - **我做对了**：Claude 确认 + 沉淀关键点，不抢答。
> - **该 Claude 讲的尽管讲**：概念讲解、源码逐行解释、画结构图、shape 推导——这是引导不是代劳。
> - **🚫 不主动执行任何命令 / 脚本 / 安装 / 下载**（Bash、pip、git、python 脚本、下载等）——**只有学习者明确说「跑 / 执行 / 帮我跑」时才跑**；读源码用于讲解除外。给指令即可，让学习者亲手敲。
> - **📝 每天记录 SOP**：当日笔记写一份**可复现的标准操作流程**（步骤 + 命令 + 预期结果），并汇总到 [notes/SOP.md](notes/SOP.md) 作为长期 runbook。

我在一次会话里通常会做下面几件事之一，请按对应方式响应：

| 我说/我做 | 你（Claude）该做的 |
| --- | --- |
| **「今天学了 Day X / 报告今日所学」** | 按下面的**每日笔记模板**，把我的零散输入整理成 [notes/W?/day-XX-标题.md](notes/)；提炼 3–5 个关键点；若涉及可复用概念，**同步更新** [notes/知识沉淀.md](notes/知识沉淀.md) 对应小节 |
| **「帮我讲讲 / 这段代码什么意思」** | 直接读 `../github/minimind/` 对应源码逐行解释，标注 shape 变化，用 `文件:行号` 链接 |
| **「训练卡住 / 报错了」** | 先看报错与相关源码，定位问题再给最小修改建议；**不要改源码仓库**，改也要复制到 practice 下实验 |
| **「总结一下 / 沉淀」** | 把近期笔记去重、提炼，写进 [notes/知识沉淀.md](notes/知识沉淀.md)，并在本文件进度看板更新状态 |

**硬规则：**

1. **语言**：笔记中文为主，术语保留英文（RoPE、KV Cache、loss mask、advantage 等）。
2. **沉淀而非堆砌**：跨天复用的概念/公式/shape 推导 → 只在 [notes/知识沉淀.md](notes/知识沉淀.md) 存一份，每日笔记里用「见 [[知识沉淀#小节]]」引用。
3. **诚实标注**：我没真正跑通 / 没真懂的地方，标 `⚠️ 待验证`，不要替我粉饰成「已完成」。
4. **进度同步**：完成一天 → 本文件进度看板打 `[x]` + 写完成日期；同时把 `👉` 移到下一天。
5. **源码只读**：`../github/minimind/` 是参考仓库，**绝不改动**；实验代码请放在 `practice/` 下（如 `practice/exp/`）。
6. **引用格式**：源码位置用相对路径 markdown 链接，例：[model_minimind.py:42](../github/minimind/model/model_minimind.py#L42)。
7. **没 GPU**：可调最小 `batch_size` / `max_seq_len` / `epoch` 跑通流程，目标是**理解**不是刷榜。
8. **训练跨天**：40 分钟跑不完一个 epoch 是正常的，用 `--from_resume 1` 续训。

---

## 📁 笔记体系

```
practice/
├── CLAUDE.md              ← 本文件（上下文入口 + 进度 + 约定）
├── notes/
│   ├── _模板.md           ← 每日笔记模板（复制它开新一天）
│   ├── 知识沉淀.md        ← 跨天积累的核心概念库（长期演进）
│   ├── README.md          ← notes 目录说明
│   ├── W1/  ~  W4/        ← 按周分文件夹，文件名 day-XX-标题.md
│   └── day-XX-标题.md     ← 每天一篇，对应课表一天
└── assets/                ← 截图、loss 曲线、手画结构图等
```

**命名约定**：`day-01-环境与推理准备.md`（两位数序号 + 简短中文标题，与课表 Day 编号一一对应）。

---

## 📝 每日笔记模板（内嵌备份，与 notes/_模板.md 一致）

```markdown
# Day X · <标题>（对应课表 Day X）

- 日期：YYYY-MM-DD
- 用时：约 __ 分钟
- 类型：📖 读代码 / 🧪 动手跑 / ✍️ 写笔记画图

## 今日目标
<抄一句课表里这天的任务>

## 学到了什么（3–5 个关键点）
1. ...
2. ...

## 代码走读 / shape 推导
<关键片段 + 每步 shape，引用源码 文件:行号>

## 动手验证 / 跑通情况
<命令 + 输出截图放 assets/，或 loss 趋势。没跑通就写 ⚠️ 待验证 + 原因>

## 卡点 & 疑问
- ...

## 沉淀到知识库
- RoPE 推导 → 见 [[知识沉淀#RoPE 旋转位置编码]]
```

---

*最后更新：2026-07-16 · 当前进度：Day 1 未开始*
