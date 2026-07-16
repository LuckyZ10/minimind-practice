# SOP 汇总（每日可复现操作流程 · runbook）

> 这里汇总每个学习日**亲手跑过的标准操作流程**：步骤 + 命令 + 预期结果。
> 目标：任何人（包括未来的自己）照着能复刻当天的工作。
> 命令默认在 `practice/` 目录下用 `.venv` 跑（Git Bash 语法）。

---

## Day 1 · 环境搭建与全链路认知（操作员级 SOP）

> ⚠️ 状态说明：当前机器的 Day 1 环境**已搭好**（`.venv` 存在、torch CUDA 已装）。
> 本 SOP 是**完整可复现流程**：想真重做就先 `rm -rf .venv` 再从 B.2 开始；只想验证就跑 B.6；只想学概念就做工序 A。

### 📋 工序概览
- **工时**：约 40 分钟（A 认知 15′ + B 环境 25′）
- **产出标准**：① 能用一句话讲清「数据→预训练→SFT→对齐→推理」；② `torch.cuda.is_available()` 返回 `True`
- **物料/工具**：Git Bash 终端、Python 3.14、Clash 代理(`127.0.0.1:7890`)、RTX 4080 SUPER
- **前置确认**：终端输入 `python --version` → 显示 `Python 3.14.x`

---

### 🅰️ 工序 A · 建立全链路认知（读 README，约 15 分钟）

| 步 | 动作 | 检查点（能答出才算过） |
| --- | --- | --- |
| A.1 | 打开 [README.md](../../github/minimind/README.md)，读**项目介绍** L75–113 | minimind 是什么？为什么要"从 0 训练"而不是只调库推理？ |
| A.2 | 读**快速开始** L212–365 | 在纸上画出主线：下数据 → 预训练 → SFT → 推理 |
| A.3 | 读**数据介绍** L367–551 | pretrain 数据长啥样(`{"text":...}`)？SFT 数据长啥样(`{"conversations":[...]}`)？ |

**异常处理**：某段读不懂 → **跳过细节继续推进**，先建全局观；细节留到对应 Day 精读。卡住超 1 天就跳。

---

### 🅱️ 工序 B · 搭建隔离环境（约 25 分钟）

**B.1 进入项目目录**
```bash
cd /e/Codex/3.LLMfinetune/1.minimind/practice
```
- ✅ 预期：终端提示符末尾变成 `practice`
- 🔧 异常：路径不对 → 用 `pwd` 看当前在哪，`ls` 确认有 `CLAUDE.md`

**B.2 创建虚拟环境**
```bash
python -m venv .venv
```
- ✅ 预期：无报错，生成 `.venv/` 目录
- 🔍 检查：`ls .venv/Scripts/` 能看到 `python.exe`
- 🔧 异常：`python: command not found` → 改用 `py -3.14 -m venv .venv`

**B.3 升级 pip**
```bash
.venv/Scripts/python.exe -m pip install --upgrade pip
```
- ✅ 预期：末尾显示 pip 版本号，无 `error`

**B.4 安装 CUDA 版 torch —— 关键工序，最易出错**
```bash
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
```
- ✅ 预期：下载 ~2.6GB，末尾 `Successfully installed ... torch-2.13.0+cu126`
- ⚠️ **必须带 `--index-url`**，否则默认装成 **CPU 版**（`+cpu`，CUDA 不可用）！
- 🔧 异常：下载中断/慢 → **重跑同一条命令**，pip 会用缓存续传

**B.5 安装核心依赖**
```bash
.venv/Scripts/python.exe -m pip install transformers numpy einops safetensors accelerate
```
- ✅ 预期：`Successfully installed ... transformers-5.x ...`

**B.6 验证 CUDA —— Day 1 最终质检点**
```bash
.venv/Scripts/python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
- ✅ 预期：`2.13.0+cu126 True`
- 🔍 检查：中间必须是 **`True`**。若是 `False` → 装成 CPU 版了，回 B.4 重做（带 `--index-url`）

---

### ✅ 完成标准（质检清单）
- [ ] 能用一句话讲清全链路（A 工序）
- [ ] `torch.cuda.is_available()` == `True`（B.6）
- [ ] 把今天踩的坑记进 [知识沉淀.md → 踩坑记录](知识沉淀.md)
- [ ] 在 [W1/day-01-环境与推理准备.md](W1/day-01-环境与推理准备.md) 记录心得

---


## Day 2 · 跑官方模型推理

> 前置：Day 1 环境就绪；Clash 代理开着

```bash
# 1. 下权重（走代理，只取推理必需的 7 个文件，约 122MB）
cd /e/Codex/3.LLMfinetune/1.minimind/practice
HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 \
  .venv/Scripts/python.exe -c "from huggingface_hub import snapshot_download as s; s('jingyaogong/minimind-3', local_dir='minimind-3', allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','special_tokens_map.json','chat_template.jinja','generation_config.json'])"

# 2. 跑推理（从【源码仓库】目录跑，权重指向 practice，源码零改动）
cd /e/Codex/3.LLMfinetune/1.minimind/github/minimind
PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 \
  ../../practice/.venv/Scripts/python.exe eval_llm.py \
  --load_from ../../practice/minimind-3 --max_new_tokens 200
# 启动后输入 0 → 自动跑 8 个预设 prompt
```
**预期**：`Model Params: 63.91M`，速度 ~88–105 tokens/s，输出中文回复（64M 小模型，质量有限属正常）。

---

<!-- 后续 Day 3+ 的 SOP 在学习者亲手跑完后，由 Claude 协助追加到这里 -->
