# Day 1 · 环境与推理准备（对应课表 Day 1）

- **日期**：2026-07-16
- **用时**：约 __ 分钟（进行中）
- **类型**：📖 读代码 + 🧪 动手跑环境
- **课表条目**：见 [CURRICULUM.md Day 1](../../../github/minimind/CURRICULUM.md)

---

## 🎯 今日目标

> 读 `README.md` 的项目介绍 + 快速开始 + 数据介绍（约 1–551 行），理清「数据→预训练→SFT→对齐→推理」全链路；随后 `pip install -r requirements.txt` 并验证 `torch.cuda.is_available()`。

---

## 🧪 环境摸底（已干完）

| 项目 | 结果 |
| --- | --- |
| 操作系统 | Windows 11，bash (Git Bash) |
| Python | **3.14.4**（`D:\softwares\python314`），pip 26.1.2 |
| GPU | **NVIDIA RTX 4080 SUPER，16 GB 显存**，驱动 610.62 |
| conda / 其他 Python | 无（只有 3.14 一个） |

**关键判断**：3.14 很新，PyTorch 2.13.0 已提供 `cp314` 标准轮子（✅ 可装）；但 minimind 原版 `requirements.txt` 的旧 pin（如 `numpy==1.26.4`）无 3.14 轮子，**不能照搬**。

---

## 🧪 动手验证（进行中）

### 已完成
1. ✅ **创建隔离环境**：`practice/.venv`（不污染全局，删了可重来）
2. ✅ **升级 pip** → 26.1.2
3. ✅ **确认依赖策略**：分阶段装，已落到 [requirements_py314.txt](../../requirements_py314.txt)。核心脚本（`eval_llm.py` / `model_minimind.py` / `trainer_utils.py`）实际只 import `torch / transformers / numpy`，故先装最小核心，其余按需。

### ✅ 已完成验证（2026-07-16）
4. **torch（CUDA cu126）**：`2.13.0+cu126`，`cuda available: True`，CUDA 12.6，设备 RTX 4080 SUPER。
   - 首次 `pip install torch` 默认拿到 **CPU 版**（坑：`2.13.0+cpu`），已卸载，改用 `--index-url https://download.pytorch.org/whl/cu126` 重装。
   - 选 cu126 而非 cu130：生态库对 cu126 测试更充分，驱动 610.62 向下兼容。
5. **核心依赖**：`transformers 5.14.1 / numpy 2.5.1 / einops 0.8.2 / safetensors 0.8.0 / accelerate 1.14.0`（全部放宽 pin，pip 自选 3.14 兼容版）。
6. **端到端验证**：最小 config（`dim=64, n_layers=2, n_heads=2`）实例化 `MiniMindForCausalLM` → `.to('cuda')` → 喂随机 token `(2,16)` → 前向 logits `(2,16,6400)` on `cuda:0` ✓。
   - 命令：在源码仓库目录运行 `practice/.venv/Scripts/python.exe`，**只读导入** `model.model_minimind` + `model.model_lora`，未改动源码。

> ✅ 环境就绪：torch CUDA + transformers + minimind 模型导入 + 前向 全部跑通。

---

## ❓ 卡点 & 经验（值得记的坑）

- **坑 1：Python 3.14 + 旧 pin** —— `numpy==1.26.4`、`scikit_learn==1.5.1` 等无 cp314 轮子，直接 `pip install -r requirements.txt` 会失败。**解法**：放宽到 `>=`，让 pip 选 3.14 兼容版本。
- **坑 2：默认 torch 是 CPU 版** —— 必须显式用 `--index-url https://download.pytorch.org/whl/cu126` 才拿到 CUDA 版。
- **经验**：核心依赖比想象中轻，web/日志/RL 工具都是特定阶段才用，分阶段装更干净。

---

## 📖 README 阅读路线（1–551 行，全链路）

> 目标：把「数据→预训练→SFT→对齐→推理」刻进脑子。

- **项目介绍**：[README.md#L75](../../../github/minimind/README.md#L75)（minimind 是什么、为什么存在、覆盖哪些阶段）
- **快速开始**：
  - 第0步 环境：[README.md#L227](../../../github/minimind/README.md#L227)
  - Ⅰ 模型推理：[README.md#L235](../../../github/minimind/README.md#L235)（下权重 → CLI 推理 → WebUI）
  - Ⅱ 模型训练：[README.md#L273](../../../github/minimind/README.md#L273)（下数据 → 预训练 → SFT → 测试）
- **数据介绍**：
  - Tokenizer：[README.md#L369](../../../github/minimind/README.md#L369)
  - Pretrain 数据：[README.md#L396](../../../github/minimind/README.md#L396)
  - SFT 数据：[README.md#L421](../../../github/minimind/README.md#L421)
  - RL 数据：[README.md#L459](../../../github/minimind/README.md#L459)
  - 训练数据集汇总：[README.md#L482](../../../github/minimind/README.md#L482)

---

## 🧠 全链路梳理（已掌握 · 2026-07-16）

一句话：**数据 → 预训练 → SFT → 对齐 → 推理**。

- ① 预训练 `pretrain_t2t.jsonl`（`{"text":...}` → next-token）→ `pretrain_*.pth`
- ② SFT `sft_t2t.jsonl`（多轮 conversations）→ `full_sft_*.pth`（**loss 只在 assistant 段**）
- ③ 对齐：DPO（`dpo.jsonl` chosen/rejected）/ PPO·GRPO（`rlaif.jsonl`）/ Agentic（`agent_rl.jsonl`）
- ④ 推理：`eval_llm.py --weight full_sft`
- 🚀 快速复现 Zero：`pretrain_t2t_mini + sft_t2t_mini`（`max_seq_len≈768`）
- 🔁 续训 `--from_resume 1`；🖥️ 多卡 `torchrun`；📊 日志 swanlab（国内）

> 完整速查表（数据→脚本→产出→目标）见 [知识沉淀.md → 全局速查](../知识沉淀.md)。README 深处细节（各数据来源/开源协议）按需回查，不必死记。

## 💡 今日学习要点 & 我的问题（亲自读 README · 2026-07-16）

### 学习要点（自己读出来的）
- **minimind = 约 64M 的小 LLM**（GPT-3 的 1/2700），目标是「从 0 训练」让人真正理解，而非停在 LoRA 微调现成大模型——作者把这比作「教牛顿用智能手机，有趣但偏离本质」。
- **主线流程 + 权重接力**：下数据 → `train_pretrain.py`（出 `pretrain_*.pth`）→ `train_full_sft.py`（在其基础上出 `full_sft_*.pth`）→ `eval_llm.py --weight full_sft`。两个脚本是**串行接力**，不是各练各的。
- **三阶段各自的目的**（一句话钉死）：
  > **预训练给「能力」，SFT 给「格式/指令」，对齐给「品质/价值观」。**
- **三种数据格式**：pretrain `{"text":...}`、SFT `{"conversations":[...]}`、DPO `{chosen, rejected}`。

### 我的问题 & 解答（最值钱的部分）
1. **Q：预训练的目的是什么？**（一开始没看明白）
   → A：就是**「成语接龙」= next-token prediction**，让模型学会语言规律。产出的是会「续写」、还不会对话的权重。
2. **Q：DPO/RL 的目的？`chosen/rejected` 是不是就是奖励模型？**（搞混了）
   → A：① 目的是教模型**「答得更好、更符合人类偏好」**——SFT 只给一个示范答案，没教「哪种更好」；对齐用 chosen（好）vs rejected（坏）对比，教模型偏好好的（例：「怎么做炸弹」→ 学会拒绝而非教唆）。② **`chosen/rejected` 是偏好数据，不是 reward model**；DPO 的精髓恰恰是**不需要单独训 reward model**（把偏好直接融进策略，公式 Day 20 手推）。

> 这两个问题也已记进 [知识沉淀.md → 踩坑记录](../知识沉淀.md) 第 5、6 行，复盘时一起看。

---

## 📦 沉淀到知识库

- ✅ 全链路 + 四阶段产出表 + 数据集速查 → 已补进 [知识沉淀.md](../知识沉淀.md) 的「全局速查」。
- ✅ 今日学习要点 + 我的问题（pretrain/DPO 目的）→ 已记在本文上方。
- Python 3.14 环境坑 → 已记在本文 + [requirements_py314.txt](../../requirements_py314.txt)。
