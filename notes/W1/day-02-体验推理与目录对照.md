# Day 2 · 体验推理 + 目录对照（对应课表 Day 2）

- **日期**：2026-07-16
- **用时**：约 __ 分钟
- **类型**：🧪 动手跑 + ✍️ 写笔记
- **课表条目**：见 [CURRICULUM.md Day 2](../../../github/minimind/CURRICULUM.md)

---

## 🎯 今日目标

下载 `minimind-3` 权重，跑 `eval_llm.py` 体验推理、建立直觉；浏览目录画「文件 → 训练阶段」对照表。

---

## 🧪 动手验证：跑通官方模型推理

**权重**：`minimind-3`（transformers 格式）下载到 `practice/minimind-3`，仅取推理必需的 7 个文件（跳过图片/README），其中 `model.safetensors` = **121.9 MB**。

**命令**（从源码仓库目录跑，权重指向 practice，**源码仓库零改动**；`PYTHONDONTWRITEBYTECODE=1` 不留 `__pycache__`）：
```bash
cd github/minimind
PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 \
  practice/.venv/Scripts/python.exe eval_llm.py \
  --load_from "E:/.../practice/minimind-3" --max_new_tokens 200
# 启动后选 [0] 自动测试 → 跑 8 个预设 prompt
```

**结果**：
- `Model Params: 63.91M` ✓
- 速度 **~88–105 tokens/s**（RTX 4080 SUPER，bf16）
- 8 个 prompt 全部生成回复，未报错。

> ⚠️ 待验证：手动模式 `[1]` + 多轮 `--historys` 还没试（自动测试已足够建立直觉）。

### 模型质量直觉（诚实记录，最重要的一块）

64M 是**极小**模型，能"说人话"但能力有限：

| Prompt | 表现 | 判断 |
| --- | --- | --- |
| 写斐波那契函数 | ✅ 代码完全正确 | 结构化任务还行 |
| 为什么天空是蓝色 | ⚠️ 基本答错（胡扯视力/光线偏移，没讲瑞利散射） | 知识薄弱 |
| 解释光合作用 | ⚠️ 开头蹦英文乱码，后半才像样 | 不稳定 |
| 美食/猫狗对比 | 🟡 像样但有重复、被 200 token 截断 | 长度/采样受限 |

> 💡 **关键直觉**：64M 够"跑通全链路"、能说人话，但**知识和推理弱** → 这正是后续 SFT（教知识）→ 对齐（价值观）→ 更大数据要解决的事。亲眼看到"为什么要训练"。

---

## ✍️ 「文件 → 训练阶段」对照表

> 全部位于源码仓库 `../github/minimind/`（只读）。我的实验/产出在 `practice/`。

| 文件 / 目录 | 训练阶段 | 作用（一句话） |
| --- | --- | --- |
| `model/model_minimind.py` | **全阶段·模型定义** | Config / RMSNorm / RoPE / Attention(GQA) / MLP / MoE / ForCausalLM |
| `model/model_lora.py` | LoRA 微调 | LoRA 从 0 实现（W = W₀ + BA） |
| `model/tokenizer.json`·`tokenizer_config.json` | 全阶段·分词 | BPE + ByteLevel，词表 6400 |
| `dataset/lm_dataset.py` | 数据 | PretrainDataset / SFTDataset / RL·Tool 数据加载 |
| `trainer/train_pretrain.py` | ① 预训练 | next-token，产出 `pretrain_*.pth` |
| `trainer/train_full_sft.py` | ② SFT | loss 只在 assistant 段，产出 `full_sft_*.pth` |
| `trainer/train_lora.py` | LoRA | 参数高效微调 |
| `trainer/train_dpo.py` | ③ 对齐·DPO | 偏好优化（chosen/rejected） |
| `trainer/train_ppo.py`·`train_grpo.py` | ③ 对齐·RL | PPO / GRPO（rollout + advantage） |
| `trainer/train_agent.py` | Agentic RL | 多轮 Tool-Use 下的 RL |
| `trainer/train_distillation.py` | 蒸馏 | 白盒蒸馏（大模型 logits） |
| `trainer/train_tokenizer.py` | 分词器训练 | 从 0 训 BPE（不建议重训） |
| `trainer/rollout_engine.py` | RL·生成后端 | rollout（让模型自生成） |
| `trainer/trainer_utils.py` | 全阶段·工具 | LR 调度 / checkpoint / `--from_resume` |
| `scripts/eval_toolcall.py` | 评测 | 工具调用闭环评测 |
| `scripts/serve_openai_api.py` | ④ 部署 | OpenAI 兼容服务端 |
| `scripts/web_demo.py` | ④ 部署 | Streamlit WebUI |
| `scripts/convert_model.py` | 导出 | LoRA 合并 / 转 transformers 格式 |
| `scripts/chat_api.py` | 推理·API | 简单 API 调用 |
| `eval_llm.py` | ④ 推理 | 推理入口（`--load_from`/`--weight`） |

---

## ❓ 卡点 & 疑问

- 模型有时开头乱码/重复 —— 是采样参数（temperature/top_p）问题，还是模型太小？→ 留到 Day 9 读生成逻辑时验证。
- `--load_from` 靠路径里有没有 `"model"` 字符串区分两种加载模式（[eval_llm.py:14](../../../github/minimind/eval_llm.py#L14)），有点 hacky，记一笔。

---

## 📦 沉淀到知识库

- 推理命令（从源码仓库跑 + 权重放 practice）+ 模型质量直觉 → 本文。
- 文件→阶段对照表 → 本文（CLAUDE.md 的「项目结构速查」是它的精简版）。
