# Qwen2.5-0.5B LoRA 微调：中文日常对话

在 `Qwen2.5-0.5B-Instruct` 上做一次完整的 LoRA 微调实践，数据为中文日常对话风格，单卡 8GB 显存可跑（作者环境：RTX 4060 Laptop 8GB，Windows）。

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `train_lora.py` | LoRA 微调主脚本：数据处理、训练、保存权重 |
| `chat_test.py` | 加载基座模型做命令行多轮对话，用于对比微调前后效果 |
| `human_style_data.json` | 训练数据，`[{"question": ..., "answer": ...}, ...]` 格式 |

## 训练配置

| 项 | 值 |
| --- | --- |
| LoRA `r` / `alpha` | 8 / 16 |
| `target_modules` | `q_proj`、`v_proj` |
| `lora_dropout` | 0.05 |
| 学习率 | 5e-5 |
| Epoch | 3 |
| Batch / 梯度累积 | 1 / 2 |
| 最大长度 | 384 |

两个实现细节：

- **只对回复计算 loss**：把 user 段的 label 置为 `-100`，模型只学习 assistant 的回答，避免在问题上浪费拟合能力。
- **Windows 兼容**：关闭 fp16/bf16，使用 `adamw_hf` 优化器与 float32 加载，规避 Windows 下 bitsandbytes / apex 的依赖问题。

## 使用步骤

```bash
pip install -r requirements.txt
```

1. 把 `Qwen2.5-0.5B-Instruct` 放到项目下的 `qwen_model/` 目录（也可用环境变量 `QWEN_MODEL_PATH` 指向其他位置）
2. 开始训练：`python train_lora.py`，权重默认输出到 `lora_output/`（可用 `LORA_SAVE_PATH` 覆盖）
3. 训练完成后，把 LoRA 权重与基座模型一起加载即可对话
4. 想先看底座模型的效果：`python chat_test.py`

## 说明

- 仓库**不包含**基座模型和训练权重，`qwen_model/`、`lora_girlfriend/` 已在 `.gitignore` 中排除。
- 脚本按项目目录自动定位模型与数据，无需修改路径。
- `human_style_data.json` 共 98 条问答，属小样本演示集，实际训练建议扩充到数百条以上。
- 原始工程中的 `chat_lora.py` 为空文件，未收录。
