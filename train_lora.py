import json
import os
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    Trainer
)
from peft import LoraConfig, get_peft_model

# ===================== 路径配置 =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_MODEL_PATH = os.getenv("QWEN_MODEL_PATH", os.path.join(BASE_DIR, "qwen_model"))
LORA_SAVE_PATH = os.getenv("LORA_SAVE_PATH", os.path.join(BASE_DIR, "lora_output"))
DATA_PATH = os.path.join(BASE_DIR, "human_style_data.json")
MAX_SEQ_LEN = 384

# 1. 加载数据
with open(DATA_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

# 2. 加载分词器
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"


# ===================== 【核心正确】数据处理（只训练女友回答） =====================
def format_and_tokenize(example):
    user = f"<|im_start|>user\n{example['question']}<|im_end|>\n"
    assistant = f"<|im_start|>assistant\n{example['answer']}<|im_end|>"
    full_text = user + assistant

    tokenized = tokenizer(
        full_text,
        truncation=True,
        max_length=MAX_SEQ_LEN,
        padding="max_length",
        return_length=True
    )

    # 关键：用户问题设为-100，模型不学习
    user_tokenized = tokenizer(user, truncation=True, max_length=MAX_SEQ_LEN)
    user_len = len(user_tokenized["input_ids"])
    labels = [-100] * user_len + tokenized["input_ids"][user_len:]
    labels += [-100] * (MAX_SEQ_LEN - len(labels))

    tokenized["labels"] = labels
    return tokenized


# 3. 加载基座模型（Windows 用 float32 兼容）
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    torch_dtype=torch.float32,  # Windows 专用
    device_map="auto",
    trust_remote_code=True
)

# 4. LoRA配置（不变）
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# 5. 数据处理
dataset = Dataset.from_list(data)
tokenized_data = dataset.map(format_and_tokenize, remove_columns=dataset.column_names)
collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# ===================== 【修复核心】Windows 兼容训练参数 =====================
training_args = TrainingArguments(
    output_dir=LORA_SAVE_PATH,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=2,
    learning_rate=5e-5,
    num_train_epochs=3,  # 小数据3轮足够
    # 👇 这两行是修复报错的关键！关闭FP16，改用Windows兼容优化器
    fp16=False,
    bf16=False,
    optim="adamw_hf",
    # 👆 以上是修改部分
    logging_steps=2,
    save_strategy="epoch",
    report_to="none",
    dataloader_pin_memory=False
)

# 7. 启动训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_data,
    data_collator=collator
)

trainer.train()
model.save_pretrained(LORA_SAVE_PATH)
print("✅ 训练完成！温柔女友LoRA已保存到：lora_girlfriend")