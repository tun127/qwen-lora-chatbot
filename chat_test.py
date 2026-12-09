from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import os
import warnings

warnings.filterwarnings("ignore")

# ===================== 模型路径 =====================
# 默认读取项目下的 qwen_model/，也可用环境变量 QWEN_MODEL_PATH 指定
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.getenv("QWEN_MODEL_PATH", os.path.join(BASE_DIR, "qwen_model"))

print("🚀 加载 Qwen2.5-0.5B-Instruct (超强中文模型)...")

# 加载分词器 (处理中文)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# 加载模型 (开启GPU加速)
# trust_remote_code=True 是 Qwen2.5 必需的
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    torch_dtype=torch.float16  # 4060专属，显存占用低
).to("cuda")
model.eval()

print("✅ 加载成功！现在你拥有一个真正的AI助手啦\n")

# ===================== 对话逻辑 =====================
while True:
    user_input = input("你：")
    if user_input.lower() in ["退出", "exit", "quit"]:
        print("👋 对话结束")
        break

    # 🔥 Qwen2.5 专属对话模板 (这是它能听懂指令的关键)
    # 格式：<|im_start|>user\n你说的话<|im_end|>\n<|im_start|>assistant\n
    prompt = f"<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    # 生成回复 (参数经过精细调优，保证不复读、不乱码)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,  # 回复长度
            temperature=0.7,  # 随机度
            top_p=0.8,  # 核采样
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.15  # 抑制重复
        )

    # 解码并打印回复
    response = tokenizer.decode(
        outputs[0][len(inputs.input_ids[0]):],
        skip_special_tokens=True  # 跳过特殊符号
    )
    print(f"🤖 机器人：{response}\n")