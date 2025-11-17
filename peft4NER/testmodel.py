from transformers import AutoModel, AutoTokenizer
import torch

# 正确的模型路径
model_path = "/home/lx/crj/KG4medLLM/peft4NER/qwen2.5-1.5B-instruct"

# 加载分词器
tokenizer = AutoTokenizer.from_pretrained(
    model_path, 
    trust_remote_code=True
)

# 加载模型
model = AutoModel.from_pretrained(
    model_path,
    torch_dtype=torch.float16,  # 使用半精度节省显存
    device_map="auto",          # 自动分配到GPU
    trust_remote_code=True      # 信任自定义代码
)

print("✅ 模型加载成功！")