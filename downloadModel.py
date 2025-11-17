from transformers import AutoTokenizer, AutoModelForCausalLM

model_dir = "/home/lx/crj/KG4medLLM/models"

# tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct",cache_dir = model_dir)
# model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct",cache_dir = model_dir)

# Load model directly
from transformers import AutoTokenizer, AutoModelForTokenClassification

tokenizer = AutoTokenizer.from_pretrained("lixin12345/chinese-medical-ner",cache_dir = model_dir)
model = AutoModelForTokenClassification.from_pretrained("lixin12345/chinese-medical-ner",cache_dir = model_dir)