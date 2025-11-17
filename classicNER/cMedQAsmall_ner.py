from ner import NER
import json

ner_model = NER('lixin12345/chinese-medical-ner',model_dir="/home/lx/crj/KG4medLLM/models")

with open('/home/lx/crj/KG4medLLM/datasets/cMedQA_small.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

for item in data:
    text = item['instruction']
    entities = ner_model.ner(text)
    decoded_entities = ner_model.decode_entities(text)
    item['entities'] = decoded_entities
    print(f"Processed text: {text}")
    print(f"Extracted entities: {decoded_entities}")

data_after_ner = data

with open('/home/lx/crj/KG4medLLM/datasets/cMedQA_small_ner.json', 'w', encoding='utf-8') as f:
    json.dump(data_after_ner, f, ensure_ascii=False, indent=4)