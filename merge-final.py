from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
 
# 1. 加载基础模型
base_model = AutoModelForCausalLM.from_pretrained(
    '/data/models/qwen2.5-7b',
    torch_dtype=torch.float16,
    device_map='auto',
    trust_remote_code=True
)
 
# 2. 加载适配器
peft_model = PeftModel.from_pretrained(
    base_model,
    'output/final_adapter'
)
 
# 3. 合并模型（关键步骤）
merged_model = peft_model.merge_and_unload()
 
# 4. 保存完整模型
merged_model.save_pretrained('output/final_pirate_model')
AutoTokenizer.from_pretrained('/data/models/qwen2.5-7b').save_pretrained('output/final_pirate_model')
 
print('✅ 模型已合并保存到 final_pirate_model 目录')
