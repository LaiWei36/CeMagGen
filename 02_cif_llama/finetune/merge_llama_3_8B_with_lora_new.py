
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL_DIR = "./Meta-Llama-3-8B"
TOKENIZER_DIR = "./Meta-Llama-3-8B-cif-tokenizer"
ADAPTER_DIR = "./llama3-8b-cif-lora"  # or your final LoRA output dir
OUT_DIR = "./llama3-8b-cif-merged"

device = "cuda:0" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_DIR,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
).to(device)


"""
base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_DIR,
    torch_dtype=torch.float16,
    device_map="cpu",
    low_cpu_mem_usage=True,
)
"""

base.resize_token_embeddings(len(tokenizer))

peft_model = PeftModel.from_pretrained(base, ADAPTER_DIR)
#peft_model = PeftModel.from_pretrained(base, ADAPTER_DIR, device_map="cpu")
merged = peft_model.merge_and_unload()
merged.eval()

merged.save_pretrained(OUT_DIR, safe_serialization=True, max_shard_size="4GB")
tokenizer.save_pretrained(OUT_DIR)

print("Saved merged model to:", OUT_DIR)


