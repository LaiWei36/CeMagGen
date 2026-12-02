#!/usr/bin/env python3
# train_lora_cif.py
#
# Finetune LLaMA-3-8B on CIF text using LoRA, while ALSO saving learned
# embeddings + lm_head (critical for newly added CIF tokens like <|end_of_cif|>).
#
# Launch on 8 GPUs:
#   torchrun --nproc_per_node 8 train_lora_cif.py

import os
import torch

from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
)

# ----------------------------
# Repro / environment
# ----------------------------
set_seed(42)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ----------------------------
# Paths
# ----------------------------
BASE_MODEL_DIR = "./Meta-Llama-3-8B"
TOKENIZER_DIR  = "./Meta-Llama-3-8B-cif-tokenizer"
DATASET_DIR    = "./cif_llama3_tokenized"
OUTPUT_DIR     = "./llama3-8b-cif-lora"

# ----------------------------
# Tokenizer
# ----------------------------
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side  = "right"
tokenizer.truncation_side = "right"

# ----------------------------
# Dataset
# ----------------------------
dataset  = load_from_disk(DATASET_DIR)
train_ds = dataset["train"]
eval_ds  = dataset["validation"]

# ----------------------------
# Base model (DDP-friendly: no device_map="auto")
# ----------------------------
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_DIR,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
)

# Resize embeddings to match tokenizer vocab (critical for added CIF tokens)
model.resize_token_embeddings(len(tokenizer))

# ----------------------------
# LoRA config
# modules_to_save ensures embed_tokens + lm_head are saved with the adapter
# ----------------------------
added_vocab    = tokenizer.get_added_vocab()
cif_token_ids  = sorted(added_vocab.values())
print(f"Number of added CIF tokens to train: {len(cif_token_ids)}")

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    trainable_token_indices={"embed_tokens": cif_token_ids},
    modules_to_save=["lm_head"],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Required when gradient_checkpointing=True
model.config.use_cache = False

# ----------------------------
# Data collator (causal LM)
# ----------------------------
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

# ----------------------------
# Training arguments for 8x H200 (141 GB/GPU, 2 TB RAM)
# ----------------------------
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    overwrite_output_dir=True,

    # Batch / optimisation
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=2,   # effective global batch = 2 * 8 * 2 = 32

    learning_rate=1e-4,
    weight_decay=0.0,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    num_train_epochs=2,

    # Logging / eval / save
    logging_steps=20,
    eval_strategy="steps",
    eval_steps=5000,
    save_strategy="steps",
    save_steps=5000,
    save_total_limit=3,

    # Precision / performance
    bf16=True,
    fp16=False,
    gradient_checkpointing=True,

    # DDP
    ddp_find_unused_parameters=False,

    # Dataloader
    dataloader_num_workers=8,
    dataloader_pin_memory=True,

    report_to="none",
)

# ----------------------------
# Train
# ----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    data_collator=data_collator,
)

trainer.train()

# Save adapter + embed_tokens/lm_head
trainer.save_model(OUTPUT_DIR)

# Save tokenizer alongside (helps merge/inference scripts)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Done. Adapter + embed_tokens/lm_head saved to:", OUTPUT_DIR)


















