# prepare_dataset_new.py
# Build + tokenize CIF datasets for causal LM training (LLaMA-3 style)

"""
This script is doing two things:
Sanity-check tue tokenizer (especially the custom token <|end_of_cif|>), and
Turn train.txt / valid.txt / test.txt into a Hugging Face DatasetDict, 
then tokenize it into the fields that LLaMA-style fine-tuning expects (input_ids, attention_mask, …), 
and finally save it to disk for training.
"""


from datasets import load_dataset
from transformers import AutoTokenizer, AutoConfig
import numpy as np

TOKENIZER_DIR = "./Meta-Llama-3-8B-cif-tokenizer"
BASE_MODEL_DIR = "./Meta-Llama-3-8B"  # only used to read max_position_embeddings
OUT_DIR = "./cif_llama3_tokenized"

NUM_PROC = 16

# ----------------------------
# Step 1: Load tokenizer
# ----------------------------
tokenizer = AutoTokenizer.from_pretrained(
    TOKENIZER_DIR,
    use_fast=True,
)

# Many decoder-only models don’t have a pad token; reuse EOS as PAD
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Make truncation/padding behavior explicit
tokenizer.truncation_side = "right"
tokenizer.padding_side = "right"

# ----------------------------
# Step 2: Sanity check tokenizer
# ----------------------------
print("Type of tokenizer:", type(tokenizer))
print("Vocab size:", len(tokenizer))
print("Has <|end_of_cif|>?", "<|end_of_cif|>" in tokenizer.get_vocab())
print("<|end_of_cif|> ID:", tokenizer.convert_tokens_to_ids("<|end_of_cif|>"))

end_id = tokenizer.convert_tokens_to_ids("<|end_of_cif|>")

# ----------------------------
# Step 3: Load raw datasets (one CIF per line)
# ----------------------------
"""
This only works properly if each CIF sample is stored on one line:
data_... \n _cell_length_a ... \n ... <|end_of_cif|>
where the newlines are escaped (\n) inside the line, rather than actual line breaks.
"""

data_files = {
    "train": "../dataset_crystal_cifs/train.txt",
    "validation": "../dataset_crystal_cifs/valid.txt",
    "test": "../dataset_crystal_cifs/test.txt",
}

raw_datasets = load_dataset("text", data_files=data_files)
print("raw_datasets:")
print(raw_datasets)

# ----------------------------
# Step 3.5: Token length stats (NO truncation)
# NOTE: This can be expensive for very large datasets.
# ----------------------------
def add_token_len(examples):
    enc = tokenizer(
        examples["text"],
        truncation=False,
        padding=False,
    )
    return {"token_len": [len(ids) for ids in enc["input_ids"]]}

token_len_datasets = raw_datasets.map(add_token_len, batched=True, num_proc=NUM_PROC)

for split in ["train", "validation", "test"]:
    token_lengths = token_len_datasets[split]["token_len"]
    max_len = max(token_lengths)
    p99 = np.percentile(token_lengths, 99)
    print(f"{split}: max token length = {max_len}, 99th percentile = {p99:.2f}")

# ----------------------------
# Step 4: Tokenize with truncation + filter
# ----------------------------
try:
    cfg = AutoConfig.from_pretrained(BASE_MODEL_DIR)
    print("cfg.max_position_embeddings =", getattr(cfg, "max_position_embeddings", None))
    MAX_LENGTH = int(getattr(cfg, "max_position_embeddings", 4096))
except Exception:
    MAX_LENGTH = 4096

print("Using MAX_LENGTH =", MAX_LENGTH)

def tokenize_fn(examples):
    enc = tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
    )
    enc["has_end"] = [end_id in ids for ids in enc["input_ids"]]
    return enc

tokenized = raw_datasets.map(
    tokenize_fn,
    batched=True,
    remove_columns=["text"],
    num_proc=NUM_PROC,
)

# ---- FIXED DEBUG: count missing BEFORE filtering ----
missing_train = tokenized["train"].filter(lambda x: not x["has_end"], num_proc=NUM_PROC).num_rows
missing_valid = tokenized["validation"].filter(lambda x: not x["has_end"], num_proc=NUM_PROC).num_rows
missing_test = tokenized["test"].filter(lambda x: not x["has_end"], num_proc=NUM_PROC).num_rows
print(
    "Missing <|end_of_cif|> after truncation (pre-filter):",
    {"train": missing_train, "validation": missing_valid, "test": missing_test},
)

# Keep only samples that still include the end marker token after truncation
tokenized = tokenized.filter(lambda x: x["has_end"], num_proc=NUM_PROC)

# Debug: check max tokenized length (sampled) AFTER filtering
def get_max_len(ds, n=20000):
    if n is not None:
        ds = ds.select(range(min(n, ds.num_rows)))
    return max(len(x) for x in ds["input_ids"])

print(
    "Max len (sampled):",
    get_max_len(tokenized["train"]),
    get_max_len(tokenized["validation"]),
    get_max_len(tokenized["test"]),
)

# Remove the temporary column before saving
tokenized = tokenized.remove_columns(["has_end"])

# Debug: rows kept/dropped
print(
    "Raw rows:",
    raw_datasets["train"].num_rows,
    raw_datasets["validation"].num_rows,
    raw_datasets["test"].num_rows,
)
print(
    "Kept rows:",
    tokenized["train"].num_rows,
    tokenized["validation"].num_rows,
    tokenized["test"].num_rows,
)
print(
    "Dropped rows:",
    raw_datasets["train"].num_rows - tokenized["train"].num_rows,
    raw_datasets["validation"].num_rows - tokenized["validation"].num_rows,
    raw_datasets["test"].num_rows - tokenized["test"].num_rows,
)

print(tokenized)
tokenized.save_to_disk(OUT_DIR)

raw_datasets.cleanup_cache_files()

