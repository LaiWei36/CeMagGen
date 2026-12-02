# prepare_length.py  — run once, never again

#----------------------------------------
# group_by_length needs to know the length of every sequence before loading them, 
# so it can sort and group them efficiently. 
# It looks for this in the length column.
# This program calculates the "length" of each CIF in the dataset, and attaches it to the dataset
#----------------------------------------

# Note: It is needed to run this program ONCE.
# 

# prepare_length.py — run once, never again
import os
import shutil
from datasets import load_from_disk
from tqdm import tqdm

DATASET_DIR = "./cif_llama3_tokenized"
DATASET_DIR_NEW = "./cif_llama3_tokenized_with_length"

dataset = load_from_disk(DATASET_DIR)

# Check if length column already exists in all splits
all_have_length = all(
    "length" in dataset[split].column_names
    for split in ["train", "validation"]
)

all_have_length = False


if all_have_length:
    print("Length column already exists. Nothing to do.")
else:
    def add_length(batch):
        return {"length": [len(ids) for ids in batch["input_ids"]]}

    for split in tqdm(["train", "validation"], desc="Processing splits"):
        if "length" not in dataset[split].column_names:
            dataset[split] = dataset[split].map(
                add_length,
                batched=True,
                num_proc=128, # matches all available cores
                desc=f"Adding length to {split}",
            )
        else:
            tqdm.write(f"'{split}' already has length column, skipping.")

    # The real bottleneck is the group_by_length sort over 1.8M sequences,
    # Hence, pre-sort and save the dataset once
    for split in ["train", "validation"]:
        dataset[split] = dataset[split].sort("length")


    print("Saving dataset to disk...")
    dataset.save_to_disk(DATASET_DIR_NEW)

    # Swap: replace original with new
    print("Replacing original dataset...")
    shutil.rmtree(DATASET_DIR)
    os.rename(DATASET_DIR_NEW, DATASET_DIR)

    print("Done. Length column saved to:", DATASET_DIR)

