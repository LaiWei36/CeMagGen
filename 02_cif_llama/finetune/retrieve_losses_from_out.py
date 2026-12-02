# This program retrieves losses (both training and eval losses) from the trace file of LLAMA-3 training using CIF data


import re
import pandas as pd

LOG_FILE = "slurm-18857609.out"

# Remove ANSI escape sequences like "\x1b[A"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

# Grab simple dict-like blobs: {...}
DICT_RE = re.compile(r"\{[^{}]*\}")

# Float pattern (supports scientific notation)
FLOAT_RE = r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"

def extract_key(d: str, key: str):
    m = re.search(rf"'{re.escape(key)}':\s*{FLOAT_RE}", d)
    return float(m.group(1)) if m else None

train_rows = []
eval_rows = []

with open(LOG_FILE, "r", errors="ignore") as f:
    for line_no, line in enumerate(f, start=1):
        line = ANSI_RE.sub("", line)

        for m in DICT_RE.finditer(line):
            d = m.group(0)

            # Eval dict
            if "'eval_loss'" in d:
                row = {
                    "line": line_no,
                    "eval_loss": extract_key(d, "eval_loss"),
                    "epoch": extract_key(d, "epoch"),
                    "eval_runtime": extract_key(d, "eval_runtime"),
                    "eval_samples_per_second": extract_key(d, "eval_samples_per_second"),
                    "eval_steps_per_second": extract_key(d, "eval_steps_per_second"),
                }
                # keep only if we actually got eval_loss
                if row["eval_loss"] is not None:
                    eval_rows.append(row)

            # Train dict (avoid double-counting eval lines that might also contain 'loss')
            elif "'loss'" in d:
                row = {
                    "line": line_no,
                    "loss": extract_key(d, "loss"),
                    "epoch": extract_key(d, "epoch"),
                    "learning_rate": extract_key(d, "learning_rate"),
                    "grad_norm": extract_key(d, "grad_norm"),
                }
                if row["loss"] is not None:
                    train_rows.append(row)

train_df = pd.DataFrame(train_rows)
eval_df  = pd.DataFrame(eval_rows)

print(f"Found {len(train_df)} training loss records and {len(eval_df)} eval_loss records.")
print("\nTraining losses (head):")
print(train_df.head())
print("\nEval losses (head):")
print(eval_df.head())

# Optional: save to CSV
train_df.to_csv("train_losses.csv", index=False)
eval_df.to_csv("eval_losses.csv", index=False)
print("\nWrote: train_losses.csv, eval_losses.csv")

