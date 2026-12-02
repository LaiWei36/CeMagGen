# This program plots the training and eval losses vs. epochs.
# The training and eval losses are in the files train_losses.csv and eval_losses.csv, respectively.

import pandas as pd
import matplotlib.pyplot as plt

train_csv = "train_losses.csv"
eval_csv  = "eval_losses.csv"

train_df = pd.read_csv(train_csv)
eval_df  = pd.read_csv(eval_csv)

# Keep only what we need and drop missing epochs/losses
train_df = train_df.dropna(subset=["epoch", "loss"]).sort_values("epoch")
eval_df  = eval_df.dropna(subset=["epoch", "eval_loss"]).sort_values("epoch")

# If there are multiple records at the same epoch, average them (common with frequent logging)
train_plot = train_df.groupby("epoch", as_index=False)["loss"].mean()
eval_plot  = eval_df.groupby("epoch", as_index=False)["eval_loss"].mean()

plt.figure(figsize=(10, 6))
plt.plot(train_plot["epoch"], train_plot["loss"], label="Train loss")
plt.plot(eval_plot["epoch"], eval_plot["eval_loss"], label="Eval loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Evaluation Loss vs. Epoch")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

