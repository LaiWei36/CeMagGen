"""Rebuild the deployed CIF-LLaMA, the model that generated every structure of the paper, from the released adapter
Llama-3-8B-CIF-LLaMA and Meta-Llama-3-8B, and check it tensor by tensor.

1. Get the three parts of the adapter's weights (from --parts, or downloaded from the repository's release) and check
   the size and SHA-256 of each against cif_llama_adapter_parts.tsv.
2. Join them into adapter_model.safetensors beside the adapter's configuration and the extended tokenizer of adapter/,
   and check the joined file.
3. Merge the adapter into Meta-Llama-3-8B as ../finetune/merge_llama_3_8B_with_lora_new.py does: the base in bfloat16,
   its embeddings resized to the 128,545 tokens of the tokenizer, PEFT's merge_and_unload.
4. Check the 291 tensors of the merge against cif_llama_merged_tensors.tsv. The 67 tensors that the merge copies (the
   norms, the embedding, the output head) must match bit for bit. The 224 projection matrices into which the LoRA
   updates are added may round differently on other hardware; they pass when their float64 sum of squares agrees to
   a relative 1e-6.
5. Save the merged model and its tokenizer, only if every tensor passes (unless --force).

Meta-Llama-3-8B is not downloaded here: get it from Meta, or from Hugging Face (meta-llama/Meta-Llama-3-8B) after
accepting Meta's license, and pass its folder with --base.

Usage: python get_cif_llama.py --base <Meta-Llama-3-8B folder> --out <new folder for the merged model>
           [--parts <folder holding the three parts>] [--work <working folder, default ./cif_llama_work>]
           [--release-url <URL of the release's files>] [--device cuda|cpu] [--force]
"""
import argparse
import csv
import hashlib
import os
import shutil
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE_URL = "https://github.com/LaiWei36/CeMagGen/releases/download/cif-llama-adapter-v1/"
PARTS_TSV = os.path.join(HERE, "cif_llama_adapter_parts.tsv")
TENSORS_TSV = os.path.join(HERE, "cif_llama_merged_tensors.tsv")
ADAPTER_DIR = os.path.join(HERE, "adapter")
ADAPTER_FILES = ("adapter_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
JOINED = "adapter_model.safetensors"
REL_TOL = 1e-6


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def matches(path, row):
    return os.path.isfile(path) and os.path.getsize(path) == int(row["bytes"]) and sha256_file(path) == row["sha256"]


def download(url, dest):
    tmp = dest + ".download"
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as out:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        for chunk in iter(lambda: r.read(1 << 24), b""):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 2 ** 20:,.0f} of {total / 2 ** 20:,.0f} MiB", end="", flush=True)
    print()
    os.replace(tmp, dest)


def get_adapter(args):
    rows = read_tsv(PARTS_TSV)
    whole = next(r for r in rows if r["file"] == JOINED)
    parts = [r for r in rows if r["file"] != JOINED]
    adapter = os.path.join(args.work, "adapter")
    os.makedirs(adapter, exist_ok=True)
    for f in ADAPTER_FILES:
        shutil.copy2(os.path.join(ADAPTER_DIR, f), os.path.join(adapter, f))
    joined = os.path.join(adapter, JOINED)
    if matches(joined, whole):
        print(f"{JOINED} is already in {adapter} and matches")
        return adapter
    paths = []
    for r in parts:
        p = os.path.join(args.parts or args.work, r["file"])
        if not os.path.isfile(p):
            if args.parts:
                sys.exit(f"{r['file']} is not in {args.parts}")
            if "<owner>" in args.release_url:
                sys.exit("The release URL still has the placeholder <owner>/<repository>: pass --release-url, or "
                         "download the three parts from the release by hand and pass their folder with --parts.")
            download(args.release_url.rstrip("/") + "/" + r["file"], p)
        if not matches(p, r):
            sys.exit(f"{r['file']}: size or SHA-256 differs from cif_llama_adapter_parts.tsv (an incomplete download?)")
        print(f"ok {r['file']}")
        paths.append(p)
    h, n = hashlib.sha256(), 0
    with open(joined + ".partial", "wb") as out:
        for p in paths:
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    out.write(chunk)
                    h.update(chunk)
                    n += len(chunk)
    if n != int(whole["bytes"]) or h.hexdigest() != whole["sha256"]:
        sys.exit(f"the joined {JOINED} does not match cif_llama_adapter_parts.tsv")
    os.replace(joined + ".partial", joined)
    print(f"ok {JOINED} ({n:,} bytes) in {adapter}; the three parts are no longer needed")
    return adapter


def sum_of_squares(t):
    import torch
    flat, q = t.reshape(-1), 0.0
    for i in range(0, flat.numel(), 1 << 24):
        c = flat[i:i + (1 << 24)].double()
        q += float(torch.dot(c, c))
    return q


def check_tensors(sd, rows):
    """Compare a state dict with the table of the deployed merge; returns (bit-identical count, rounding, failed)."""
    import torch
    failed = [(n, "missing from the merge") for n in sorted(set(rows) - set(sd))]
    failed += [(n, "not in the deployed merge") for n in sorted(set(sd) - set(rows))]
    exact, rounding = 0, []
    for name in sorted(set(rows) & set(sd)):
        r = rows[name]
        t = sd[name].detach().to("cpu").contiguous()
        if t.dtype != torch.bfloat16 or "x".join(map(str, t.shape)) != r["shape"]:
            failed.append((name, f"{t.dtype} {tuple(t.shape)}, expected BF16 {r['shape']}"))
            continue
        if hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest() == r["sha256"]:
            exact += 1
            continue
        rel = abs(sum_of_squares(t) - float(r["sumsq"])) / float(r["sumsq"])
        if r["kind"] == "merged" and rel <= REL_TOL:
            rounding.append((name, rel))
        else:
            failed.append((name, f"{r['kind']} tensor differs (sum of squares off by a relative {rel:.1e})"))
    return exact, rounding, failed


def main():
    ap = argparse.ArgumentParser(description="Rebuild and check the deployed CIF-LLaMA from the released adapter.")
    ap.add_argument("--base", required=True, help="folder of Meta-Llama-3-8B (Hugging Face format)")
    ap.add_argument("--out", required=True, help="new folder for the merged model")
    ap.add_argument("--parts", help="folder that already holds the three parts")
    ap.add_argument("--work", default="./cif_llama_work", help="working folder for the parts and the joined adapter")
    ap.add_argument("--release-url", default=RELEASE_URL, help="URL of the release's files")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    ap.add_argument("--force", action="store_true", help="save the merged model even if a tensor fails the check")
    args = ap.parse_args()
    if os.path.isdir(args.out) and os.listdir(args.out):
        sys.exit(f"{args.out} exists and is not empty")
    rows = {r["tensor"]: r for r in read_tsv(TENSORS_TSV)}
    adapter = get_adapter(args)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(adapter, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    vocab = int(rows["model.embed_tokens.weight"]["shape"].split("x")[0])
    if len(tokenizer) != vocab:
        sys.exit(f"the tokenizer has {len(tokenizer)} tokens, expected {vocab}")
    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device)
    base.resize_token_embeddings(len(tokenizer))
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    merged.eval()

    exact, rounding, failed = check_tensors(merged.state_dict(), rows)
    print(f"{exact} of {len(rows)} tensors match the deployed merge bit for bit")
    if rounding:
        print(f"{len(rounding)} merged projection matrices differ by rounding only (largest relative difference in "
              f"the sum of squares {max(x[1] for x in rounding):.1e})")
    for name, why in failed:
        print(f"FAILED {name}: {why}")
    if failed and not args.force:
        sys.exit("The merge does not reproduce the deployed CIF-LLaMA, so nothing is saved. Check that --base is "
                 "Meta-Llama-3-8B itself (not Llama 3.1 and not an instruct model).")
    merged.save_pretrained(args.out, safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(args.out)
    print(f"saved the merged model to {args.out}")


if __name__ == "__main__":
    main()
