"""
Train the Option A composition LM (V1 spec §4).

Phase A (pretrain on Comp-Broad):
    python train.py --phase a --data .../comp_broad.csv --out_dir ckpt_phase_a
Phase B (fine-tune on Magnet-NNk, init from Phase A best):
    python train.py --phase b --data .../magnet_nnk.csv \
        --init_from ckpt_phase_a/best.pt --out_dir ckpt_phase_b

Self-test (no data files, CPU, ~1 min):
    python train.py --selftest
"""
import argparse
import csv
import math
import os
import random
import sys
import time

import torch

from model import CompositionLM, ModelConfig
from tokenizer import CompositionTokenizer

PHASE_DEFAULTS = {
    "a": dict(lr=3e-4, epochs=60, patience=8),
    "b": dict(lr=5e-5, epochs=300, patience=12),
}


def log(msg):
    print(f"[train] {msg}", flush=True)


# --------------------------------------------------------------------- data
def load_sequences(csv_path, seq_col="en_sequence", max_atoms=40):
    seqs, skipped = [], 0
    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        if seq_col not in (reader.fieldnames or []):
            raise SystemExit(f"column '{seq_col}' not in {csv_path}; "
                             f"columns: {reader.fieldnames}")
        for row in reader:
            s = (row[seq_col] or "").strip()
            if not s:
                continue
            if len(s.split()) > max_atoms:
                skipped += 1
                continue
            seqs.append(s)
    if skipped:
        log(f"skipped {skipped} sequences over {max_atoms} atoms")
    return seqs


def make_batches(encoded, batch_size, pad_id, shuffle=True, seed=0):
    order = list(range(len(encoded)))
    if shuffle:
        random.Random(seed).shuffle(order)
    for i in range(0, len(order), batch_size):
        chunk = [encoded[j] for j in order[i:i + batch_size]]
        T = max(len(c) for c in chunk)
        x = torch.full((len(chunk), T - 1), pad_id, dtype=torch.long)
        y = torch.full((len(chunk), T - 1), -100, dtype=torch.long)
        for r, ids in enumerate(chunk):
            t = len(ids)
            x[r, :t - 1] = torch.tensor(ids[:-1])
            y[r, :t - 1] = torch.tensor(ids[1:])
        yield x, y


@torch.no_grad()
def eval_loss(model, encoded, batch_size, pad_id, device):
    model.eval()
    tot, n = 0.0, 0
    for x, y in make_batches(encoded, batch_size, pad_id, shuffle=False):
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        k = int((y != -100).sum())
        tot += float(loss) * k
        n += k
    model.train()
    return tot / max(n, 1)


def lr_at(step, total, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    p = (step - warmup) / max(total - warmup, 1)
    return 0.1 * base_lr + 0.9 * base_lr * 0.5 * (1 + math.cos(math.pi * p))


# ------------------------------------------------------------------ training
def train(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    tok = CompositionTokenizer()

    seqs = load_sequences(args.data, args.seq_col)
    log(f"{len(seqs)} sequences from {args.data}")
    encoded = [tok.encode(s) for s in seqs]

    idx = list(range(len(encoded)))
    random.Random(args.seed).shuffle(idx)
    n_val = max(1, int(len(encoded) * args.val_frac))
    val = [encoded[i] for i in idx[:n_val]]
    trn = [encoded[i] for i in idx[n_val:]]
    log(f"train {len(trn)} / val {len(val)} (composition-disjoint by construction)")

    if args.init_from:
        ckpt = torch.load(args.init_from, map_location="cpu")
        cfg = ModelConfig(**ckpt["config"])
        model = CompositionLM(cfg)
        model.load_state_dict(ckpt["model"])
        log(f"initialized from {args.init_from} "
            f"(phase {ckpt.get('meta', {}).get('phase', '?')}, "
            f"val {ckpt.get('meta', {}).get('val_loss', float('nan')):.4f})")
    else:
        cfg = ModelConfig(vocab_size=tok.vocab_size, dim=args.dim,
                          n_layers=args.layers, n_heads=args.heads,
                          max_seq=args.max_seq)
        model = CompositionLM(cfg)
    model.to(device)
    log(f"model: dim={cfg.dim} layers={cfg.n_layers} heads={cfg.n_heads} "
        f"params={model.num_params()/1e6:.2f}M device={device}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1,
                            betas=(0.9, 0.95))
    steps_per_epoch = math.ceil(len(trn) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    # Warmup: 3 % of the scheduled steps (the recipe of every deployed run).
    # --warmup_steps overrides it for schedule probes only (added 2026-09-15;
    # default None keeps the behavior above unchanged).
    if getattr(args, "warmup_steps", None) is not None:
        warmup = int(args.warmup_steps)
    else:
        warmup = max(10, int(0.03 * total_steps))
    log(f"schedule: {steps_per_epoch} steps/epoch, horizon {args.epochs} epochs = "
        f"{total_steps} steps, warmup {warmup} steps ({warmup / steps_per_epoch:.1f} epochs), "
        f"cosine to 0.1 x peak lr {args.lr:g}")
    use_amp = device == "cuda"

    os.makedirs(args.out_dir, exist_ok=True)
    best_val, best_epoch, bad_evals, step = float("inf"), -1, 0, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        for x, y in make_batches(trn, args.batch_size, tok.pad_id,
                                 shuffle=True, seed=args.seed + epoch):
            x, y = x.to(device), y.to(device)
            lr = lr_at(step, total_steps, args.lr, warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            if use_amp:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
            else:
                _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        vl = eval_loss(model, val, args.batch_size, tok.pad_id, device)
        marker = ""
        if vl < best_val - 1e-4:
            best_val, best_epoch, bad_evals = vl, epoch, 0
            torch.save({"model": model.state_dict(),
                        "config": cfg.to_dict(),
                        "vocab": tok.vocab,
                        "meta": {"phase": args.phase, "data": args.data,
                                 "epoch": epoch, "val_loss": vl}},
                       os.path.join(args.out_dir, "best.pt"))
            marker = "  <- best (saved)"
        else:
            bad_evals += 1
        log(f"epoch {epoch:3d}  val {vl:.4f}  lr {lr:.2e}  "
            f"({time.time()-t0:.0f}s){marker}")
        if bad_evals >= args.patience:
            log(f"early stop: no val improvement for {args.patience} epochs "
                f"(best {best_val:.4f} @ epoch {best_epoch})")
            break
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(),
                "vocab": tok.vocab,
                "meta": {"phase": args.phase, "data": args.data,
                         "epoch": epoch, "val_loss": vl, "final": True}},
               os.path.join(args.out_dir, "last.pt"))
    log(f"done. best val {best_val:.4f} (epoch {best_epoch}) -> "
        f"{args.out_dir}/best.pt")
    return best_val


# ------------------------------------------------------------------ selftest
def selftest():
    import generate as G
    import evaluate as E
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        ok = ok and cond

    print("Self-test 1: tokenizer")
    tok = CompositionTokenizer()
    check("vocab size 122", tok.vocab_size == 122)
    ids = tok.encode("Ce Co Co Co Co Co")
    syms, ended = tok.decode_symbols(ids[1:])          # skip BOS
    counts = tok.to_counts(syms)
    check("roundtrip CeCo5", ended and tok.to_formula(counts) == "CeCo5")
    check("reduced key order-free",
          tok.reduced_key({"Co": 10, "Ce": 2}) == tok.reduced_key({"Ce": 1, "Co": 5}))

    print("Self-test 2: tiny training run (CPU)")
    rng = random.Random(0)
    pool = ["Ce", "Co", "Fe", "Cu", "Gd", "Mn", "Ni", "O"]
    seqs = []
    for _ in range(400):
        els = rng.sample(pool, rng.choice([2, 3]))
        seqs.append(" ".join(e for el in els
                             for e in [el] * rng.randint(1, 4)))
    enc = [tok.encode(s) for s in seqs]
    cfg = ModelConfig(vocab_size=tok.vocab_size, dim=64, n_layers=2,
                      n_heads=4, max_seq=32)
    model = CompositionLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.1)
    first, last = None, None
    for ep in range(30):
        for x, y in make_batches(enc, 64, tok.pad_id, seed=ep):
            _, loss = model(x, y)
            opt.zero_grad(); loss.backward(); opt.step()
        vl = eval_loss(model, enc[:64], 64, tok.pad_id, "cpu")
        first = first if first is not None else vl
        last = vl
    check(f"loss decreases (first {first:.3f} -> last {last:.3f})",
          last < 0.7 * first)

    print("Self-test 3: constrained generation")
    rows = G.generate_samples(model, tok, n=200, batch=100, temperature=1.0,
                              top_k=0, top_p=0.0, prefix="", elements="",
                              max_atoms=30, max_elements=4, device="cpu")
    check("samples decode and end with EOS", len(rows) >= 100)
    rows_ce = G.generate_samples(model, tok, n=100, batch=50, temperature=1.0,
                                 top_k=0, top_p=0.0, prefix="Ce", elements="",
                                 max_atoms=30, max_elements=4, device="cpu")
    check("Ce-prefix: all start with Ce",
          len(rows_ce) > 0 and all(r["formula"].startswith("Ce") for r in rows_ce))
    rows_w = G.generate_samples(model, tok, n=100, batch=50, temperature=1.0,
                                top_k=0, top_p=0.0, prefix="",
                                elements="Ce,Co", max_atoms=30,
                                max_elements=4, device="cpu")
    allowed = {"Ce", "Co"}
    check("whitelist: only Ce/Co generated",
          len(rows_w) > 0 and all(set(r["en_sequence"].split()) <= allowed
                                  for r in rows_w))

    print("Self-test 4: evaluation metrics")
    ref_keys = {E.canonical_key(E.parse_formula(f))
                for f in ["CeCo5", "Ce2Co17", "Fe3O4"]}
    check("parse_formula/canonical_key agree with tokenizer key",
          E.canonical_key(E.parse_formula("Ce2Co10")) ==
          tok.reduced_key({"Ce": 1, "Co": 5}))
    m = E.compute_metrics(rows, ref_keys, holdouts=["CeCo5", "Ce2Co17"])
    check("metrics computed", {"n", "uniqueness", "novelty",
                               "holdout_found"} <= set(m))
    print("\nSELFTEST:", "ALL PASS" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data")
    ap.add_argument("--seq_col", default="en_sequence")
    ap.add_argument("--phase", choices=["a", "b"], default="a")
    ap.add_argument("--out_dir", default="ckpt")
    ap.add_argument("--init_from", default="")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--patience", type=int)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--dim", type=int, default=320)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--max_seq", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup_steps", type=int, default=None,
                    help="fixed warmup length in optimizer steps; default None "
                         "keeps the 3 percent rule (schedule probes only)")
    ap.add_argument("--device", default="")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest())
    if not args.data:
        ap.error("--data is required (or use --selftest)")
    d = PHASE_DEFAULTS[args.phase]
    args.lr = args.lr or d["lr"]
    args.epochs = args.epochs or d["epochs"]
    args.patience = args.patience or d["patience"]
    if args.phase == "b" and not args.init_from:
        log("WARNING: phase b without --init_from trains from scratch "
            "(spec recommends initializing from the Phase A checkpoint)")
    train(args)


if __name__ == "__main__":
    main()
