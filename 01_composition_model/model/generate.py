"""
Sample compositions from a trained checkpoint (V1 spec §5).

    python generate.py --ckpt ckpt_phase_b/best.pt --n 100000 --out gen.csv
    python generate.py --ckpt ... --prefix "Ce" --n 20000 --out gen_ce.csv
    python generate.py --ckpt ... --elements Ce,Co,Fe,Cu --out gen_focus.csv

Hard filters applied here (spec §6): >= min_elements (default 2 at the CLI:
compounds only, no unaries) and <= max_elements elements, <= max_atoms atoms,
must terminate with EOS. Dedup within the pool.

Also reported: how many samples violate the corpus serialization convention
(electronegativity-ascending element blocks). Order violations do NOT change
the extracted composition (a formula is an unordered multiset) — they are an
off-distribution diagnostic. Pass --drop_noncanonical to reject them too.
"""
import argparse
import csv

import torch

from model import CompositionLM, ModelConfig
from tokenizer import CompositionTokenizer

# Canonical element order of the V1 corpora (electronegativity-ascending,
# ties broken alphabetically — build_datasets.canonicalize's sort key).
# Derived empirically from the frozen 2026-07-21 CSVs and verified to
# reproduce the en_sequence column verbatim on all 127,348 rows (the 80
# observed elements below are totally ordered by the data: 0 contradictions,
# 0 unconstrained pairs). The trailing 38 elements are config.EXCLUDED_ELEMENTS
# — never present in training data, appended alphabetically only so every
# vocab token has a rank; samples containing them are off-distribution anyway.
_EN_ORDER = (
    "Cs K Rb Ba Na Sr Li Ca La Tb Yb Ce Pm Pr Nd Sm Eu Gd Dy Y Ho Er Tm Lu "
    "Hf Th Mg Zr Sc U Ta Ti Mn Be Nb Al Tl V Zn Cr Cd In Ga Fe Co Cu Re Si "
    "Tc Ni Ag Sn Hg Ge Bi B Sb Te Mo As P H Ir Os Pd Ru Pt Rh Pb W Au C Se "
    "S I Br N Cl O F "
    "Ac Am Ar At Bh Bk Cf Cm Cn Db Ds Es Fl Fm Fr He Hs Kr Lr Lv Mc Md Mt "
    "Ne Nh No Np Og Pa Po Pu Ra Rf Rg Rn Sg Ts Xe"
).split()
_EN_RANK = {el: i for i, el in enumerate(_EN_ORDER)}


def log(msg):
    print(f"[generate] {msg}", flush=True)


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location="cpu")
    cfg = ModelConfig(**ckpt["config"])
    model = CompositionLM(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt.get("meta", {})


def generate_samples(model, tok, n, batch, temperature, top_k, top_p,
                     prefix, elements, max_atoms, max_elements, device,
                     max_rounds_factor=6, min_elements=1,
                     drop_noncanonical=False):
    """Sample until n rows pass the hard filters (or the round budget ends).
    Returns list of dicts (NOT deduplicated — dedup is a separate, reported
    step so uniqueness stays measurable)."""
    prefix_ids = []
    if prefix.strip():
        for s in prefix.split():
            if s in tok.stoi and tok.stoi[s] >= tok.first_element_id:
                prefix_ids.append(tok.stoi[s])
            else:
                raise SystemExit(f"prefix token {s!r} is not an element")
    allowed = None
    if elements.strip():
        allowed = tok.element_ids(elements.split(","))
        if not allowed:
            raise SystemExit(f"no valid elements in whitelist {elements!r}")
        for pid in prefix_ids:
            if pid not in allowed:
                allowed.append(pid)

    rows, raw, no_eos, over_cap, under_min, noncanon = [], 0, 0, 0, 0, 0
    rounds, max_rounds = 0, max_rounds_factor * max(1, n // max(batch, 1) + 1)
    while len(rows) < n and rounds < max_rounds:
        rounds += 1
        b = min(batch, 4096)
        prompts = torch.tensor([[tok.bos_id] + prefix_ids] * b,
                               dtype=torch.long, device=device)
        out = model.sample(prompts, max_new=max_atoms + 1,
                           temperature=temperature, top_k=top_k, top_p=top_p,
                           allowed_ids=allowed, eos_id=tok.eos_id)
        for r in range(out.size(0)):
            raw += 1
            syms, ended = tok.decode_symbols(out[r, 1 + len(prefix_ids):])
            syms = [tok.itos[p] for p in prefix_ids] + syms
            if not ended and len(syms) >= max_atoms:
                no_eos += 1
                continue
            counts = tok.to_counts(syms)
            natoms = sum(counts.values())
            if natoms < 1 or natoms > max_atoms or len(counts) > max_elements:
                over_cap += 1
                continue
            # Compounds-only floor: unaries are not candidate compositions.
            if len(counts) < min_elements:
                under_min += 1
                continue
            # Serialization-convention check: canonical sequences have
            # non-decreasing EN rank (each element one contiguous block).
            if not all(_EN_RANK[a] <= _EN_RANK[b]
                       for a, b in zip(syms, syms[1:])):
                noncanon += 1
                if drop_noncanonical:
                    continue
            rows.append({
                "formula": tok.to_formula(counts),
                "en_sequence": " ".join(syms),
                "n_elements": len(counts),
                "n_atoms": natoms,
            })
            if len(rows) >= n:
                break
    log(f"raw {raw} | no-EOS {no_eos} | over-cap {over_cap} | "
        f"under-min-elements {under_min} | non-canonical order {noncanon}"
        f"{' (dropped)' if drop_noncanonical else ' (kept, counted)'} | "
        f"kept {len(rows)}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=0)
    ap.add_argument("--top_p", type=float, default=0.0)
    ap.add_argument("--prefix", default="", help='e.g. "Ce" or "Ce Ce"')
    ap.add_argument("--elements", default="",
                    help="comma whitelist, e.g. Ce,Co,Fe,Cu (constrained decoding)")
    ap.add_argument("--max_atoms", type=int, default=40)
    ap.add_argument("--max_elements", type=int, default=4)
    ap.add_argument("--min_elements", type=int, default=2,
                    help="reject samples with fewer distinct elements "
                         "(default 2: compounds only, at least binary; "
                         "set 1 to allow unaries)")
    ap.add_argument("--dedup", action="store_true",
                    help="drop duplicate formulas before writing")
    ap.add_argument("--drop_noncanonical", action="store_true",
                    help="also reject samples whose element order violates the "
                         "corpus EN-ascending convention (default: keep them, "
                         "report the count — composition is order-free)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="")
    ap.add_argument("--out", default="generated.csv")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    tok = CompositionTokenizer()
    model, meta = load_checkpoint(args.ckpt, device)
    log(f"checkpoint {args.ckpt} (phase {meta.get('phase', '?')}, "
        f"val {meta.get('val_loss', float('nan')):.4f}) on {device}")

    rows = generate_samples(model, tok, args.n, args.batch, args.temperature,
                            args.top_k, args.top_p, args.prefix,
                            args.elements, args.max_atoms, args.max_elements,
                            device, min_elements=args.min_elements,
                            drop_noncanonical=args.drop_noncanonical)
    uniq = len({r["formula"] for r in rows})
    log(f"uniqueness in pool: {uniq}/{len(rows)} "
        f"({100.0 * uniq / max(len(rows), 1):.1f}%)")
    if args.dedup:
        seen, dedup_rows = set(), []
        for r in rows:
            if r["formula"] not in seen:
                seen.add(r["formula"])
                dedup_rows.append(r)
        rows = dedup_rows
        log(f"deduplicated -> {len(rows)}")

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["formula", "en_sequence",
                                           "n_elements", "n_atoms"])
        w.writeheader()
        w.writerows(rows)
    log(f"wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
