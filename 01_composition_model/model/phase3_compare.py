#!/usr/bin/env python3
"""
Collate the two Phase-3 arms' eval reports into a side-by-side A/B table and
apply the model-size decision rule (Phase 3 plan §5). Stdlib-only; run after
run_phase3_geneval.slurm has completed for both arms.

    python phase3_compare.py                     # arms base vs 25m
    python phase3_compare.py --suffixes base 25m

Bars (recalibrated V1-final targets):
  novelty >= 75% vs Magnet-NNk AND >= 70% vs Comp-Broad;
  magnet-overlap 15-25% (= 100 - novelty_vs_magnet);
  uniqueness >= 50% (unconditional pools);
  holdout recovery >= 4/7 (unconditional).

Decision rule: keep the smaller model unless the larger arm gives a clear gain
in holdout recovery or in-system feedstock WITHOUT dropping either novelty
below its bar.
"""
import argparse
import os
import re

FIELDS = [
    ("uniq_pct", r"Uniqueness:.*\(([\d.]+)%\)", float),
    ("uniq_n",   r"Uniqueness:\s*(\d+)/",       int),
    ("nov_pct",  r"Novelty vs reference:.*\(([\d.]+)%\)", float),
    ("hold",     r"Holdout recovery:\s*(\d+)/", int),
    ("ce",       r"Ce-containing \(unique\):\s*(\d+)", int),
    ("focus",    r"Within \{Ce,Co,Fe,Cu\} \(unique\):\s*(\d+)", int),
    ("retm",     r"RE-TM.*unique\):\s*(\d+)", int),
    ("atoms_med", r"Atom count: median (\d+)", int),
]


def parse_eval(path):
    if not os.path.isfile(path):
        return None
    txt = open(path).read()
    d = {}
    for key, pat, cast in FIELDS:
        m = re.search(pat, txt)
        d[key] = cast(m.group(1)) if m else None
    return d


def fmt(v, suffix=""):
    return "  n/a" if v is None else f"{v}{suffix}"


def row(label, a, b, key, suffix=""):
    va = a.get(key) if a else None
    vb = b.get(key) if b else None
    print(f"  {label:<34}{fmt(va, suffix):>12}{fmt(vb, suffix):>12}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suffixes", nargs=2, default=["base", "25m"],
                    metavar=("ARM1", "ARM2"))
    args = ap.parse_args()
    s1, s2 = args.suffixes

    def load(suf):
        return {
            "b":        parse_eval(f"eval_b_{suf}.md"),
            "b_broad":  parse_eval(f"eval_b_vs_broad_{suf}.md"),
            "a":        parse_eval(f"eval_a_{suf}.md"),
            "ce":       parse_eval(f"eval_ce_{suf}.md"),
            "focus":    parse_eval(f"eval_focus_{suf}.md"),
            "ce_focus": parse_eval(f"eval_ce_focus_{suf}.md"),
        }

    A, B = load(s1), load(s2)
    print(f"\n=== Phase 3 model-size A/B — {s1}  vs  {s2} ===\n")
    print(f"  {'metric':<34}{s1:>12}{s2:>12}")
    print("  " + "-" * 58)
    print("  gen_b (fine-tuned, 100k unconditional):")
    row("uniqueness %", A["b"], B["b"], "uniq_pct", "%")
    row("novelty vs Magnet-NNk %", A["b"], B["b"], "nov_pct", "%")
    row("novelty vs Comp-Broad %", A["b_broad"], B["b_broad"], "nov_pct", "%")
    row("holdout recovery /7", A["b"], B["b"], "hold")
    row("Ce-containing (uniq)", A["b"], B["b"], "ce")
    row("{Ce,Co,Fe,Cu}-only (uniq)", A["b"], B["b"], "focus")
    row("RE-TM (uniq)", A["b"], B["b"], "retm")
    row("atoms median", A["b"], B["b"], "atoms_med")
    print("  gen_a (pretrain-only baseline):")
    row("holdout recovery /7", A["a"], B["a"], "hold")
    print("  gen_ce_focus (combo, in-system harvest):")
    row("{Ce,Co,Fe,Cu}-only (uniq)", A["ce_focus"], B["ce_focus"], "focus")
    row("holdout recovery /7", A["ce_focus"], B["ce_focus"], "hold")

    # ---- decision rule ----
    print("\n=== bars & decision ===")
    verdict = {}
    for suf, R in [(s1, A), (s2, B)]:
        b, br = R["b"], R["b_broad"]
        if not b or not br:
            print(f"  {suf}: incomplete eval reports — cannot judge")
            verdict[suf] = None
            continue
        overlap = None if b["nov_pct"] is None else round(100 - b["nov_pct"], 1)
        passes = {
            "novelty>=75 (magnet)": (b["nov_pct"] or 0) >= 75,
            "novelty>=70 (broad)":  (br["nov_pct"] or 0) >= 70,
            "overlap 15-25":        overlap is not None and 15 <= overlap <= 25,
            "uniqueness>=50":       (b["uniq_pct"] or 0) >= 50,
            "holdout>=4/7":         (b["hold"] or 0) >= 4,
        }
        allpass = all(passes.values())
        print(f"  {suf}: {'ALL BARS PASS' if allpass else 'BAR FAIL'} "
              f"(overlap={overlap}%)  " +
              " ".join(f"[{'ok' if v else 'X'}]{k}" for k, v in passes.items()))
        verdict[suf] = dict(passes=allpass, b=b, ce_focus=R["ce_focus"])

    v1, v2 = verdict.get(s1), verdict.get(s2)
    print("\n  suggested pick:")
    if not v1 or not v2:
        print("    -> incomplete data; re-run the missing arm's geneval.")
    elif v2["passes"] and not v1["passes"]:
        print(f"    -> {s2}: only the larger arm clears all bars.")
    elif v1["passes"] and not v2["passes"]:
        print(f"    -> {s1}: the larger arm fails a bar (likely memorization).")
    else:
        # both pass (or both fail) — apply the "clear gain without novelty loss" rule
        dh = (v2["b"]["hold"] or 0) - (v1["b"]["hold"] or 0)
        df = ((v2["ce_focus"] or {}).get("focus") or 0) - \
             ((v1["ce_focus"] or {}).get("focus") or 0)
        keep_novelty = (v2["b"]["nov_pct"] or 0) >= 75
        if (dh > 0 or df > 0) and keep_novelty:
            print(f"    -> {s2}: clear gain (holdout +{dh}, in-system +{df}) "
                  f"with novelty held. Larger arm wins.")
        else:
            print(f"    -> {s1}: no novelty-preserving gain from the larger arm "
                  f"(holdout Δ{dh}, in-system Δ{df}). Keep the smaller model (Occam).")
    print("\n  (this is the rule applied mechanically, not a final call.)")


if __name__ == "__main__":
    main()
