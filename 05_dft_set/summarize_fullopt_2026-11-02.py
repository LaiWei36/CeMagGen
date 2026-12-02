"""summarize_fullopt_2026-11-02.py -- read the ingested full-relaxation return (dft_fullopt_results_2026-11-02.csv) against the
positions-only round and Table 6: the lattice before and after, the energy changes, the hull flags, Table 6 reordered by the fully
relaxed dE with the rank changes, the moments before and after, the yardstick, and the statements of the paper against the full relaxation.

Usage (ChemGNN env): python -I -B summarize_fullopt_2026-11-02.py <results csv> <log out>
"""
import io
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)
df = pd.read_csv(sys.argv[1])
fh = io.open(sys.argv[2], "w", encoding="utf-8", newline="\n")


def log(*p):
    s = " ".join(str(x) for x in p)
    print(s)
    fh.write(s + "\n")


log("=== lattice before (the sent cell, the potential's) and after the full relaxation ===")
lat = df[["order", "N", "formula", "structure_type", "a_start_A", "a_A", "b_start_A", "b_A", "c_start_A", "c_A", "vol_start_A3_per_atom",
          "vol_relaxed_A3_per_atom", "vol_change_pct", "a_change_pct", "c_change_pct"]].round(3)
log(lat.to_string(index=False))
log("")
log("=== energies: positions-only round (Table 6) against the full relaxation, eV/atom on the MP hull ===")
en = df[["order", "N", "formula", "dft_posonly_Ef_eV_per_atom", "dft_full_Ef", "full_minus_posonly_Ef", "dft_posonly_dE_eV_per_atom", "dft_full_dE",
         "within_window", "within_two_bars", "below_hull"]].round(4)
log(en.to_string(index=False))
up = df[df.full_minus_posonly_Ef > 0.0005]
log(f"\nstructures whose formation energy ROSE in the full relaxation (by more than 0.0005 eV/atom): {len(up)} of {len(df)}: "
    + ", ".join(f"{r.formula} {r.full_minus_posonly_Ef:+.4f} (volume {r.vol_change_pct:+.2f} %)" for r in up.itertuples()))
log(f"largest fall: {df.loc[df.full_minus_posonly_Ef.idxmin(), 'formula']} {df.full_minus_posonly_Ef.min():+.4f}; mean absolute change "
    f"{df.full_minus_posonly_Ef.abs().mean():.4f}; largest absolute {df.full_minus_posonly_Ef.abs().max():.4f} eV/atom")
log("")
log("=== Table 6 (the 13 candidates) reordered by the fully relaxed dE, with the positions-only order ===")
t6 = df[df.priority == 1].copy()
t6["order_posonly"] = t6.dft_posonly_dE_eV_per_atom.rank(method="first").astype(int)
t6["order_full"] = t6.dft_full_dE.rank(method="first").astype(int)
t6 = t6.sort_values("dft_full_dE")
log(t6[["order_posonly", "order_full", "N", "formula", "structure_type", "cell_atoms", "support", "dft_posonly_dE_eV_per_atom", "dft_full_dE",
        "dft_posonly_mag_muB_per_atom", "dft_full_mag_muB_per_atom", "vol_change_pct"]].round({"dft_posonly_dE_eV_per_atom": 3, "dft_full_dE": 3,
        "dft_posonly_mag_muB_per_atom": 2, "dft_full_mag_muB_per_atom": 2, "vol_change_pct": 1}).to_string(index=False))
moved = t6[t6.order_posonly != t6.order_full]
log(f"rank changes among the 13: {len(moved)} rows: " + ", ".join(f"{r.formula} {r.order_posonly}->{r.order_full}" for r in moved.itertuples()))
log("")
log("=== moments: positions-only against the full relaxation, muB per atom and per formula unit ===")
mg = df[["order", "N", "formula", "Z", "cell_atoms", "dft_posonly_mag_muB_per_fu", "dft_full_mag_muB_per_fu", "dft_posonly_mag_muB_per_atom",
         "dft_full_mag_muB_per_atom", "at_or_above_yardstick"]].copy()
mg["change_per_atom"] = mg.dft_full_mag_muB_per_atom - mg.dft_posonly_mag_muB_per_atom
mg["change_pct"] = 100 * mg.change_per_atom / mg.dft_posonly_mag_muB_per_atom
log(mg.round({"dft_posonly_mag_muB_per_fu": 2, "dft_full_mag_muB_per_fu": 2, "dft_posonly_mag_muB_per_atom": 3, "dft_full_mag_muB_per_atom": 3,
              "change_per_atom": 3, "change_pct": 1}).to_string(index=False))
cand = mg[df.priority < 3]
log(f"\ncandidates (15): moment change per atom median {cand.change_per_atom.median():+.3f}, min {cand.change_per_atom.min():+.3f}, max "
    f"{cand.change_per_atom.max():+.3f} muB ({cand.change_pct.min():+.1f} % to {cand.change_pct.max():+.1f} %)")
y = df[df.N == 371].iloc[0]
log(f"the yardstick CeFe2: cell a {y.a_start_A:.3f} -> {y.a_A:.3f} A (volume {y.vol_change_pct:+.2f} %), Ef {y.dft_posonly_Ef_eV_per_atom:+.4f} -> "
    f"{y.dft_full_Ef:+.4f} (MP {y.mp_Ef_eV_per_atom:+.3f}), dE {y.dft_posonly_dE_eV_per_atom:+.4f} -> {y.dft_full_dE:+.4f}, moment per f.u. "
    f"{y.dft_posonly_mag_muB_per_fu:.2f} -> {y.dft_full_mag_muB_per_fu:.2f} (MP {y.mp_mag_muB_per_fu:.2f}), per atom {y.dft_posonly_mag_muB_per_atom:.3f} -> "
    f"{y.dft_full_mag_muB_per_atom:.3f}")
low = df[df.dft_full_mag_muB_per_atom < 0.886]
log(f"candidates below the positions-only yardstick (0.886) after the full relaxation: {len(low[low.N != 371])}; below the fully relaxed yardstick "
    f"({y.dft_full_mag_muB_per_atom:.3f}): {int((df.dft_full_mag_muB_per_atom < y.dft_full_mag_muB_per_atom).sum())}")
log("")
log("=== the statements of the paper against the full relaxation ===")
log(f"Table 6 (13 within two bars by the positions-only run): within two bars after the full relaxation {int(t6.within_two_bars.sum())} of 13; "
    f"below the hull {', '.join(t6[t6.below_hull].formula)} ({len(t6[t6.below_hull])}); all 13 at or above the yardstick {bool(t6.at_or_above_yardstick.all())}")
b = df[df.priority == 2]
log("BaCd11-type candidates: " + "; ".join(f"{r.formula} dE {r.dft_posonly_dE_eV_per_atom:+.3f} -> {r.dft_full_dE:+.3f}, moment "
                                            f"{r.dft_posonly_mag_muB_per_atom:.2f} -> {r.dft_full_mag_muB_per_atom:.2f}" for r in b.itertuples()))
pair = df[df.formula.isin(["CeFe10Co2", "Ce2Fe14Co3"])]
log("the iron-rich pair (abstract, Introduction, Sect. 4, '1.9 muB per atom at 0.04 eV/atom above the hull'): " + "; ".join(
    f"{r.formula} {r.dft_full_mag_muB_per_atom:.2f} muB at {r.dft_full_dE:+.3f}" for r in pair.itertuples()))
fh.close()
