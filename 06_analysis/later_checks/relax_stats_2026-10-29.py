"""relax_stats_2026-10-29.py -- how far the generated geometries moved in the MACE-MPA-0 relaxation, by subset.

Bears on the second paragraph of Results 3.4 of the draft (the generated geometries
are far from the potential's minima): are the changes as large for the structures the pipeline keeps (the
near-hull pool, the groups of at least 100 members, the top-tier largest groups, the held-out groups of
Table 4) as for the batch as a whole? Read-only; every number from the relaxed-batch tables.
Run in the ChemGNN env with python -I -B.

Usage: python -I -B relax_stats_2026-10-29.py <umlip_relax dir> <heldout_table csv> <out log>
"""
import sys
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
relax_dir, heldout_csv, out_log = sys.argv[1], sys.argv[2], sys.argv[3]

df = pd.read_csv(f"{relax_dir}/umlip_relax_structures.csv.gz")
near = pd.read_csv(f"{relax_dir}/umlip_nearhull_ids.csv")
members = pd.read_csv(f"{relax_dir}/regroup/members.csv")
groups = pd.read_csv(f"{relax_dir}/regroup/groups.csv")
comps = pd.read_csv(f"{relax_dir}/regroup/compositions.csv")
held = pd.read_csv(heldout_csv)

df["released"] = df["released_per_atom"].abs()
df["near"] = df["material_id"].isin(set(near["material_id"]))
df["short0"] = df["min_dist0_A"] < 2.2
df["short1"] = df["min_dist1_A"] < 2.2
df["absdvol"] = df["dvol_pct"].abs()

# group membership of the near-hull structures
key = groups[["formula", "group_id", "n_members", "rep_material_id", "rep_space_group"]]
mem = members.merge(key, on=["formula", "group_id"], how="left")
assert len(mem) == len(near) == 25740, (len(mem), len(near))
df = df.merge(mem[["material_id", "group_id", "n_members", "rep_material_id"]], on="material_id", how="left")

# the largest group of every composition (support group), via the support representative
support_reps = set(comps["support_rep"])
df["in_support_group"] = df["rep_material_id"].isin(support_reps)
toptier_reps = set(comps.loc[comps["support"] >= 100, "support_rep"])
df["in_toptier_group"] = df["rep_material_id"].isin(toptier_reps)
held_reps = set(held["rep"])
df["in_heldout_group"] = df["rep_material_id"].isin(held_reps)

lines = []


def say(s=""):
    print(s)
    lines.append(s)


def stats(name, d):
    n = len(d)
    q = lambda c, p: float(np.percentile(d[c], p))
    say(f"{name:46s} n {n:7,d} | released eV/atom median {q('released',50):.3f} p90 {q('released',90):.3f}"
        f" | max displacement A median {q('max_disp_A',50):.2f} p90 {q('max_disp_A',90):.2f}"
        f" | volume % median {q('dvol_pct',50):+.1f} p10 {q('dvol_pct',10):+.1f} p90 {q('dvol_pct',90):+.1f}"
        f" | |volume| median {q('absdvol',50):.1f}"
        f" | contacts <2.2 A before {100*d['short0'].mean():.1f}% after {100*d['short1'].mean():.1f}%"
        f" | converged {100*d['converged'].mean():.1f}%")


say("== How far the generated geometries moved in the relaxation, by subset (2026-10-29) ==")
stats("all valid structures", df)
stats("outside the window (dE > 0.10)", df[~df["near"]])
stats("the near-hull pool (dE <= 0.10)", df[df["near"]])
stats("near-hull, in a group of >= 100 members", df[df["near"] & (df["n_members"] >= 100)])
stats("near-hull, in the largest group of its composition", df[df["near"] & df["in_support_group"]])
stats("near-hull, in a top-tier largest group (71)", df[df["near"] & df["in_toptier_group"]])
stats("near-hull, in the ten held-out groups of Table 4", df[df["near"] & df["in_heldout_group"]])
stats("near-hull singletons", df[df["near"] & (df["n_members"] == 1)])
stats("near-hull, within two bars (dE <= 0.04)", df[df["near"] & (df["mace_dE"] <= 0.04)])

say()
say("== Released energy and displacement by final dE bin (all valid structures) ==")
bins = [(-1, 0.0, "below the hull"), (0.0, 0.04, "0 to 0.04"), (0.04, 0.10, "0.04 to 0.10"), (0.10, 0.30, "0.10 to 0.30"),
        (0.30, 1.0, "0.30 to 1.0"), (1.0, 99, "above 1.0")]
for lo, hi, lab in bins:
    d = df[(df["mace_dE"] > lo) & (df["mace_dE"] <= hi)]
    stats(f"dE {lab}", d)

say()
say("== Shares in the near-hull pool ==")
d = df[df["near"]]
for c, thr in [("released", 0.10), ("released", 0.25), ("released", 0.50), ("max_disp_A", 0.5), ("max_disp_A", 1.0), ("absdvol", 5.0), ("absdvol", 10.0)]:
    say(f"  {c} > {thr}: {100*(d[c] > thr).mean():.1f}% of {len(d):,d}")
say(f"  volume change > +10%: {100*(d['dvol_pct'] > 10).mean():.1f}%; < -10%: {100*(d['dvol_pct'] < -10).mean():.1f}%")

say()
say("== The ten held-out groups of Table 4, one by one (members of the group) ==")
say(f"{'phase':10s} {'type':9s} {'cell':>4s} {'members':>7s} {'released med':>12s} {'released p90':>12s} {'disp med':>8s} {'disp p90':>8s} {'dvol med':>8s} {'dvol p10':>8s} {'dvol p90':>8s} {'short before':>12s} {'short after':>11s}")
for _, r in held.iterrows():
    g = df[df["rep_material_id"] == r["rep"]]
    g = g[g["formula"] == r["phase"]]
    say(f"{r['phase']:10s} {r['type']:9s} {int(r['cell']):4d} {len(g):7d} {np.percentile(g['released'],50):12.3f} {np.percentile(g['released'],90):12.3f}"
        f" {np.percentile(g['max_disp_A'],50):8.2f} {np.percentile(g['max_disp_A'],90):8.2f} {np.percentile(g['dvol_pct'],50):+8.1f} {np.percentile(g['dvol_pct'],10):+8.1f} {np.percentile(g['dvol_pct'],90):+8.1f}"
        f" {100*g['short0'].mean():11.1f}% {100*g['short1'].mean():10.1f}%")

say()
say("== Volume of the generated cells of the held-out groups against the MP volume (per atom, A^3) ==")
for _, r in held.iterrows():
    g = df[(df["rep_material_id"] == r["rep"]) & (df["formula"] == r["phase"])]
    v0 = float(np.median(g["vol0_per_atom"]))
    v1 = float(np.median(g["vol1_per_atom"]))
    say(f"  {r['phase']:10s} {r['type']:9s} cell {int(r['cell']):3d}: generated median {v0:.2f}, relaxed median {v1:.2f}, MP {r['vol_mp']:.2f};"
        f" generated vs MP {100*(v0/r['vol_mp']-1):+.1f}%, relaxed vs MP {100*(v1/r['vol_mp']-1):+.1f}%")

say()
say("== Checks ==")
say(f"  rows {len(df):,d}; near-hull {int(df['near'].sum()):,d}; grouped rows {int(df['group_id'].notna().sum()):,d}")
say(f"  support groups found {int(df['in_support_group'].sum()):,d} structures in {df.loc[df['in_support_group'],'rep_material_id'].nunique()} groups (expected 441)")
say(f"  top-tier groups {df.loc[df['in_toptier_group'],'rep_material_id'].nunique()} (expected 71); held-out groups {df.loc[df['in_heldout_group'],'rep_material_id'].nunique()} (expected 10)")
say(f"  all-structure medians restated: released {np.percentile(df['released'],50):.3f}, p90 {np.percentile(df['released'],90):.3f}; disp {np.percentile(df['max_disp_A'],50):.2f}, p90 {np.percentile(df['max_disp_A'],90):.2f}; dvol {np.percentile(df['dvol_pct'],50):+.1f}; short before {100*df['short0'].mean():.1f}%, after {100*df['short1'].mean():.1f}%")

open(out_log, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
