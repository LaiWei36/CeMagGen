"""make_tables_rebase3_2026-10-26.py -- the LaTeX tables of the draft of 26 October 2026: Table 7 (the
first 20 novel compositions of the shortlist by rank, tab:shortlist) from table7_2026-10-26.csv and Table 8 (the novel top-tier
compositions within two bars of the MP hull by DFT, read by the largest group, tab:dftcand) from table8_percomp_2026-10-26.csv.
Writes tables_rebase3_2026-10-26.tex with the two blocks separated by marker lines.

Usage: python make_tables_rebase3_2026-10-26.py <records dir>
"""
import io
import os
import re
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
OUT = sys.argv[1]
t7 = pd.read_csv(os.path.join(OUT, "table7_2026-10-26.csv"))
t8 = pd.read_csv(os.path.join(OUT, "table8_percomp_2026-10-26.csv"))


def formula(s):
    return re.sub(r"(\d+)", lambda m: "$_" + m.group(1) + "$" if len(m.group(1)) == 1 else "$_{" + m.group(1) + "}$", s)


def sg(s):
    return "$" + re.sub(r"-(\d)", r"\\bar{\1}", s) + "$"


def sgn(x, nd=3):
    return f"${x:+.{nd}f}$"


def fam(s):
    return "none" if s == "other" else s


lines = ["%%TABLE7", "\\begin{table}[t]",
         "\\caption{The first 20 novel compositions of the shortlist in rank\n"
         "order, each by its best-ranked representative. Family is that of\n"
         "Table~\\ref{tab:families}, none an off-family composition. Cell is the\n"
         "cell of the ranked group in atoms, space group that of its\n"
         "representative, and members its number of identical relaxed\n"
         "structures, which is the composition's support when the group is its\n"
         "largest. $\\Delta E$ is the group's median on the MP hull from the\n"
         "potential in eV/atom. $\\mu$ is the undecorated moment per atom of the\n"
         "representative and score its MagSieve ranking value, both in\n"
         "$\\mu_{\\mathrm{B}}$ (Sect.~\\ref{subsubsec:sdscore}).}",
         "\\label{tab:shortlist}", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{rllrlrrrrr}", "\\toprule",
         "Rank & Composition & Family & Cell & Space group & Members & Support & $\\Delta E$ & $\\mu$ & Score \\\\", "\\midrule"]
for _, r in t7.iterrows():
    lines.append(f"{int(r['rank'])} & {formula(r.formula)} & {fam(r.family)} & {int(r.n_atoms)} & {sg(r.rep_space_group)} & {int(r.n_members)} & "
                 f"{int(r.support)} & {sgn(r.dE_median)} & {r.undec_atom:.2f} & {r.rank_atom:.2f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", "%%TABLE8", "\\begin{table}[t]",
          "\\caption{The novel top-tier compositions that DFT places within two\n"
          "bars of the MP hull, read by the representative of the largest\n"
          "group of each composition, ordered by the DFT value. $N$ is the\n"
          "structure's number in the DFT set. Cell, space group, and support\n"
          "are those of the largest group. $\\Delta E$ is the group's median\n"
          "from the potential and $\\Delta E_{\\mathrm{DFT}}$ the DFT value of\n"
          "the representative at the same cell, both on the MP hull in\n"
          "eV/atom. Rank is the representative's MagSieve rank.}",
          "\\label{tab:dftcand}", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
          "\\begin{tabular}{llrrlrrrr}", "\\toprule",
          "Composition & Family & $N$ & Cell & Space group & Support & $\\Delta E$ & $\\Delta E_{\\mathrm{DFT}}$ & Rank \\\\", "\\midrule"]
for _, r in t8.iterrows():
    lines.append(f"{formula(r.formula)} & {fam(r.family)} & {int(r.N)} & {int(r.cell_atoms)} & {sg(r.sg_relaxed)} & {int(r.support)} & "
                 f"{sgn(r.mace_dE_eV_per_atom)} & {sgn(r.dft_dE_labelhull)} & {int(r['rank'])} \\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", "%%END"]
text = "\n".join(lines) + "\n"
io.open(os.path.join(OUT, "tables_rebase3_2026-10-26.tex"), "w", encoding="utf-8", newline="\n").write(text)
print(f"Table 7 rows {len(t7)}, Table 8 rows {len(t8)}; written tables_rebase3_2026-10-26.tex ({text.count(chr(10))} lines)")
