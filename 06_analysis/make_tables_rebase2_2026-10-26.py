"""make_tables_rebase2_2026-10-26.py -- the LaTeX tables of the draft of 26 October 2026 from the CSVs of
compute_rebase2_2026-10-26.py: Table 5 (the held-out phases after relaxation, tab:heldout), Table 6 (the top-tier novel
compositions within two bars of the hull, tab:toptier) and the SI table of all top-tier compositions (tab:si-toptier).
Writes tables_rebase2_2026-10-26.tex with the three blocks separated by marker lines, for the patch script to read.

Usage: python make_tables_rebase2_2026-10-26.py <records dir>
"""
import io
import os
import re
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
OUT = sys.argv[1]
h = pd.read_csv(os.path.join(OUT, "heldout_table_2026-10-26.csv"))
top = pd.read_csv(os.path.join(OUT, "toptier_2026-10-26.csv"))
t6 = pd.read_csv(os.path.join(OUT, "table6_2026-10-26.csv"))
TYPE = {"CaCu5": "CaCu$_5$", "Th2Zn17": "Th$_2$Zn$_{17}$", "Th2Ni17": "Th$_2$Ni$_{17}$", "PuNi3": "PuNi$_3$", "Ce2Ni7": "Ce$_2$Ni$_7$",
        "Gd2Co7": "Gd$_2$Co$_7$", "MgCu2": "MgCu$_2$"}


def formula(s):
    return re.sub(r"(\d+)", lambda m: "$_" + m.group(1) + "$" if len(m.group(1)) == 1 else "$_{" + m.group(1) + "}$", s)


def sg(s):
    s = re.sub(r"-(\d)", r"\\bar{\1}", s)
    return "$" + s + "$"


def sgn(x, nd=3):
    return f"${x:+.{nd}f}$"


def fam(s):
    return "none" if s == "other" else s


order = ["CeCo5", "Ce2Co17", "Ce2Fe17", "Ce2Co7", "CeCo3", "CeCo2", "CeFe2"]
h["o"] = h.phase.map({p: i for i, p in enumerate(order)})
h = h.sort_values(["o", "cell"], ascending=[True, False])
lines = []
lines.append("%%TABLE5")
lines.append("\\begin{table}[t]")
lines.append("\\caption{The seven held-out phases after relaxation. For each phase and\n"
             "each conventional cell of its structure type, the largest group of\n"
             "identical relaxed structures: its space group, its number of members\n"
             "among the 200 files generated at that cell, its median $\\Delta E$ on the\n"
             "MP hull from the potential (eV/atom, the bar 0.02), the volume of its\n"
             "representative against the MP structure of the phase (\\%), and the\n"
             "$\\Delta E$ of the representative from DFT at the same cell\n"
             "(Sect.~\\ref{subsec:res-dft}). The CeCo$_2$ group includes one\n"
             "structure generated at 36 atoms. Ce$_2$Co$_7$ at 54 atoms was not in\n"
             "the DFT set.}")
lines.append("\\label{tab:heldout}")
lines.append("\\centering")
lines.append("\\footnotesize")
lines.append("\\setlength{\\tabcolsep}{4pt}")
lines.append("\\begin{tabular}{llrlrrrr}")
lines.append("\\toprule")
lines.append("Phase & Type & Cell & Space group & Members & $\\Delta E$ & $\\Delta V$ (\\%) & $\\Delta E_{\\mathrm{DFT}}$ \\\\")
lines.append("\\midrule")
for _, r in h.iterrows():
    dft = sgn(r.dft_dE) if r.dft_dE == r.dft_dE else ""
    lines.append(f"{formula(r.phase)} & {TYPE[r.type]} & {int(r.cell)} & {sg(r.space_group)} & {int(r.members)} & {sgn(r.dE)} & {sgn(r.dvol_vs_mp_pct, 1)} & {dft} \\\\")
lines.append("\\bottomrule")
lines.append("\\end{tabular}")
lines.append("\\end{table}")
lines.append("%%TABLE6")
lines.append("\\begin{table}[t]")
lines.append("\\caption{The novel top-tier compositions within two bars of the MP\n"
             "hull, ordered by value. Family is the structure family of\n"
             "Table~\\ref{tab:families}, and none marks an off-family composition.\n"
             "Cell is the cell of the largest group, in atoms, and space group that\n"
             "of its relaxed representative. Support and value are the number of\n"
             "members of the largest group and their median $\\Delta E$ on the MP\n"
             "hull in eV/atom, with the bar 0.02 (Sect.~\\ref{subsubsec:regroup}).\n"
             "$\\mu$ is the moment per atom of the representative from the\n"
             "magnetism screen in $\\mu_{\\mathrm{B}}$ and rank its position in the\n"
             "MagSieve ranking of the 1,314 representatives, where ranks up to 371\n"
             "form the shortlist (Sect.~\\ref{subsec:res-mag}).}")
lines.append("\\label{tab:toptier}")
lines.append("\\centering")
lines.append("\\footnotesize")
lines.append("\\setlength{\\tabcolsep}{4pt}")
lines.append("\\begin{tabular}{llrlrrrr}")
lines.append("\\toprule")
lines.append("Composition & Family & Cell & Space group & Support & Value & $\\mu$ & Rank \\\\")
lines.append("\\midrule")
for _, r in t6.iterrows():
    lines.append(f"{formula(r.formula)} & {fam(r.family)} & {int(r.main_cell)} & {sg(r.support_space_group)} & {int(r.support)} & {sgn(r.value)} & {r.mu_per_atom:.2f} & {int(r.magsieve_rank)} \\\\")
lines.append("\\bottomrule")
lines.append("\\end{tabular}")
lines.append("\\end{table}")
lines.append("%%TABLESI")
lines.append("\\begingroup")
lines.append("\\footnotesize")
lines.append("\\begin{longtable}{llrlrrrr}")
lines.append("\\caption{The 71 top-tier compositions of the relaxed batch, ranked by\n"
             "support and then by value. The seven held-out phases are marked with an\n"
             "asterisk. The columns are those of Table~\\ref{tab:toptier}: family, the\n"
             "cell of the largest group in atoms, the space group of its\n"
             "representative, support, value in eV/atom with the bar 0.02, the moment\n"
             "per atom of the representative from the magnetism screen in\n"
             "$\\mu_{\\mathrm{B}}$, and the MagSieve rank, where ranks up to 371 form\n"
             "the shortlist.}")
lines.append("\\label{tab:si-toptier}\\\\")
lines.append("\\toprule")
lines.append("Composition & Family & Cell & Space group & Support & Value & $\\mu$ & Rank \\\\")
lines.append("\\midrule")
lines.append("\\endfirsthead")
lines.append("\\toprule")
lines.append("Composition & Family & Cell & Space group & Support & Value & $\\mu$ & Rank \\\\")
lines.append("\\midrule")
lines.append("\\endhead")
lines.append("\\bottomrule")
lines.append("\\endlastfoot")
for _, r in top.iterrows():
    star = "$^{\\ast}$" if r.is_holdout else ""
    lines.append(f"{formula(r.formula)}{star} & {fam(r.family)} & {int(r.main_cell)} & {sg(r.support_space_group)} & {int(r.support)} & {sgn(r.value)} & {r.mu_per_atom:.2f} & {int(r.magsieve_rank)} \\\\")
lines.append("\\end{longtable}")
lines.append("\\endgroup")
lines.append("%%END")
text = "\n".join(lines) + "\n"
io.open(os.path.join(OUT, "tables_rebase2_2026-10-26.tex"), "w", encoding="utf-8", newline="\n").write(text)
print(f"Table 5 rows {len(h)}, Table 6 rows {len(t6)}, SI rows {len(top)}; written tables_rebase2_2026-10-26.tex ({text.count(chr(10))} lines)")
