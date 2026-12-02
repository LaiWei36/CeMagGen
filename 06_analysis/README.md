# 06 Analysis: the tables of the paper

The scripts that computed the numbers and the tables of the Results from the
outputs of stages 3 to 5, and the small result tables. Most of the
scripts read the project's local folder layout (the paths in their
docstrings) and are included as the record of how the tables were made.

| file | role |
|---|---|
| `compute_rebase2_2026-10-26.py` | the numbers of three parts of Results ("Relaxation of the valid structures", "Calibration against known phases and DFT", "Distinct structures"): the relaxation statistics, the bins and the families, the held-out phases (Table 4), the top-tier compositions (Supplementary Table S1) |
| `compute_rebase3_2026-10-26.py` | the numbers of two parts of Results ("Magnetism screen and shortlist", "DFT results") as first computed: the shortlist (Table 5) and the DFT results (Table 6) |
| `make_tables_rebase2_2026-10-26.py`, `make_tables_rebase3_2026-10-26.py` | the LaTeX tables from the CSVs the two scripts write, as first set; Tables 5 and 6 of the paper have columns added since (the DFT moment; the full optimization) |
| `results/regroup_compositions.csv` | the 441 compositions within the window: the number of near-hull structures and groups, support, value, the representative |
| `results/regroup_groups.csv` | the 1,314 groups of identical relaxed structures: members, cells, the representative, its space group, the median dE |
| `results/regroup_members.csv` | the group of each of the 25,740 near-hull structures |
| `results/ranking_2026-10-21.csv` | the compositions ranked by support and then by value (a support of at least 100 is the top tier) |
| `dft_numbers_2026-10-29.py` | the DFT numbers of the paper from the comparison table of the corrected return: the controls, DFT against the screen, the share of the shortlist at the yardstick, the confirmed structures. It runs on the table of this repository: `python -I -B dft_numbers_2026-10-29.py ../05_dft_set/results/compare_shortlist_dft_2026-10-29.csv <log>`. Its precision per composition is the paper's 161 of 179, by the rule of Methods: a composition counts by the representative of its largest group as the reading takes it (`is_largest` in `../04_magnetism_screen/results/shortlist_CeFe2_2026-10-22.csv`, which it reads by default), or of its best-ranked group where the largest is not computed. So Ce2Fe6Co, whose two largest groups have three members each, counts by the one with the lower median dE. At the budgets of 50, 100 and 200 structures, the best-ranked group within the budget also stands in where the largest ranks beyond it. Its table numbers are those of the draft of 29 October 2026: its Table 7 is Table 6 of the paper |
| `results/table8_percomp_2026-10-26.csv` | the 13 rows that `make_tables_rebase3_2026-10-26.py` reads (see below) |
| `results/heldout_table_2026-10-26.csv` | the ten groups of the seven held-out phases, as `compute_rebase2` wrote them: the data of Table 4 |

```bash
python -I -B compute_rebase2_2026-10-26.py <project root> <out dir>
python -I -B compute_rebase3_2026-10-26.py <project root> <out dir>
python make_tables_rebase2_2026-10-26.py <out dir>
python make_tables_rebase3_2026-10-26.py <out dir>
```

`<project root>` is the root of the project tree. In the constant `VR` of the
two compute scripts, the first folder under that root is the placeholder
`<top-level folder>`.

Table 3 of the paper (the potential on the MP phases) comes from
`03_relaxation/reference_check/check53_stats_2026-10-27.py`.

The section and table numbers inside the four scripts are those of the draft
of 26 October 2026. Its Tables 5, 7 and 8 are Tables 4, 5 and 6 of the paper,
and its SI table is Supplementary Table S1. Its Table 6
(`table6_2026-10-26.csv`, the top-tier compositions within two bars by the
potential) is not in the paper.

`make_tables_rebase3` reads `table8_percomp_2026-10-26.csv` from its output
folder, and no script writes that file. `table8_2026-10-26.csv` (the output
of `compute_rebase3`, 35 rows) has 17 compositions, and for 13 of them the
largest group is among its rows. `table8_percomp_2026-10-26.csv` holds these
13 rows, the compositions of Table 6. That file is in `results/`: copy it
into the output folder first.

The two compute scripts read the DFT comparison of the first return
(`compare_shortlist_dft_2026-10-26.csv`), whose magnetizations the
collaborator corrected in the second return. The DFT moments of the paper
are those of `05_dft_set/results/compare_shortlist_dft_2026-10-29.csv`; the
DFT energies are the same in both tables.

## `later_checks/`: single checks made after the tables

Record scripts. Three come with the table behind their numbers. Two of the
three wrote further tables, which are not included. The others printed a
short log, which is not included, and their rows give the numbers. They read
the project's folder layout unless the table says otherwise. The section and
figure numbers in their docstrings are those of earlier drafts.

| file | role |
|---|---|
| `relax_stats_2026-10-29.py` | how far the structures moved in the relaxation, by subset: all valid structures, the near-hull structures, the large groups, the groups of the held-out phases, the singletons (Results, "Relaxation of the valid structures"). Its paths are arguments |
| `q5_bins_2026-11-03.py`, `q5b_reach_bond_2026-11-03.py` | the outcomes of the generated CIFs by prompted cell size and verdict. The columns `bond_pct_of_bin` and `reach_pct` that the second prints are the two bond columns of Supplementary Table S3 (bond failures, reaching the bond test). Each takes the per-CIF table of this repository as its one argument. From `06_analysis/`: `python -I -B later_checks/q5b_reach_bond_2026-11-03.py ../02_cif_llama/read_validate/results/batch2_structures.csv.gz` |
| `check_selected_vs_trainsplit_2026-11-05.py`, `selected_vs_trainsplit_2026-11-05.csv` | the selected compositions against the splits of CIF-LLaMA: 2,764 of the 2,772 have no CIF of their composition in any split. The other eight are the seven held-out phases and CeCo12 (Results, "CIF-LLaMA fine-tuning and the format check") |
| `match_ceco12_oqmd_2026-11-05.py` | the CeCo12 structure of Table 6 against the one training CIF of its composition: the same structure. It reads the structure N 175 of the DFT set, as relaxed by the potential and as optimized by DFT. Supplementary Data 1 has both |
| `check_seen_ternaries_2026-11-16.py` | what the two generative models had seen of the ternaries and quaternaries of the system. At the 2:17 ratio, both corpora of the composition model hold Ce2Co16Cu and Ce2Fe12Co5, and the magnetic corpus also holds Ce2Fe16Co. The training split of CIF-LLaMA holds one CIF each of Ce2Co16Cu and Ce2Fe12Co5, and the binaries Ce2Co17 and Ce2Fe17 in both types (Results, "DFT results"). Its one argument is the project tree, where it reads the two corpora and the CrystaLLM corpus. In its constants `BROAD` and `MAGNET`, the first folder under the root of that tree is the placeholder `<top-level folder>` |
| `heldout_own_mp_rerun_2026-11-18.py` | the representatives of the ten groups of the held-out phases, each against the phase's own MP structure: normalized displacements of 0.000 to 0.014 (Results, "Calibration against known phases and DFT") |
| `neighbors_from_dumps_2026-11-14.py`, `table_XCo2_2026-11-14.csv` | why the screen gives CeCo2 a moment. The table lists the 44 entries XCo2 in the corpus of the screen, over its training, validation and test splits (data of the companion paper). Its 23 rows of space group Fd-3m are the cubic Laves phases: CeCo2 and 22 others over the three splits, of which 21 carry a net moment. 16 of the 22 are in the training split, and 15 of these carry a net moment, the counts of the paper (Results, "Magnetism screen and shortlist"). The script's one argument is the project tree. In its constant `DUMP`, the first folder under the root of that tree is the placeholder `<top-level folder>` |
| `check_table5_2026-11-01.py`, `table5_vs_table6_2026-11-04.py` | Table 5 against Table 6: the DFT energies and moments of the 20 representatives of Table 5 (Results, "DFT results"). The second script runs on the table of this repository: `python -I -B later_checks/table5_vs_table6_2026-11-04.py ../05_dft_set/results/compare_shortlist_dft_2026-10-29.csv` |
| `merge_magsieve_2026-11-02.py` | what DFT shows about the scores that MagSieve lowered: of the 371 shortlisted representatives, 180 lowered and 191 not, the median ratio of the DFT moment to the undecorated prediction (0.92 and 0.99), the Mann-Whitney test (Results, "DFT results") |
| `merge_hull_check_2026-11-02.py` | the MP hull rebuilt from the 53 entries of Table 3, and the DFT set on a hull with this run's controls in place of the MP entries of the held-out phases (Results, "DFT results") |
| `check_offfamily_prototypes_2026-10-30.py`, `offfamily_prototypes_2026-10-30.csv` | the off-family structures of the shortlist and the 15 candidate structures against known structure types (it needs `MP_API_KEY`): five 1:11 structures have the BaCd11 type (Results, "DFT results") |
