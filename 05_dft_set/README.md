# 05 The DFT set

Stage 5 of the pipeline. The DFT set is the shortlist in rank order, followed
by the held-out phases that rank below the yardstick, so that all seven
held-out phases are in the set as controls: 374 structures of 182
compositions, each the relaxed representative of its group in the cell the
potential relaxed it to. The DFT calculations themselves were run by a
coauthor (the collaborator of the scripts) and are not part of this
repository. All 374 structures were computed with the atomic positions
relaxed at the potential's cells, and 16 of them again with a full
optimization of cell and positions (Methods, "DFT protocol").

| file | role |
|---|---|
| `make_dft_package_shortlist.py` | the package: `manifest_shortlist.csv` (one row per structure in the order to compute), `relaxed_mace/POSCAR_<N>` with the comment line `<representative> mace_relaxed N=<N>`, and a results template |
| `extract_return_2026-10-26.py` | extraction of the collaborator's archive into its own folder after an md5 check and a listing that refuses absolute names, parent references and links. Its docstring carries its first name, `extract_return_2026-10-23.py` |
| `dft_ingest_shortlist.py` | ingests the return (`POSCAR_N`, `FORMATION_ENERGY_N`, `MAGMOM_N`): the DFT formation energy, dE on the MP hull, the magnetization per cell, per formula unit and per atom, whether the structure type survived, the displacements |
| `compare_shortlist_dft.py` | the comparison with the potential and the screen: the protocol checks, DFT against the potential's formation energies at the same cells, the window, the controls against the MP, the magnetization against the screen (Results, "DFT results"). Its precision per composition is the paper's 161 of 179, by the rule of Methods (see the row of `dft_numbers_2026-10-29.py` in `06_analysis/README.md`). It runs on the table of this repository: `python -I -B compare_shortlist_dft.py results/compare_shortlist_dft_2026-10-29.csv <out dir> <date>`, with an `<out dir>` other than `results/`, where, with the date 2026-10-29, it would write over the table |
| `results/manifest_shortlist.csv` | the manifest of the 374 structures sent |
| `results/compare_shortlist_dft_2026-10-29.csv` | the comparison, one row per computed structure, with the magnetizations of the corrected return of 2026-10-29 |
| `make_dft_package_fullopt_2026-10-30.py` | the package of the full optimization: 16 structures, the 13 of Table 6, two BaCd11-type candidates and the yardstick CeFe2, each started from its DFT result at the fixed cell |
| `dft_ingest_fullopt_2026-11-02.py` | ingests the return of the full optimization: the lattice before and after, whether the structure type survived, the displacements, the formation energy, dE on the MP hull, the magnetization |
| `summarize_fullopt_2026-11-02.py` | the full optimization against the fixed-cell results and Table 6 (the last paragraph of Results, "DFT results"). It runs on the table of this repository: `python -I -B summarize_fullopt_2026-11-02.py results/dft_fullopt_results_2026-11-02.csv <log>`. Its last line checks a sentence of an earlier draft |
| `results/dft_fullopt_results_2026-11-02.csv` | the full optimization, one row per structure (the columns "DFT, full" of Table 6). Its columns of the fixed-cell run (`dft_posonly_*`), `mace_dE_eV_per_atom` and `sdchemgnn_moment_muB_per_atom` are copies rounded to three or four decimals, and `hull_Ef` is the difference of two of them. So `summarize_fullopt` prints three fixed-cell values one digit off the paper (0.020 for the 0.019 of Ce2Fe7 and 1.14 for the 1.13 of Ce3Fe7Co2 in Table 6, 2.06 for the 2.05 of CeFe9Co2 in the text), and `dft_full_dE` differs from the dE of Supplementary Data 1 by up to 0.0001 eV/atom, with the same three decimals for all 16. The unrounded values are in the comparison table. The column `within_two_bars` cuts at 0.042 eV/atom where the two bars of the paper are 0.04, and no row lies between |
| `make_supp_data_2026-11-26.py` | wrote Supplementary Data 1 of the paper from the two DFT returns and the package sent. Its inputs are arguments: the three folders of structure files, which are not included, and the two tables of `results/` (the comparison table and the table of the full optimization) |
| `results/Supplementary_Data_1.txt` | Supplementary Data 1 of the paper: the coordinates of the 374 structures as optimized by DFT at the fixed cell, of the 16 after the full optimization, and of the 374 as relaxed by the potential, each with its formation energy, its dE and, for DFT, its magnetization |

```bash
python -I -B make_dft_package_shortlist.py --shortlist <shortlist csv> --poscars <regroup/poscars> \
    --structures <umlip_relax_structures.csv.gz> --date <date>
python -I -B extract_return_2026-10-26.py <archive> <expected md5> <folder>
```

The usage lines of the other scripts are in their docstrings.
The collaborator sent the return twice. In the second return, of 2026-10-29,
the magnetizations are corrected (150 of the 374 values changed); the
structures and the formation energies are the same in both returns. The
table and the comparison script here are those of the second return.
