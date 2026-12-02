# 04 Magnetism screen with SD-ChemGNN and MagSieve

Stage 4 of the pipeline. SD-ChemGNN predicts the net magnetization of every
near-hull relaxed structure; MagSieve ranks the group representatives; the
shortlist is every representative ranked at or above the held-out CeFe2.
Both tools are from the companion paper and are used with the weights
deployed there, unchanged. One MagSieve setting is this work's:
`--fim-first re_vs_tm` (the script's default, `release`, is the companion's
order of the spin configurations).

## The companion repository

Clone https://github.com/LaiWei36/Sdchemgnn. The scripts here need from it:

- `02_data_curation/atom_init.json`, `build_crystal_graph_dataset.py`,
  `site_moment_labels.py` (the crystal-graph builder: 7 A cutoff, 50
  Gaussians, 95 node features);
- `03_sdchemgnn/` with `trained_model/best_model.pt` (md5
  `8cf964791604314311298a893ca2f524`) and its parameter files;
- `04_magsieve/` (`ordering_router.py`, `magsieve_selector.py`, the proposer);
- the training features of the deployed run for the router,
  `phase0d_train_meta.csv`, `phase0d_train_h.npy` and
  `phase0d_train_cand.txt` (82 MB), produced by the companion's scoring pass
  over its training split; the router is refitted from them at every run.

Both MagSieve scripts carry a constant `ROOT`, now the placeholder
`"<path to the project tree>"`, from which they ran in the project tree.
`magsieve_pool_pass.py` loads the driver from
`ROOT + "/CIF_LLaMA/structure_generation/score_mag_batch.py"` (here the
driver is `score_mag_batch.py` in this folder) and the companion release
from `ROOT + "/for_github"`; `magsieve_router_pool.py` puts
`ROOT + "/for_github/04_magsieve"` and `ROOT + "/for_github/03_sdchemgnn"`
on `sys.path`. Point these three paths at the clone and at this folder
before running.

## Files

| file | role |
|---|---|
| `score_mag_batch.py` | the driver: reads the POSCAR records of a score root, builds the graphs with the companion's builder, runs the model with the three decoration channels at zero (the undecorated mode) and writes the prediction per formula unit and per atom; resumable per shard |
| `make_magscreen_input.py` | writes the score root of the relaxed near-hull structures from the relaxation output |
| `score_mag_relaxed.slurm` | the screen over the relaxed structures, 10 tasks of 20 shards |
| `build_reps_scoreroot.py` | a one-shard score root of the 1,314 representatives |
| `magsieve_pool_pass.py` | the MagSieve scoring pass on the representatives: up to eight collinear spin configurations per structure from the companion's proposer, scored in the decorated mode; `--fim-first re_vs_tm` puts the configuration with the cerium moments against the transition-metal moments first |
| `magsieve_router_pool.py` | the ordering router (gradient-boosted trees fitted on the companion run's training features), then the demote-only selector: the ranking score is the smaller of the undecorated prediction and the decorated prediction of the routed configuration, per atom |
| `build_shortlist_2026-10-22.py` | the shortlist: every representative ranked at or above the representative of the largest group of the held-out CeFe2, with the seven held-out phases as controls |
| `analyze_fullpool_2026-10-22.py` | the summary of the screen over all 25,740 near-hull structures (Results, "Magnetism screen and shortlist") |
| `results/magsieve_ranking_2026-10-22.csv` | all 1,314 representatives ranked as run for the paper (`--fim-first re_vs_tm`; `magsieve_router_pool.py` writes the file as `magsieve_shortlist_2026-10-22.csv`): undecorated moment, MagSieve score (`rank_atom`), class, whether the score was lowered (`acted`) |
| `results/shortlist_CeFe2_2026-10-22.csv` | the shortlist of 371 representatives in 179 compositions, and the three held-out phases that rank below the yardstick. The column `control` is true for the 14 rows of held-out compositions: the nine control structures of the paper and five other groups of CeFe2 |
| `results/fullpool_predictions_2026-10-22.csv.gz` | the undecorated predictions of all 25,740 near-hull structures, each with its group (`group_id`) and the support of its composition (`support`, the size of the composition's largest group) |

## Run order

```bash
python make_magscreen_input.py --near <umlip_nearhull_ids.csv> --relax-root <relax root> --out <mirror>
sbatch score_mag_relaxed.slurm                                    # score_mag_batch.py per shard
python build_reps_scoreroot.py <relax root> <reps root>
python -B magsieve_pool_pass.py --score-root <reps root> --ids <reps root>/reps_ids.csv \
    --out <pool dir> --fim-first re_vs_tm
python -B magsieve_router_pool.py <pool dir> <companion feature dir> <regroup/groups.csv> \
    <composition ranking csv> <out dir>
python build_shortlist_2026-10-22.py <out dir>/magsieve_shortlist_2026-10-22.csv <shortlist csv>
python analyze_fullpool_2026-10-22.py <relax root> <reps shard csv> <composition ranking csv> <out dir>
```

`score_mag_relaxed.slurm` changes to the parent of the folder it is submitted
from and expects `score_mag_batch.py` there, with the companion clone in a
folder `sdchemgnn_release`. `<composition ranking csv>` is the ranking of
stage 3 (`06_analysis/results/ranking_2026-10-21.csv`), not the MagSieve
ranking. `<reps shard csv>` is `shard_000_mag.csv`, which `score_mag_batch.py`
writes when it is run on the score root of the representatives.

The reported moment of every structure is the undecorated prediction, read
per atom. A proposed configuration can only lower a structure's rank, never
raise it. The ranking and the shortlist were fixed before any DFT result of
the set was known.
