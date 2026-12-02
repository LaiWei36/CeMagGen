# 03 Relaxation with MACE-MPA-0, the MP hull, the grouping

Stage 3 of the pipeline. Every valid structure of the batch is relaxed with
the universal potential MACE-MPA-0, its formation energy is read against the
potential's own relaxed elements, and its distance to the Materials Project
hull decides whether it enters the reading of its composition.

| file | role |
|---|---|
| `relax_batch_umlip.py`, `relax_batch_umlip.slurm` | relaxes the valid structures of one shard, cell and positions together: FIRE in ASE under the Frechet cell filter, stop when the largest force is below 0.02 eV/A or after 300 steps (a run that has not converged after 300 steps keeps its last energy and is flagged unconverged); resumable per shard |
| `check_umlip_batch.py` | progress per shard and the resubmission list |
| `aggregate_umlip_relax.py` | one table of all relaxed structures: the formation energy from `data/relax_mace_elements.csv`, dE against the hull of `data/compositions_labelhull.data`, and the list of near-hull structures (dE of at most 0.10 eV/atom) |
| `regroup_relaxed.py`, `regroup_relaxed.slurm` | groups the near-hull structures of each composition across all its cells with the structure matcher at its default tolerances, species compared; the medoid of each group is its representative; support = the members of the largest group, value = its median dE |
| `read_regroup_2026-10-21.py` | the reading: compositions ranked by support and then by value, the tiers, the held-out phases |
| `hull_from_labels.py` | builds the MP hull of the Ce-Co-Fe-Cu system from the MP formation energies and writes dE per composition. It reads the MP entries from `--labels`. The project read them from the MP records of its graph-network training set, which are not included, and Supplementary Table S4 of the paper lists the 79 entries. It reads the cell compositions from `--infile`, one row `<cell composition>_hull, 0.000000` each. The list of the run is not included. The hull file of `data/` has the same first two columns and can serve as `--infile`. The hull that the script wrote is in `data/` |
| `q1_hull79_2026-11-03.py`, `data/mp_hull_entries_79_2026-11-03.csv` | the 79 MP entries of the hull with their formation energies (Supplementary Table S4), listed by the script from the MP records that `hull_from_labels.py` reads (not included). The column `energy_above_hull` is the value stored in the MP record, not the dE of the paper |
| `data/compositions_labelhull.data` | the hull formation energy at 11,600 of the 11,709 prompted cell compositions, among them every cell with a valid structure (the third column is minus the hull energy, the convention of the aggregation) |
| `data/relax_mace_elements.csv` | the potential's relaxed elemental references: bcc Fe, hcp Co, fcc Cu, fcc Ce |
| `make_valid_ids.py` | wrote the valid-id list from the per-CIF table (`02_cif_llama/read_validate/results/batch2_structures.csv.gz`). Its constant `BS` is a placeholder for the folder that holds the table. With `BS` set, the script writes the list into that folder, and it is the list of `data/` byte for byte |
| `data/magscreen_valid_ids_2026-10-10.csv` | the valid-id list that the relaxation and its aggregation read: one row per valid structure, 167,823 in all, with its shard, formula, cell composition and atom count. The list keeps the name of its first use, a magnetism screen of the generated structures before relaxation, which the paper does not use. Its column `dE` is the surrogate's value. The aggregation carries it along as `screen_dE`, and no number of the paper depends on it |
| `results/umlip_relax_structures.csv.gz` | the relaxation of the 167,823 valid structures, as `aggregate_umlip_relax.py` wrote it: steps, convergence, displacement, volume change, the formation energy, the hull energy and dE (`mace_dE`). 25,740 of them lie within the window. The column `fmax_final` is the largest atomic force after the run. The stopping test is ASE's, on the forces of the cell filter, so `fmax_final` is 0.02 eV/A or more for 4,782 of the converged runs (0.039 at most). The column `screen_dE` is the surrogate's value and is not used by the paper |

The chain, from this folder, in the `umlip` environment:

```bash
sbatch relax_batch_umlip.slurm                                   # array 0-199
python check_umlip_batch.py --ids <valid ids csv> --out <relax root> --job <job id>
python aggregate_umlip_relax.py --relax-root <relax root> --ids <valid ids csv> \
    --manifest ../02_cif_llama/generate/batch2_manifest.csv \
    --elements data/relax_mace_elements.csv --hull data/compositions_labelhull.data \
    --out <relax root> --date <date>
sbatch regroup_relaxed.slurm                                     # regroup_relaxed.py, 64 cores
python read_regroup_2026-10-21.py <relax root> <out dir>
```

The valid-id list is `data/magscreen_valid_ids_2026-10-10.csv`. The job script
reads it by its bare name from the folder it is submitted from, so copy it
there first.

## `reference_check/`: the potential on the MP phases of the system

| file | role |
|---|---|
| `make_umlip_inputs.py` | the input set of the check, the 53 MP entries of the system within 0.10 eV/atom of the MP hull among them. It reads them from folders of the project that are not included |
| `relax_umlip.py`, `relax_umlip.slurm` | the relaxation tasks: free (cell and positions), fixed cell, single point, the elements; MACE-MPA-0 or Orb-v3 |
| `analyze_umlip_pilot.py` | the analysis of the check against its pass criteria |
| `check53_stats_2026-10-27.py` | the statistics of the 53 MP entries after relaxation with MACE-MPA-0 (Table 3 of the paper) |
| `pilot_mace_reference.csv` | the 53 entries: largest displacement, volume change, energy released, the potential's and the MP's formation energies. Its columns `screen_Ef` and `screen_dE` are empty |

```bash
python check53_stats_2026-10-27.py pilot_mace_reference.csv
```
