# 02 CIF-LLaMA

Stage 2 of the pipeline: a Llama 3 8B fine-tuned on CIF text writes crystal
structures for a prompted cell composition. Six folders.

## `finetune/`: tokenizer, fine-tuning, merge

The corpus is the CrystaLLM CIF dataset (Antunes, Butler and Grau-Crespo,
Nature Communications 2024). The chain, in order:

| file | role |
|---|---|
| `convert_new.py` | the CrystaLLM pickle to the train, validation and test text files, one CIF per line. The paper's split was run with `--train_ratio 0.8 --valid_ratio 0.1 --test_ratio 0.1` (seed 42, the default). The script's own default ratios are 0.9, 0.05 and 0.05 |
| `add_cif_tokens_to_llama_new.py`, `spacegroups.txt` | adds to the Llama 3 tokenizer the tokens that it lacks, 289 in all: the 31 CIF tags, 226 of the 227 space-group symbols of `spacegroups.txt` (CrystaLLM's list; Cc is a Llama 3 token already), 31 element symbols and the end-of-file marker `<\|end_of_cif\|>`; it needs the `periodictable` package |
| `prepare_dataset_new.py` | tokenizes the text files into the training dataset |
| `prepare_length.py`, `prepare_length_cpus.sh` | adds a length column (run once) |
| `train_lora_cif.py` | LoRA fine-tuning; the deployed run trained LoRA matrices of rank 16 on the seven projections of every layer, 545 embedding rows (the 289 added tokens and the 256 special tokens of Llama 3) and the output head for two epochs (114,286 steps at a batch of 32, FlashAttention-2, final evaluation loss 0.182) |
| `crystal_llama_training_8_H200_gpus.sh` | the job script of the deployed run, `torchrun --nproc_per_node 8 train_lora_cif.py` |
| `merge_llama_3_8B_with_lora_new.py` | merges the adapter into the base model (the merged model is what generation loads) |
| `retrieve_losses_from_out.py`, `plot_losses_epochs.py` | the losses from the job log of the deployed run (job 18857609; the log is not included), plotted against the epoch. Both work in the current folder: from `results/`, `python ../plot_losses_epochs.py` plots the two tables below |
| `results/train_losses.csv`, `results/eval_losses.csv` | the losses that `retrieve_losses_from_out.py` extracted from that log: the training loss every 20 optimizer steps, and the validation loss at the 22 evaluations, from 0.221 to 0.182 (Results) |

## `model/`: the released adapter

Built with Meta Llama 3. The deployed CIF-LLaMA is released as
`Llama-3-8B-CIF-LLaMA`, an adapter to Meta-Llama-3-8B, under the Meta Llama 3
Community License. `model/adapter/` holds its configuration and the extended
tokenizer, and its weights (4.4 GB) are attached to the repository's release
in three parts. `model/get_cif_llama.py` downloads and checks the parts, merges
the adapter into Meta-Llama-3-8B as `finetune/merge_llama_3_8B_with_lora_new.py`
does, and checks every tensor of the result against the deployed merge
(`model/README.md`).

## `generate/`: the batch

| file | role |
|---|---|
| `make_prompt_file.py` | the composition-only prompt, `data_<cell composition>` with the elements in electronegativity order. The file is adapted from CrystaLLM's `bin/make_prompt_file.py` (MIT License). Among the changes, two functions of its `crystallm/_utils.py` are copied in, a module docstring is added, and `get_prompt` writes line ends as a literal backslash and n by default |
| `inference_merged_model.py` | the batched generator (model loaded once) |
| `inference_merged_model_batch.py` | the same generator over a file of CIFs, one composition-only prompt per line, resumable; the format check runs it |
| `create_cifs_batch.py` | generation for one reduced formula over a range of cells |
| `generate_structures.py` | the multi-composition driver of the batch, resumable; sampling at temperature 0.8, top-p 0.90, top-k 50, repetition penalty 1.05, 4,096 new tokens, batch 32, seed 0 |
| `make_batch2_configs.py` | writes the 200 shard configs from `stage2_batch2.csv`: every integer multiple of the reduced formula with 4 to 112 atoms, 200 structures per cell, 11,709 cells in all |
| `batch2_cfg_000.py` | one shard config, as an example |
| `batch2_manifest.csv` | the manifest: formula, family, formula atoms, the conventional cells of the family, shard |
| `gen_batch2.slurm` | the array job, one A100 per shard |
| `check_batch2_shards.sh`, `analyze_batch2_status.py` | which shards need resubmitting; completeness and timing from the logs |

```bash
python make_batch2_configs.py --batch ../../01_composition_model/harvest/stage2_batch2.csv
                                                # batch2_cfg_000.py ... batch2_cfg_199.py, batch2_manifest.csv
sbatch gen_batch2.slurm                         # 2,341,800 structures
```

## `read_validate/`: reading, validity, POSCAR records

| file | role |
|---|---|
| `cif_read_repair.py` | the multiplicity-checked reader: expands every listed site under the operators of the declared space group, groups the images within 0.02 A, compares the number of groups with the stated multiplicity, and writes the repaired CIF with its coordinates at five decimals |
| `is_valid_paper.py` | the four validity criteria of Antunes et al. (formula consistency, multiplicity consistency, bond lengths, space-group consistency) on the repaired file |
| `calculate_cif_similarity.py` | `parse_structure` and the structure-matcher comparison against reference structures |
| `cif2jsonl.py` | the repaired CIFs to POSCAR records with a stoichiometry check; these records are what the relaxation reads |
| `utils.py` | the five CIF functions that `cif2jsonl.py` needs (it imports three, and one of them, `postprocess`, calls the other two), CrystaLLM's post-processing (MIT License), cut from the project's module of that name |
| `score_batch2.sh`, `score_batch2.slurm` | per shard: repair, validity, POSCAR records. The script's last two stages, a graph-network surrogate of the formation energy, are not used by the paper, and their code is not here: run it with `STAGES=123` |
| `aggregate_batch2.py` | joins the per-shard outputs into per-structure, per-cell and per-composition tables with the validity rates; its hull is `03_relaxation/data/compositions_labelhull.data` (`--hull`). As run, it also reads the surrogate's predictions and stops when no shard has them. With `--from-structures` it needs no shard: it derives the per-cell table and the two rate tables of `results/` from the per-CIF table. From `read_validate/`: `python -I -B aggregate_batch2.py --from-structures results/batch2_structures.csv.gz --hull ../../03_relaxation/data/compositions_labelhull.data --manifest ../generate/batch2_manifest.csv --out <output dir>`. On Windows, where the three tables were written, they come out byte for byte. On Linux they differ only in their line ends (LF for CR LF). The run writes two more files: a per-composition table (counts, rates and the surrogate's values) and a copy of the per-CIF table, which equals it but for the last printed digit of some displacements below 1e-13 A. So give an `<output dir>` other than `results/`, where the copy would replace the table |
| `results/batch2_structures.csv.gz` | the per-CIF table (the per-structure table of `aggregate_batch2.py`): the outcome of every generated CIF, 2,341,800 rows. A row gives the prompted cell of the CIF, whether the reader resolved it (`resolved`), the largest displacement of an atom in its merges (`max_displacement_ang`), and its validity verdict (`verdict`). The verdict is `valid`; or `formula`, `multiplicity`, `bond_length` or `space_group`, the criterion at which the CIF fails; or `not_repaired` for a CIF that the reader flags; or `error` or `postprocess_error` for one on which the validity check stops with an error, for example because the structure cannot be built. The table holds no coordinates. The columns `screen_status`, `screened`, `E_f` and `dE` belong to the surrogate and are not used by the paper. `hull_minus_Ef` is minus the MP hull energy at the cell composition, empty for the 109 cells without a hull value, and `min_interatomic_ang` is empty |
| `results/batch2_cells.csv` | the outcome of every prompted cell, as `aggregate_batch2.py` wrote it: its 200 CIFs (`n`), how many the reader resolved (`n_resolved`) and how many are valid (`n_valid`). Over the 11,709 cells these sum to 2,341,800, 1,718,640 and 167,823. The columns `n_screened`, `n_valid_screened`, `screened_pct` and `dE_*` belong to the surrogate and are not used by the paper |
| `results/batch2_rates_by_bin.csv`, `results/batch2_rates_by_family.csv` | the same counts by prompted cell size, and by family, group of the selection, number of elements and held-out phase. The first gives the resolved and the valid rates of Supplementary Table S3. Three things come from the per-CIF table instead: the two bond columns of Supplementary Table S3 (`06_analysis/later_checks/q5b_reach_bond_2026-11-03.py`), the count of CIFs that fail the bond-length criterion (1,119,691 rows with the verdict `bond_length`), and the reader's merge statistics (of the resolved CIFs, 35.7% have a `max_displacement_ang` above 1e-6 A, and the median of these is 4e-4 A). The columns `n_screened`, `n_valid_screened` and `screened_pct` are the surrogate's |
| `LICENSE_CrystaLLM` | the MIT License of CrystaLLM, for its code and lists in this repository |

Every consumer of a generated CIF uses the reader. Validity and every later
stage see the same reconstructed structure.

## `structure_type/`: the comparison with the family types

| file | role |
|---|---|
| `build_prototype_templates.py` | the family templates from Materials Project donors, in the conventional setting |
| `compare_to_prototype.py` | the species-mapped comparison of generated structures with their family's templates, per cell; pass `--scripts-dir ../read_validate`, the folder of the reader it imports |
| `fetch_reference_structures.py` | the MP ground states of given formulas (`MP_API_KEY`) |
| `fetch_templates_2026-10-26.py` | the stand-in templates of the families without a Ce member (`MP_API_KEY`) |
| `templates/` | the fetched templates: hexagonal Ce2Co17 (mp-2216), ThMn12 (mp-31221), SmFe12 (mp-1104899), LaCo13 (mp-30559), Nd6Fe13Sn (mp-21834), and the CSV that lists them; and the MP structures of the six Ce compounds that are the templates of the other families: CeCo5 (mp-764), rhombohedral Ce2Co17 (mp-1105572), CeCo3 (mp-570872), Ce2Co7 in its two types (mp-1196386, mp-1188550) and CeCo2 (mp-1112) |
| `template_match_reps_2026-10-26.py` | the comparison for the relaxed representatives (Results, "Distinct structures"): 1,126 are of family compositions, and the 188 off-family ones have no template. Like the scripts of `06_analysis/`, it reads the project's folder layout: the tables of the grouping (`06_analysis/results/regroup_groups.csv` and `regroup_compositions.csv` here) and the structure files of the representatives, which are not included. It takes the six templates of the Ce compounds from the folder of its constant `REF`, and the fetched templates with their CSV from `<output dir>/templates`. So set `REF` to `templates/` and run it with this folder as `<output dir>`. A template that it does not find is skipped with a printed line, and a representative that it cannot read is listed as unreadable. Neither stops the run, and the counts then come out wrong |
| `results/template_match_reps_2026-10-26.csv` | the output of that comparison, one row per representative: the number of templates of its family (`n_templates`), whether it matched (`matched`), the matching template and the normalized displacement (`rms`). A representative is compared after its transition metals are mapped to the host species of the template. So the two groups of the held-out phase Ce2Fe17 are compared with the Ce2Co17 templates here (`rms` 0.021 and 0.025). The paper's 0.000 to 0.014 for the held-out phases compares each group with the phase's own MP structure (`06_analysis/later_checks/heldout_own_mp_rerun_2026-11-18.py`) |

Before matching, every transition metal of a generated structure, copper
included, is mapped to the template's host metal; cerium stays. A match is a
statement about the structure type only.

## `formatcheck/`: the format check

| file | role |
|---|---|
| `formatcheck_june.py` | converts the generator's output for the prompts of the 35,000 test-split CIFs of CrystaLLM's corpus and summarizes the reader's report and the validity verdicts by prompted cell size |
| `formatcheck_june_gen.slurm`, `formatcheck_june_score.slurm` | the generation job (8 GPUs, the 35,000 test-split prompts, the batch's sampling settings; it runs `generate/inference_merged_model_batch.py`) and the scoring job |
| `formatcheck_june_numbers.py` | the numbers of the format check in the paper (the text and Supplementary Table S2), from four tables of `results/`. It reads them under the constant `ROOT`, at the paths of the project tree that its constants `SG` and `VR` give. In `VR`, put any folder name in place of `<top-level folder>`. Its docstring shortens the fourth path |
| `results/formatcheck_june_results.csv`, `results/formatcheck_june_repair_report.csv`, `results/formatcheck_june_verdicts.csv`, `results/formatcheck_june_summary.txt` | the outcome of the 35,000 CIFs of the format check: one row per CIF with its prompted cell, whether the reader resolved it and its validity verdict; the reader's report; the verdicts of the resolved CIFs; and the summary that `formatcheck_june.py` wrote |
| `results/test_lines_1_35000.csv` | the 35,000 test-split prompts: source, composition, atoms, space group, and whether the composition has a CIF in the training split (`red_in_train`); `match/heldout_prompts.py` wrote it |
| `match/` | the structure match of the format check: `heldout_prompts.py` (the split replayed, the flags of the prompts), `fm1_extract_2026-11-03.py` to `fm4_analysis_2026-11-03.py` (each generated CIF compared with its own test CIF by the structure matcher), `recount_2026-11-03.py` (an independent recount) and `spotcheck_2026-11-03.py`. All but the recount read the project's folder layout. Of what they read there, the tables of `results/` and the modules of `read_validate/` and `generate/` are included. Not included are the CrystaLLM corpus, the archive of the 35,000 generated CIFs (`formatcheck_june_generated_2026-10-09.tar.gz`) and the files that the chain writes on the way. The recount runs on the tables of this repository, from `formatcheck/`: `python -I -B match/recount_2026-11-03.py results/match_per_line_2026-11-03.csv results/test_lines_1_35000.csv`. It and `fm4_analysis` print the match rate by cell composition, 76.7% of 12,915 valid CIFs |
| `results/match_per_line_2026-11-03.csv` | the outcome of that match, one row per CIF (`fit`). Joined on `truth_line` = `line` with the column `red_in_train` of `results/test_lines_1_35000.csv`, it gives the match rate of the paper: 7,332 of the 9,058 valid CIFs whose reduced composition has no CIF in the training split, 80.9% |

The deployed weights return a valid file for 94.5% of the 35,000 test-split
prompts under the batch's reader and criteria.

## Running the job scripts

The job scripts of this stage ran in one folder tree on the cluster, which
they call `$SCRIPTS` (`scripts/`) and `$STRUCT` (`scripts/structure_generation/`).
The second column of `PROVENANCE.tsv`, `path_in_scripts_tree`, gives the
place of each file that was in it or in the project's copy of it:
`scripts/...` or `scripts/structure_generation/...`. The column is empty for
a file that was kept elsewhere, and the loop below skips those. In the
project's own tree, which some programs name, `scripts/` is
`CIF_LLaMA/scripts/` and `scripts/structure_generation/` is
`CIF_LLaMA/structure_generation/`. To run a job script as it ran, copy the
files back into the layout of the cluster. From the
repository root, with `RUN` a new folder outside it:

```bash
RUN=../run
awk -F'\t' 'NR > 1 && $2 != "" && $1 ~ /^02_cif_llama\// && $1 !~ /^02_cif_llama\/model\// && $1 !~ /\/results\//' PROVENANCE.tsv |
while IFS=$'\t' read -r pub src rest; do
  dst="$RUN/HIOP_LLLaMA/HIOP-LLaMA/$src"
  mkdir -p "$(dirname "$dst")" && cp "$pub" "$dst"
done
export PROJECT_ROOT="$(cd "$RUN" && pwd)"
```

The job scripts then find their files under
`${PROJECT_ROOT}/HIOP_LLLaMA/HIOP-LLaMA/scripts/`. They also expect the
merged model in `scripts/llama3-8b-cif-merged/` (`model/get_cif_llama.py
--out`) and the test file of the format check in
`dataset_crystal_cifs/test.txt` beside `scripts/` (`finetune/convert_new.py`).
