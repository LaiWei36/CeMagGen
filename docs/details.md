# Detailed notes

The full notes on the files, the run order and the sources. For a short overview see the [main README](../README.md).
Paths are relative to the top folder of the repository.

Code and result tables of the pipeline described in the manuscript of the same
title: a
composition language model proposes compositions, a fine-tuned Llama 3
(CIF-LLaMA) writes crystal structures for them, a universal interatomic
potential (MACE-MPA-0) relaxes every valid
structure and places it against the Materials Project (MP) convex hull,
SD-ChemGNN with MagSieve ranks the distinct near-hull structures by their net
magnetic moment, and the shortlist goes to DFT. The repository is
https://github.com/LaiWei36/CeMagGen.

Built with Meta Llama 3. The fine-tuned CIF-LLaMA is released as
`Llama-3-8B-CIF-LLaMA`, an adapter to Meta-Llama-3-8B, under the Meta Llama 3
Community License. The code that merges the two and checks the result is in
`02_cif_llama/model/` (see "License" below).

The programs are the ones the paper's runs used, copied unchanged except for
the edits described below ("Edits made after the runs"), and
reorganized into stage folders. `PROVENANCE.tsv` lists every file except
the nine `README.md` files, the `docs/` folder, the top-level `LICENSE`, `.gitattributes` and
itself. For each file it gives its place in the `scripts/` tree of the runs
where it had one (on the cluster, or in the project's copy of that tree), the
md5 of the original file, its own md5, its size and its role.
`02_cif_llama/README.md` describes that tree under
"Running the job scripts". Each stage folder
has its own README with the run order and the commands. Section and figure
numbers inside the programs are those of earlier drafts of the paper. Table
numbers are the paper's, except in five scripts of `06_analysis/`, for which
its README gives the paper's numbers.

| folder | stage |
|---|---|
| `01_composition_model/` | the two training corpora, the composition language model (training, sampling, evaluation), the harvest and the directions map that gave the 2,772 compositions of the batch |
| `02_cif_llama/` | CIF-LLaMA: tokenizer, fine-tuning and merge; the released adapter and the code that rebuilds the deployed model from it; generation of the batch (every cell of 4 to 112 atoms, 200 structures per cell); the multiplicity-checked reader and the four validity criteria; the structure-type comparison; the format check |
| `03_relaxation/` | MACE-MPA-0 relaxation of every valid structure, formation energies against the potential's own elements, the MP hull, the window, the grouping of identical relaxed structures with support and value; the check of the potential on the MP phases of the system |
| `04_magnetism_screen/` | SD-ChemGNN undecorated predictions of all near-hull structures, MagSieve on the 1,314 representatives, the shortlist at the CeFe2 yardstick |
| `05_dft_set/` | the DFT set (the shortlist in rank order, with the seven held-out phases as controls), the ingestion of the return and its comparison with the potential and the screen; the full optimization of 16 structures; Supplementary Data 1 of the paper |
| `06_analysis/` | the scripts that computed the paper's tables and numbers from the results, the record scripts of the later checks, and the small result tables |
| `environment/` | the exported conda environment of the structure generation and the magnetism screen, and notes on the other two environments |

## Names in the code and terms of the paper

The programs and these READMEs keep the names that the code uses. The paper
has its own terms for some of them.

| in the code and in these READMEs | in the paper |
|---|---|
| the batch, batch 2 | the selected compositions; the CIFs generated for them; the relaxed structures |
| `novel` (a column of the map and of the DFT comparison table) | unlisted: absent from both training corpora. In the DFT comparison table the column is also false for the seven held-out phases, which the paper leaves out of its counts of unlisted compositions from the relaxation on |
| `other` (in the family column) | an off-family composition |
| Comp-Broad, Magnet-NNk | the broad corpus, the magnetic corpus |
| Phase A, Phase B | training on the broad corpus, fine-tuning on the magnetic corpus |
| the harvest | the restricted runs (500,000 kept samples) |
| the directions map | the distinct sampled compositions after the dilute ones are dropped (5,102), with their family labels |
| holdout, the held-out controls | the seven held-out phases |
| the conventional cells (`conv_cells`) | the recovery cells |
| the stop token, the CIF keywords | the end-of-file marker, the CIF tags |
| evaluation loss | validation loss |
| the ranking score (`rank_atom`), the router, demoted (`acted`) | the MagSieve score, the classifier of magnetic ordering, a lowered score |
| the label hull (`labelhull`) | the MP hull |
| the held-out format check (in the summary file and in the scripts) | the format check on test-split CIFs |
| screened, `n_screened`, `screen_dE` | not in the paper: values of an energy surrogate that the paper does not use. The screen of the paper is the magnetism screen |
| the collaborator | not a term of the paper: the coauthor who ran the DFT calculations |
| the pipeline | the route |

## What the repository depends on

- **The companion repository** of SD-ChemGNN and MagSieve,
  https://github.com/LaiWei36/Sdchemgnn. Stage 4 imports its code
  (`02_data_curation/build_crystal_graph_dataset.py`, `03_sdchemgnn/`,
  `04_magsieve/`) and uses its deployed weights
  (`03_sdchemgnn/trained_model/best_model.pt`, md5
  `8cf964791604314311298a893ca2f524`). Nothing of it is copied here. The
  ordering router of MagSieve is fitted on the training features of the
  companion paper's deployed run (`phase0d_train_meta.csv`,
  `phase0d_train_h.npy`, `phase0d_train_cand.txt`, 82 MB), which are not in
  this repository either; see `04_magnetism_screen/README.md`.
- **Meta-Llama-3-8B** (Meta's license) as the base model of CIF-LLaMA: the
  released adapter is merged into it, so get it from Meta or from Hugging
  Face after accepting the license. The CrystaLLM CIF dataset (Antunes,
  Butler and Grau-Crespo, Nature Communications 2024) is its fine-tuning
  corpus.
- **CrystaLLM** (MIT License): `02_cif_llama/read_validate/is_valid_paper.py`
  reproduces its four validity checks and `utils.py` its CIF post-processing,
  `02_cif_llama/finetune/spacegroups.txt` is its list of space-group
  symbols, and the CIF tags that
  `02_cif_llama/finetune/add_cif_tokens_to_llama_new.py` adds are its lists.
  `02_cif_llama/generate/make_prompt_file.py` is adapted from its
  `bin/make_prompt_file.py`. Among the changes, the two property-block
  functions of its `crystallm/_utils.py` are copied in, a module docstring
  is added, and `get_prompt` writes line ends as a literal backslash and n
  by default.
  CrystaLLM's license notice is
  `02_cif_llama/read_validate/LICENSE_CrystaLLM`.
- **MACE-MPA-0** through `mace-torch`, and ASE for the relaxation.
- **A Materials Project API key** in the environment variable `MP_API_KEY` for
  the scripts that fetch structures or energies. No key is stored in any file.
- **pymatgen** throughout. The structure matcher runs at its default
  tolerances.
- **Materials Project data.** The template structures, the hull energies of
  `03_relaxation/data/` and the MP columns of the tables are Materials
  Project data, under the Creative Commons Attribution 4.0 License.
- **The CrystaLLM corpus.** The tables of
  `02_cif_llama/formatcheck/results/` and
  `06_analysis/later_checks/selected_vs_trainsplit_2026-11-05.csv` hold ids,
  compositions and space groups of entries of the CrystaLLM corpus. The
  corpus was compiled from the Materials Project, the OQMD and NOMAD, and
  it is released under the Creative Commons Attribution 4.0 License.

## What is not in the repository

The repository holds code, result tables (the largest is the per-CIF table
of the generation, 41 MB), the trained composition model
(`01_composition_model/model/trained_model/best.pt`, 40 MB) and the
configuration and tokenizer of the CIF-LLaMA adapter
(`02_cif_llama/model/adapter/`, 17 MB), about 165 MB in all. The adapter's
weights (4.4 GB) are attached to the repository's release
`cif-llama-adapter-v1` in three parts: `02_cif_llama/model/get_cif_llama.py`
downloads and checks them and merges the adapter into Meta-Llama-3-8B, which
gives back the model that generated the structures. Not included:

- the training corpora of the composition model (Comp-Broad, 401,582
  compositions; Magnet-NNk, 24,112), which `01_composition_model/dataset/`
  built from the public databases, whose later releases may differ;
- the 500,000 samples of the harvest (their 5,681 distinct compositions are
  listed in `01_composition_model/harvest/harvest_compositions_2026-11-29.csv`);
- Meta-Llama-3-8B and the merged CIF-LLaMA (16 GB), which `get_cif_llama.py`
  rebuilds from it and the adapter;
- the 2,341,800 generated CIFs, the 35,000 generated CIFs of the format
  check, and the relaxed structures and the 1,314 representatives as
  structure files. The coordinates of the 374
  structures of the DFT set, as relaxed by the potential and as optimized
  by DFT, are in `05_dft_set/results/Supplementary_Data_1.txt`, which is
  Supplementary Data 1 of the paper;
- the other DFT outputs.

The generated structures, the other relaxed structures and the other DFT
outputs are available from the corresponding authors on request.

The tables behind the numbers of the paper are in the stage folders:

- `01_composition_model/`: the 5,681 distinct compositions of the harvest,
  the 5,102 compositions of the directions map with their family labels and
  the 2,772 selected compositions (`harvest/`), the evaluation reports and
  the training logs of the composition model (`model/results/`);
- `02_cif_llama/`: the losses of the fine-tuning (`finetune/results/`), the
  manifest of the prompted cells (`generate/`), the
  outcome of every generated CIF and of every prompted cell
  (`read_validate/results/`), the format
  check and its structure match (`formatcheck/results/`), the template
  comparison (`structure_type/results/`);
- `03_relaxation/`: the 79 MP entries of the hull, the hull energies and the
  list of the valid structures (`data/`), the relaxation of the 167,823
  valid structures (`results/`), the 53 MP entries relaxed by the potential
  (`reference_check/`);
- `04_magnetism_screen/results/`: the screen's predictions for the 25,740
  near-hull structures, the MagSieve ranking, the shortlist of 371;
- `05_dft_set/results/`: the DFT manifest of 374 structures, the DFT
  comparison, the full optimization of 16 structures, Supplementary Data 1;
- `06_analysis/results/`: the 441 compositions with structures within the
  window, the 1,314 groups and their members, the ranking of the
  compositions, the table of the held-out phases.

Six tables carry values of an energy surrogate that the paper does not
use, and a seventh has two empty columns of it. The READMEs of their folders
name the columns.

## Run order

1. `01_composition_model/`: build the corpora, train the model (Phase A on
   Comp-Broad, Phase B on Magnet-NNk), draw 500,000 kept samples that start
   with Ce (the harvest), build the directions map, select the compositions
   for structure generation.
2. `02_cif_llama/`: fine-tune and merge CIF-LLaMA (or rebuild the deployed
   model from the released adapter, `02_cif_llama/model/`),
   build the shard configs of the batch, generate, repair and validate,
   convert the repaired CIFs to POSCAR records.
3. `03_relaxation/`: relax every valid structure with MACE-MPA-0, compute the
   formation energies and the distance to the MP hull, keep the window of
   0.10 eV/atom, group the near-hull structures of each composition, read
   support and value.
4. `04_magnetism_screen/`: score the near-hull structures with SD-ChemGNN,
   rank the representatives with MagSieve, cut the shortlist at the held-out
   CeFe2.
5. `05_dft_set/`: package the shortlist with the controls for DFT, ingest the
   return, compare. Then package the 16 structures of the full optimization
   and ingest its return.
6. `06_analysis/`: the tables and the numbers of the paper.

The stage READMEs give the commands. Most jobs ran on NCSA Delta through
Slurm. The job scripts are included as run except for the edits
described below, and need editing for another cluster.

## Edits made after the runs

The job scripts and one documentation file were edited after the runs, in
these ways: the job-notification lines were removed, the allocation
became `--account=<allocation>`, the cluster folder that held the project
tree became `${PROJECT_ROOT}`, the default user name of
`02_cif_llama/generate/check_batch2_shards.sh` became `$USER`, and the name
of a file store became "the project tree" in two comments and one log
message. Set
`PROJECT_ROOT` and the allocation for your cluster. In
`04_magnetism_screen/magsieve_pool_pass.py` and `magsieve_router_pool.py`
the constant `ROOT` is a placeholder; `04_magnetism_screen/README.md` says
what to point it at. The same was done to a personal path in
`01_composition_model/harvest/build_stage2_batch2.py` (the constant `V`) and
in the record scripts that read the project's folder layout (the constant
`ROOT`, `VR`, `MS`, `SCRIPTS` or `BS`, and in two of them the path of the
local Python in the docstring). On 2026-11-28 the name of one top-level
folder of the project tree became the placeholder `<top-level folder>` in
14 programs, in path constants and in docstrings (the roles of
`PROVENANCE.tsv` say which). In a copy of the project's folder layout, that
folder can have any name: put the name in place of the placeholder. In
`02_cif_llama/model/get_cif_llama.py` the
address of this repository's release was filled in, and `release_steps.md`
beside it was brought up to date. One module is cut:
`02_cif_llama/read_validate/utils.py` holds only the five CIF functions of
the project's `utils.py` that `cif2jsonl.py` needs (it imports three, and
one of them, `postprocess`, calls the other two), byte for byte; the
rest of that module, helpers of an energy surrogate that the paper does not
use, is left out. Working notes were taken out of 59 programs on
2026-11-28: who decided or asked for something, pointers to the project's
internal notes, internal labels, and the vocabulary of its drafts and
reviews. They stood in comments and
docstrings, and in six programs inside the text of a printed message
(`01_composition_model/dataset/fetch_magndata.py`,
`01_composition_model/model/phase3_compare.py`,
`04_magnetism_screen/score_mag_batch.py`,
`05_dft_set/compare_shortlist_dft.py`,
`06_analysis/compute_rebase3_2026-10-26.py` and
`06_analysis/dft_numbers_2026-10-29.py`). Apart from the texts of these
messages, seven in all, the removal changed no code. The folders of the
project's records that some programs still name, and the internal design
notes that the programs of `01_composition_model/` cite (see its README),
are not in this repository.
On 2026-11-29, `02_cif_llama/finetune/retrieve_losses_from_out.py` was
pointed at the log of the deployed run (job 18857609), where it read the
log of an earlier run, and the precision per composition of
`05_dft_set/compare_shortlist_dft.py` and
`06_analysis/dft_numbers_2026-10-29.py` was set to the rule of Methods: the
copies that were run printed 162 of 179, and these print the paper's 161.
`01_composition_model/harvest/count_harvest_2026-11-29.py` was written for
this repository.
`PROVENANCE.tsv` gives both md5s of every file it lists,
the source's and the published one's. They differ only for the files that
this section describes, 76 of the 187.

## Checking a clone

`.gitattributes` tells Git to leave the bytes of every file as they are, so
that the md5s of `PROVENANCE.tsv` hold for every clone. To check a clone, run
from its top folder, in Git Bash or on Linux:

```bash
awk -F'\t' 'NR > 1 {print $4 "  " $1}' PROVENANCE.tsv | md5sum -c --quiet
```

It prints nothing when every listed file has the md5 of its row.

## License

The content of this repository is released under the MIT License
(`LICENSE`). Three parts are under other licenses:

- the CIF-LLaMA adapter (`02_cif_llama/model/adapter/` and the weights
  attached to the release) and the merged model that `get_cif_llama.py`
  builds from it, under the Meta Llama 3 Community License
  (`02_cif_llama/model/LICENSE`, with `NOTICE` and `USE_POLICY.md` beside
  it);
- the code and the lists taken or adapted from CrystaLLM, under CrystaLLM's
  MIT License (`02_cif_llama/read_validate/LICENSE_CrystaLLM`);
- the Materials Project data and the entries of the CrystaLLM corpus, under
  the Creative Commons Attribution 4.0 License
  (https://creativecommons.org/licenses/by/4.0/).

The files of the second and third parts are named under "What the repository
depends on".
