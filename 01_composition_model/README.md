# 01 Composition model

Stage 1 of the pipeline: a small decoder-only language model over element
sequences proposes compositions of Ce with Co, Fe and Cu. Three folders, in
the order they run.

## `dataset/`: the two corpora

| file | role |
|---|---|
| `build_datasets.py` | builds Comp-Broad (401,582 compositions, the broad corpus of the paper) and Magnet-NNk (24,112, its magnetic corpus) from the sources; `--selftest` runs without data |
| `sources.py` | the loaders of the seven datasets: Materials Project, JARVIS, OQMD, AFLOW, NEMAD, MAGNDATA, the curated set |
| `config.py` | the rules: at most four elements and 40 atoms per composition, compounds only, the magnetic gate (an experimental ferromagnetic or ferrimagnetic label, or a DFT net moment of at least 0.5 Bohr magnetons per magnetic atom), the seven held-out phases |
| `fetch_magndata.py` | retrieves the MAGNDATA entries |
| `README_dataset_pipeline.md` | the folder's own README |
| `dataset_report_v1.1.md`, `holdout_report_v1.1.txt` | the report of the corpus build used by the paper (v1.1) and the held-out phases carved out of both corpora: CeCo5, Ce2Co17, CeCo3, Ce2Co7, CeCo2, CeFe2, Ce2Fe17 |

```bash
python build_datasets.py            # the v1.1 build, all sources
```

The Materials Project source needs `MP_API_KEY` in the environment.

## `model/`: training, sampling, evaluation

| file | role |
|---|---|
| `tokenizer.py` | element-level tokenizer, a fixed periodic-table vocabulary of 122 tokens |
| `model.py` | the model: decoder-only, RMSNorm, rotary embeddings, SwiGLU, tied embeddings; the deployed size is dim 320, 8 layers, 8 heads, 9.96 M parameters |
| `train.py` | Phase A (Comp-Broad) then Phase B (Magnet-NNk, initialized from Phase A), early stopping, cosine schedule; `--selftest` |
| `generate.py` | sampling with a prefix or an element set, the hard filters, deduplication |
| `evaluate.py` | uniqueness, novelty against the corpora, held-out recovery, distributions |
| `phase3_precheck.py`, `phase3_compare.py` | pre-flight checks of the frozen corpus, comparison of the model-size arms |
| `run_phase3_train.slurm`, `run_phase3_geneval.slurm` | the training and the generation-plus-evaluation jobs of the v1.1 retrain |
| `trained_model/best.pt` | the deployed checkpoint: Phase B of the 9.96 M model, the one that sampled the harvest |
| `README_model.md` | the folder's own README |
| `results/eval_a_base.md`, `results/eval_b_base.md` | the evaluation reports of 100,000 samples each, of the model after Phase A (training on the broad corpus) and after Phase B (fine-tuning), as `evaluate.py` wrote them (Table 1 of the paper) |
| `results/eval_b_25m.md` | the same for the 25 M model after Phase B, which recovers six of the seven held-out phases (Supplementary Note S1) |
| `results/slurm-20427306.out`, `results/slurm-20427307.out` | the training logs of the deployed 9.96 M model and of the 25 M model, with the validation losses of Phase A and Phase B (1.988 and 0.891; 1.991 and 0.885) |

```bash
python train.py --selftest                      # must print ALL PASS
sbatch run_phase3_train.slurm baseline          # Phase A then Phase B, the deployed 9.96 M model
```

The deployed checkpoint is `trained_model/best.pt` (the run's
`ckpt_phase_b_v11_base/best.pt`, validation loss 0.8913, 40 MB);
`python generate.py --ckpt trained_model/best.pt` samples it.

## `harvest/`: the compositions of the batch

| file | role |
|---|---|
| `run_harvest40.slurm` | 500,000 kept samples of the deployed model with the prefix Ce, the element set Ce, Co, Fe, Cu, temperature 0.8, seed 0, at most 40 atoms; it names the checkpoint `ckpt_phase_b_v11_base/best.pt`, which is `../model/trained_model/best.pt` here, and it runs `generate.py` by name, so it ran in a folder that held the files of `model/` too |
| `directions_map_v2.py` | the directions map: the family of each composition (the eight structure families of the paper), whether it is unlisted (absent from both corpora; the column `novel`), the dilute filter on off-family compositions |
| `directions_ce_focus40.csv` | the map of the harvest, the basis of the batch |
| `count_harvest_2026-11-29.py` | the first two steps from the harvest to the map: the 500,000 kept samples reduce to 5,681 distinct compositions, and 579 of them are dilute (85% or more of the atoms on one element, and outside every family), which leaves the 5,102 of the map; it uses the rules of `directions_map_v2.py` and checks the kept rows against the map |
| `harvest_compositions_2026-11-29.csv` | its output: the 5,681 compositions with their sample counts and families, each marked dilute or kept |
| `build_stage2_batch2.py` | selects the compositions for structure generation: every unlisted family composition with Co or Fe, and every unlisted off-family composition with Co or Fe and at most 20 at.% Ce. Its constant `V`, the folder of the map, is a placeholder: set it to this folder |
| `stage2_batch2.csv` | the 2,772 compositions sent to structure generation |

```bash
sbatch run_harvest40.slurm          # from a folder that also holds the files of model/ and the checkpoint
python directions_map_v2.py --generated gen_ce_focus40_500k.csv \
    --comp_broad <out_v11>/comp_broad.csv --magnet_nnk <out_v11>/magnet_nnk.csv \
    --out_prefix directions_ce_focus40
python count_harvest_2026-11-29.py gen_ce_focus40_500k.csv <out csv> --map directions_ce_focus40.csv   # a new file; it comes out byte for byte as harvest_compositions_2026-11-29.csv
python build_stage2_batch2.py       # after setting its constant V
```

`dataset/README_dataset_pipeline.md` and `model/README_model.md` are the working
READMEs of the two folders, kept as records. They use the names of the code
(Comp-Broad, Magnet-NNk, Phase A and Phase B, pretraining, holdouts), and their section
numbers are those of an internal design note. The programs of the two folders
cite that note as the V1 spec, and `model/phase3_compare.py` cites the plan of
the model-size comparison, another internal note. "Paper 3" in
`model/README_model.md` is Fu et al., Material Transformers (2023), the
method of the composition model. Where the two working READMEs differ from this
README or from the paper, the paper is right: its corpora are the v1.1 build,
a NEMAD record with only a Curie temperature counts as ferromagnetic, and the
two training phases together took about 15 minutes.
