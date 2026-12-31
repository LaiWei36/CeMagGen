# CeMagGen: generative language models for magnetic materials

This repository contains the code, trained models and result tables for the paper:

**A generative language-model route from compositions to DFT-tested magnetic candidates in the Ce-Co-Fe-Cu system**  
*Yong Wei, Hanning Chen, Tej Lamichhane, Lai Wei, Hongyu Yan and Xiuping Tao*

[arXiv:2612.48995](https://arxiv.org/abs/2612.48995)

## Table of Contents
- [Introduction](#introduction)
- [How it works](#how-it-works)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Pretrained models](#pretrained-models)
- [Datasets](#datasets)
- [Repository structure](#repository-structure)
- [Citation](#citation)
- [License](#license)
- [Acknowledgement](#acknowledgement)

## Introduction

Strong permanent magnets need rare earths, and the supply of rare earths is a concern. Cerium is the most abundant rare earth and is mined in surplus, so magnetic compounds of cerium with cobalt and iron are attractive. The open question is **which compositions of Ce, Co, Fe and Cu carry a net magnetic moment, and in which crystal structures**.

This is hard to answer. There are thousands of possible compositions, and each one can form many different structures. Most computational searches start from structures that are already known. CeMagGen generates new ones instead:

- **A composition model**, a small language model trained from scratch, proposes new chemical formulas.
- **CIF-LLaMA**, a fine-tuned Llama 3 (8B), writes a full crystal structure (a CIF file) for each formula. It needs only the number of atoms of each element in the cell.

Existing tools then check whether each structure is likely to be stable and magnetic, and the best ones are tested with density functional theory (DFT).

## How it works

<img src="docs/overview.png" width="620" alt="Overview of the five stages: composition model, CIF-LLaMA, MACE-MPA-0, SD-ChemGNN and DFT">

1. **Composition model.** It learns from 401,582 compositions in public databases and is then fine-tuned on 24,112 magnetic ones. 2,772 of the compositions it proposed were selected.
2. **CIF-LLaMA.** It wrote 2,341,800 CIFs for these compositions, and 167,823 of them passed all validity checks.
3. **Stability.** The machine-learning potential MACE-MPA-0 relaxes every valid structure. 25,740 structures lie within 0.10 eV/atom of the convex hull, which means that they are stable or close to it.
4. **Magnetism.** [SD-ChemGNN and MagSieve](https://github.com/LaiWei36/Sdchemgnn) rank the distinct structures by their net magnetic moment. The 371 ranked at or above CeFe2, a known ferromagnet, form the shortlist.
5. **DFT.** All 371 structures are tested with spin-polarized DFT.

## Results

- The composition model recovered **all 7 known Ce-Co and Ce-Fe phases** that were held out of its training.
- CIF-LLaMA wrote a valid CIF for **94.5%** of 35,000 test prompts.
- DFT agreed with the machine-learning potential to **0.011 eV/atom** on average.
- **90%** of the 371 shortlisted structures reach the DFT moment of CeFe2.

**13 compositions that were not in the training data stand out.** They came back consistently from CIF-LLaMA, lie within 0.04 eV/atom of the hull and are at least as magnetic as CeFe2:

| Composition | Space group | Energy above hull (eV/atom) | Moment (μB/atom) |
|---|---|---|---|
| Ce2FeCo16 * | R3m | -0.011 | 1.27 |
| Ce2Fe2Co15 * | R-3m | -0.008 | 1.31 |
| Ce2Fe3Co14 * | R-3m | 0.012 | 1.33 |
| CeCo13 | Fm-3c | 0.013 | 1.36 |
| CeCo12 | I4/mmm | 0.014 | 1.37 |
| Ce3Fe8Co | R-3m | 0.018 | 1.22 |
| Ce2Fe7 | P6_3/mmc | 0.019 | 1.42 |
| Ce2Fe5Co12 * | P6_3/mmc | 0.024 | 1.46 |
| Ce2Co15Cu2 | P6_3/mmc | 0.027 | 1.07 |
| CeFe2Co10 | Immm | 0.028 | 1.51 |
| CeFe10Co2 | Immm | 0.034 | 1.88 |
| Ce3Fe7Co2 | R-3m | 0.035 | 1.13 |
| Ce2Fe14Co3 * | R-3m | 0.035 | 1.88 |

Values are from the full DFT optimization, against the Materials Project hull. A negative value means more stable than the known phases. The five marked with * lie inside a solid solution that has been made in experiments. The other eight have no known phase and are proposed for synthesis.

<img src="docs/candidates.png" width="620" alt="Six candidate structures: CeFe10Co2, Ce2Fe14Co3, Ce2FeCo16, CeCo13, Ce2Fe7 and CeFe9Co2">

Six candidate structures after DFT. Coordinates of all the DFT structures are in [Supplementary_Data_1.txt](05_dft_set/results/Supplementary_Data_1.txt).

## Installation

```bash
git clone https://github.com/LaiWei36/CeMagGen.git
cd CeMagGen
conda create -n cemaggen python=3.11 -y
conda activate cemaggen
pip install torch numpy                                            # composition model
pip install transformers==4.57.1 peft==0.17.1 accelerate pymatgen  # CIF-LLaMA
```

The composition model runs on a CPU. CIF-LLaMA needs a GPU with about 17 GB of memory. The relaxation and the magnetism screen use their own environments, described in [`environment/`](environment).

## Usage

### 1. Generate compositions

```bash
cd 01_composition_model/model
python generate.py --ckpt trained_model/best.pt --n 200 --prefix Ce --elements Ce,Co,Fe,Cu --out new_compositions.csv
```

`--elements` sets the allowed elements, `--prefix` the first element and `--n` the number of samples. This takes less than a minute on a laptop.

### 2. Get CIF-LLaMA

First get [Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) (you need to accept Meta's license). Then, from the top folder of the repository:

```bash
cd 02_cif_llama/model
python get_cif_llama.py --base ./Meta-Llama-3-8B --out ./llama3-8b-cif-merged
```

This downloads our adapter (4.4 GB), merges it into Llama 3 and checks the result.

### 3. Generate crystal structures

In Python, from the folder `02_cif_llama/generate`:

```python
from inference_merged_model import generate_cif_batch, write_cif_files

samples = generate_cif_batch("../model/llama3-8b-cif-merged", composition="Ce2Co17", n_samples=4)
write_cif_files("generated", "Ce2Co17", samples)
```

The composition is that of the whole cell, so `Ce2Co17` and `Ce6Co51` ask for cells of different sizes.

### 4. Run the full study

The relaxation, the magnetism screen and the DFT comparison are described in the README of each folder, and the run order is in the [detailed notes](docs/details.md#run-order).

## Pretrained models

| Model | Size | Where |
|---|---|---|
| Composition model (9.96 M parameters) | 40 MB | [`best.pt`](01_composition_model/model/trained_model) |
| CIF-LLaMA adapter for Meta-Llama-3-8B | 4.4 GB | [release page](https://github.com/LaiWei36/CeMagGen/releases/tag/cif-llama-adapter-v1) |

## Datasets

| Data | Size | Used for |
|---|---|---|
| Broad corpus | 401,582 compositions | training the composition model |
| Magnetic corpus | 24,112 compositions | fine-tuning the composition model |
| CrystaLLM corpus | 1.8 million CIFs | fine-tuning CIF-LLaMA |

The first two are built from public databases with the code in [`01_composition_model/dataset`](01_composition_model/dataset). The third comes from [CrystaLLM](https://github.com/lantunes/CrystaLLM).

## Repository structure

| Folder | What it does | Main result |
|---|---|---|
| [`01_composition_model`](01_composition_model) | proposes compositions | [2,772 selected compositions](01_composition_model/harvest/stage2_batch2.csv) |
| [`02_cif_llama`](02_cif_llama) | fine-tunes CIF-LLaMA, writes and checks structures | [validity by cell](02_cif_llama/read_validate/results/batch2_cells.csv) |
| [`03_relaxation`](03_relaxation) | relaxes structures and computes stability | [energies of 167,823 structures](03_relaxation/results) |
| [`04_magnetism_screen`](04_magnetism_screen) | ranks structures by magnetic moment | [shortlist](04_magnetism_screen/results/shortlist_CeFe2_2026-10-22.csv) |
| [`05_dft_set`](05_dft_set) | prepares and compares the DFT calculations | [DFT results](05_dft_set/results/compare_shortlist_dft_2026-10-29.csv) |
| [`06_analysis`](06_analysis) | makes the tables of the paper | [tables](06_analysis/results) |
| [`docs`](docs) | figures and [detailed notes](docs/details.md) | |

## Citation

If you use this code or data, please cite:

```bibtex
@article{wei2026cemaggen,
  title   = {A generative language-model route from compositions to {DFT}-tested magnetic candidates in the {Ce-Co-Fe-Cu} system},
  author  = {Wei, Yong and Chen, Hanning and Lamichhane, Tej and Wei, Lai and Yan, Hongyu and Tao, Xiuping},
  journal = {arXiv preprint arXiv:2612.48995},
  year    = {2026}
}
```

## License

The code is under the [MIT License](LICENSE). CIF-LLaMA is **Built with Meta Llama 3** and is under the [Meta Llama 3 Community License](02_cif_llama/model/LICENSE). Parts taken from CrystaLLM and the Materials Project keep their own licenses, listed in the [detailed notes](docs/details.md#license).

## Acknowledgement

We use code and data from [CrystaLLM](https://github.com/lantunes/CrystaLLM), [Meta Llama 3](https://github.com/meta-llama/llama3), [MACE](https://github.com/ACEsuit/mace) and the [Materials Project](https://materialsproject.org). This work used NCSA Delta GPU through ACCESS allocation CIS261272, supported by the U.S. National Science Foundation, and computing resources of the Texas Advanced Computing Center at the University of Texas at Austin.
