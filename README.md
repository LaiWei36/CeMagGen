# CeMagGen

**Finding new magnetic materials with language models.**
One model proposes compositions of Ce, Co, Fe and Cu. A second one, CIF-LLaMA, writes their crystal structures.
A machine-learning potential, a magnetism model and DFT then test them.

<img src="docs/overview.png" width="560" alt="Overview of the five stages: composition model, CIF-LLaMA, MACE-MPA-0, SD-ChemGNN and DFT">

**Result:** 2.3 million generated structures were reduced to 371 for DFT. Of these, 13 compositions that were not in the training data stand out:
5 lie inside a solid solution already known from experiment, and 8 are proposed for synthesis.

<img src="docs/candidates.png" width="560" alt="Six of the candidate structures">

## Try it

Generate new compositions (runs on a laptop):

```bash
pip install torch numpy
cd 01_composition_model/model
python generate.py --ckpt trained_model/best.pt --n 200 --prefix Ce --elements Ce,Co,Fe,Cu --out new_compositions.csv
```

Rebuild CIF-LLaMA, the structure model (needs [Meta-Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) and a GPU with about 17 GB of memory):

```bash
pip install torch transformers==4.57.1 peft==0.17.1
cd 02_cif_llama/model
python get_cif_llama.py --base ./Meta-Llama-3-8B --out ./llama3-8b-cif-merged
```

## What is where

| Folder | What it does | Main result |
|---|---|---|
| [`01_composition_model`](01_composition_model) | proposes compositions | [2,772 selected compositions](01_composition_model/harvest/stage2_batch2.csv) |
| [`02_cif_llama`](02_cif_llama) | writes crystal structures | [model weights](https://github.com/LaiWei36/CeMagGen/releases/tag/cif-llama-adapter-v1) |
| [`03_relaxation`](03_relaxation) | relaxes them and checks stability | [energies of 167,823 structures](03_relaxation/results) |
| [`04_magnetism_screen`](04_magnetism_screen) | ranks them by magnetic moment | [shortlist](04_magnetism_screen/results/shortlist_CeFe2_2026-10-22.csv) |
| [`05_dft_set`](05_dft_set) | compares them with DFT | [DFT results](05_dft_set/results/compare_shortlist_dft_2026-10-29.csv), [structures](05_dft_set/results/Supplementary_Data_1.txt) |
| [`06_analysis`](06_analysis) | makes the tables of the paper | [tables](06_analysis/results) |

To repeat the full study, see the [detailed notes](docs/details.md). Stage 4 also needs [SD-ChemGNN](https://github.com/LaiWei36/Sdchemgnn).

## License

The code is under the [MIT License](LICENSE). CIF-LLaMA is **Built with Meta Llama 3** and is under the
[Meta Llama 3 Community License](02_cif_llama/model/LICENSE). Some code and data come from CrystaLLM and the Materials Project
([details](docs/details.md#license)).
