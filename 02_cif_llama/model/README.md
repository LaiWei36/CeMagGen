# `model/`: the released CIF-LLaMA adapter

Built with Meta Llama 3. The CIF-LLaMA that generated every structure of the paper is released as
`Llama-3-8B-CIF-LLaMA`, an adapter to Meta-Llama-3-8B, under the Meta Llama 3 Community License (`LICENSE`,
`USE_POLICY.md`, `NOTICE`). The adapter is what the deployed fine-tuning run saved: LoRA matrices of rank 16 (alpha 32)
on the seven projections of every layer, 545 trained rows of the embedding (the 289 added CIF tokens and the 256
special tokens of Llama 3) and the trained output head. Its weights are 4.4 GB, more than GitHub takes in one file, so
they are attached to the repository's release `cif-llama-adapter-v1` in three parts of 1.46 GB. The two programs of
this folder (`get_cif_llama.py`, `make_release_parts.py`), its three tables and `release_steps.md` are under the MIT
License of the repository (the top-level `LICENSE`).

| file | role |
|---|---|
| `adapter/` | the adapter's configuration (`adapter_config.json`) and the extended tokenizer of 128,545 tokens (the same files as the deployed merge's) |
| `cif_llama_adapter_parts.tsv` | the three parts and the joined `adapter_model.safetensors`, with their sizes and SHA-256 |
| `cif_llama_merged_tensors.tsv` | the 291 tensors of the deployed merge, each with its SHA-256 and its float64 sum and sum of squares |
| `cif_llama_weights_manifest.tsv` | the eleven files of the deployed merge, with their sizes, MD5 and SHA-256 |
| `get_cif_llama.py` | downloads and checks the parts, joins them, merges the adapter into Meta-Llama-3-8B, checks every tensor, saves the merged model |
| `make_release_parts.py`, `release_steps.md` | how the parts were made and released, for the maintainer |
| `NOTICE` | the attribution notice that the Llama 3 license asks for |
| `LICENSE`, `USE_POLICY.md` | the Meta Llama 3 Community License and its Acceptable Use Policy, Meta's copies from `github.com/meta-llama/llama3` |

## Rebuilding the model

Get Meta-Llama-3-8B from Meta, or from Hugging Face (`meta-llama/Meta-Llama-3-8B`) after accepting Meta's license.
Then:

```bash
pip install torch transformers==4.57.1 peft==0.17.1
python get_cif_llama.py --base ./Meta-Llama-3-8B --out ./llama3-8b-cif-merged
```

The script downloads the three parts (4.4 GB) from the release `cif-llama-adapter-v1` of this repository,
`https://github.com/LaiWei36/CeMagGen`, checks them, and joins them into
`adapter_model.safetensors` in `<work>/adapter/`, beside copies of the files of `adapter/` (`<work>` is the folder given by `--work`, by default `./cif_llama_work`). It merges as `../finetune/merge_llama_3_8B_with_lora_new.py`
does: the base in bfloat16, its embeddings resized to the 128,545 tokens, PEFT's `merge_and_unload`. It then checks the
291 tensors of the result against the deployed merge. The 67 tensors that the merge copies (the norms, the embedding,
the output head) must match bit for bit. The 224 projection matrices into which the LoRA updates are added may differ
by one bfloat16 rounding step in a few elements on other hardware; they pass when their sum of squares agrees to a
relative 1e-6. The merge needs about 17 GB of GPU memory (or about 35 GB of memory with `--device cpu`) and 25 GB of
disk. The saved folder is what `../generate/inference_merged_model.py` and `../generate/generate_structures.py` load as
the merged model.

## The check of the release

On 2026-11-03 the merge ran once on NCSA Delta, on one NVIDIA A100 (40 GB) with torch 2.8.0, transformers 4.57.1 and
peft 0.17.1, from the released adapter and Meta-Llama-3-8B (its four shards at the sizes Hugging Face lists). All 291
tensors of the result equal the deployed merge bit for bit, 8,032,628,736 values in all. These versions give the exact
model. With others, the 67 copied tensors must still match exactly, and the check accepts rounding-level differences in
the 224 merged ones.
