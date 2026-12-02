# Releasing the CIF-LLaMA adapter (for the maintainer)

The adapter's weights, the `adapter_model.safetensors` of the deployed fine-tuning run (4,388,924,840 bytes), are
larger than a repository file may be (100 MB) and than one release file may be (2 GiB). They are split into three
parts of 1.46 GB, which are attached to the release `cif-llama-adapter-v1`. `get_cif_llama.py` joins them again and
checks the result against `cif_llama_adapter_parts.tsv`.

1. **Meta's license files.** `LICENSE` and `USE_POLICY.md` here are Meta's copies from the root of its GitHub
   repository `meta-llama/llama3`, copied on 2026-11-03; its `LICENSE` is the agreement with the Acceptable Use
   Policy appended (the Hugging Face repository `meta-llama/Meta-Llama-3-8B` holds the same agreement and policy
   as shorter copies). The Meta Llama 3 Community License asks for four things when a derivative is
   shared: a copy of the license with it; "Built with Meta Llama 3" shown in its documentation (`README.md` here and
   the top-level README); the attribution notice in a file named NOTICE (`NOTICE` here, its sentence as section
   1.b.iii of the license gives it); and a model name that begins with "Llama 3" (`Llama-3-8B-CIF-LLaMA`).
2. **The parts.** They were made on 2026-11-03 with `make_release_parts.py` and are listed in
   `cif_llama_adapter_parts.tsv`. They are not in the repository: the maintainer holds them. Check them before
   the upload, from this folder:

   ```bash
   python make_release_parts.py --check <folder holding the parts>
   ```

   To make them again from the adapter file: `python make_release_parts.py <adapter_model.safetensors> <new folder>`.
3. **The release.** Push the repository. Save the notes below ("Notes for the release page") as a text file
   outside the repository's folder, and create the release from the repository's folder with the GitHub CLI:

   ```bash
   gh release create cif-llama-adapter-v1 <parts>/cif_llama_adapter_model.safetensors.part1of3 <parts>/cif_llama_adapter_model.safetensors.part2of3 <parts>/cif_llama_adapter_model.safetensors.part3of3 02_cif_llama/model/LICENSE 02_cif_llama/model/NOTICE --title "Llama-3-8B-CIF-LLaMA adapter" --notes-file <path of the notes file>
   ```

   Or, on the repository's page: Releases, Draft a new release, the tag `cif-llama-adapter-v1`, attach the five files,
   publish, with the notes below as the release's description.
4. **The release address.** `RELEASE_URL` of `get_cif_llama.py` is set to this repository, `LaiWei36/CeMagGen`.
   Change it if the repository moves.
5. **The test.** Once the repository is public, on a machine with a GPU and Meta-Llama-3-8B, from a new, empty
   folder outside the repository:

   ```bash
   python <repository>/02_cif_llama/model/get_cif_llama.py --base <Meta-Llama-3-8B folder> --out <new folder>
   ```

   It downloads the parts from the release without a login, so it fails while the repository is private;
   `--parts <folder>` takes parts that are already at hand. In a folder where an earlier run left
   `cif_llama_work`, it finds the parts or the joined file there and downloads nothing. It should report the
   291 tensors as matching.

## Notes for the release page

Llama-3-8B-CIF-LLaMA is the adapter of CIF-LLaMA: Meta-Llama-3-8B fine-tuned on the CrystaLLM CIF corpus to write a
crystal structure for a prompted cell composition, the model that generated the structures of the paper. The three
files join into PEFT's `adapter_model.safetensors`. In the repository, `02_cif_llama/model/get_cif_llama.py` downloads
and checks them, merges the adapter into Meta-Llama-3-8B and checks the merged model against the deployed one, tensor
by tensor. Built with Meta Llama 3, under the Meta Llama 3 Community License (`LICENSE`, `NOTICE`).
