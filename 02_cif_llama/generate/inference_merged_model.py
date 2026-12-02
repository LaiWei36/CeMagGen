import os
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from make_prompt_file import get_prompt
from pymatgen.core import Composition
import torch



# The following is for batch inference
# The model and tokenizer are loaded once
# --- add near top (after imports / constants) ---
_MODEL_CACHE: dict[str, tuple] = {}  # model_dir -> (tokenizer, model, end_of_cif_id, eos_id, pad_id)



def _load_once(model_dir: str):
    if model_dir in _MODEL_CACHE:
        return _MODEL_CACHE[model_dir]

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)

    # IMPORTANT: decoder-only + batching => left padding
    tokenizer.padding_side = "left"

    # ensure pad_token exists (common for LLaMA tokenizers)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else None,
        device_map="auto" if torch.cuda.is_available() else None,
    ).eval()

    end_of_cif_id = tokenizer.convert_tokens_to_ids(END_OF_CIF)
    if end_of_cif_id is None or end_of_cif_id < 0:
        raise ValueError(f"Tokenizer does not contain {END_OF_CIF}. Check your tokenizer merge.")

    eos_id = tokenizer.eos_token_id

    # IMPORTANT for batched padding: LLaMA tokenizers often have no pad_token set.
    # Set it to eos so tokenizer(..., padding=True) works.
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    _MODEL_CACHE[model_dir] = (tokenizer, model, end_of_cif_id, eos_id, pad_id)
    return _MODEL_CACHE[model_dir]


@torch.inference_mode()
def generate_cif_batch(
    model_dir: str,
    composition: str | None = None,
    space_group: str | None = None,
    prompts: list[str] | None = None,
    n_samples: int = 4,
    max_new_tokens: int = 2048,
    do_sample: bool = True,
    temperature: float = 0.8,
    top_p: float = 0.95,
    top_k: int = 50,
    repetition_penalty: float = 1.05,
    seed: int = 0,
    verbose: bool = False,
):
    """
    If prompts is None:
        - build a single prompt from (composition, space_group)
        - return: list[str]  (length = n_samples)

    If prompts is provided (len = B):
        - run one batched generate() call
        - return: list[list[str]]  (outer length = B, each inner length = n_samples)
    """
    if prompts is None:
        if composition is None:
            raise ValueError("Either prompts must be provided, or composition must be provided.")
        comp_obj = Composition(composition)
        prompt_list = [get_prompt(comp=comp_obj, sg=space_group)]
        return_grouped = False
    else:
        if len(prompts) == 0:
            return []
        prompt_list = prompts
        return_grouped = True

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer, model, end_of_cif_id, eos_id, pad_id = _load_once(model_dir)

    if verbose:
        print("BATCH size:", len(prompt_list))
        print("PROMPT[0] repr:", repr(prompt_list[0]))

    # Batched tokenization with padding
    inputs = tokenizer(
        prompt_list,
        return_tensors="pt",
        add_special_tokens=True,
        padding=True,          # <-- key for batching
        truncation=False,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Block <|end_of_text|> so we stop only at <|end_of_cif|>
    bad_words = None
    if eos_id is not None and eos_id != end_of_cif_id:
        bad_words = [[eos_id]]

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        num_return_sequences=n_samples,
        eos_token_id=end_of_cif_id,
        pad_token_id=pad_id,
        bad_words_ids=bad_words,
    )

    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)

    # Group back into (batch_size, n_samples)
    B = len(prompt_list)
    grouped: list[list[str]] = [[] for _ in range(B)]
    for j, s in enumerate(decoded):
        s = truncate_at_end_of_cif(s)
        s = s.replace("<|begin_of_text|>", "")
        i = j // n_samples  # HF orders as: prompt0's samples, then prompt1's samples, ...
        if 0 <= i < B:
            grouped[i].append(s)

    return grouped if return_grouped else grouped[0]



END_OF_CIF = "<|end_of_cif|>"


def truncate_at_end_of_cif(text: str) -> str:
    idx = text.find(END_OF_CIF)
    if idx == -1:
        return text
    # Return the text with the first END_OF_CIF
    return text[: idx + len(END_OF_CIF)]

# Everything inside generate_cif function is inference-only: 
# don’t track gradients, and optimize execution/memory accordingly.
@torch.inference_mode()
def generate_cif(
    model_dir: str,
    composition: str,
    space_group: str | None = None,
    n_samples: int = 4,
    max_new_tokens: int = 2048,
    do_sample: bool = True,
    temperature: float = 0.8,
    top_p: float = 0.95,
    top_k: int = 50,
    repetition_penalty: float = 1.05,
    seed: int = 0,
):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Set use_fast=False to be safer just in case there are inconsistancy in the previous steps.
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)

    # model_dir: it contains the merged LLAMA + LoRA model.
    # If GPU is available, set torch_dtype=torch.bfloat16
    # If no GPU, torch_dtype=None (i.e. use the dtype when the model was saved)
    # device_map="auto": 
    # Hugging Face will place the model on GPU automatically (and can shard across multiple GPUs if needed).
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,        
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else None,
        device_map="auto" if torch.cuda.is_available() else None,
    ).eval()

    # Validate the stop token exists
    end_of_cif_id = tokenizer.convert_tokens_to_ids(END_OF_CIF)
    if end_of_cif_id is None or end_of_cif_id < 0:
        raise ValueError(f"Tokenizer does not contain {END_OF_CIF}. Check your tokenizer merge.")

    eos_id = tokenizer.eos_token_id  # usually <|end_of_text|> for LLaMA-3
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    # Build prompt and tokenize it
    #prompt = make_prompt(composition, space_group=space_group, add_literal_backslash_n=True)
    composition = Composition(composition)
    prompt = get_prompt(comp=composition, sg=space_group)

    print("PROMPT repr:", repr(prompt))

    # return_tensors="pt": HF to return PyTorch tensors, not Python lists.
    # add_special_tokens=True: ask tokenizer to include any model-required “wrapper” tokens.
    # For LLaMA-3, that often means adding a BOS token like <|begin_of_text|>.
    # The model was trained expecting that BOS token at the start (common for LLaMA-style tokenizers).
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)

    # A dictionary comprehension that moves every tensor in inputs onto the same device as the model.
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Prevent the model from ending immediately with <|end_of_text|>
    bad_words = None
    if eos_id is not None and eos_id != end_of_cif_id:
        bad_words = [[eos_id]]

    # max_new_tokens: maximum amount of text to generate after the prompt. This prevents runaway generations.
    # num_return_sequences: CIF candidates generated per composition.
    # do_sample=True: enables stochastic sampling (diverse outputs).
    # temperature: controls randomness. Higher → more diverse, but can get messy CIFs.
    # top_p (nucleus sampling): pick from the smallest set of tokens whose cumulative probability ≥ top_p.
    #     Note: In standard nucleus sampling (top-p), the nucleus is always formed from the top of the sorted list (highest probability first).
    # top_k: also restricts to top-k tokens; used together with top_p here.
    # In practice:
    #    top_p is usually the more “principled” control.
    #    top_k acts like an extra safety cap.
    # repetition_penalty: discourages repeating the same token patterns (helps reduce loops like repeating loop_ or repeating headers).
    #    1.0 = no penalty
    #    >1.0 = discourage repetition (stronger as it increases)
    #    <1.0 (rare) = encourage repetition (usually not desired)
    # eos_token_id: this is the stopping rule: generation halts when <|end_of_cif|> appears.
    # bad_words_ids: blocks default <|end_of_text|> so it won’t prematurely stop.
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        num_return_sequences=n_samples,
        eos_token_id=end_of_cif_id,      # stop ONLY at <|end_of_cif|>
        pad_token_id=pad_id,
        bad_words_ids=bad_words,         # block <|end_of_text|> from being generated
    )

    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=False)

    results = []
    for s in decoded:
        s = truncate_at_end_of_cif(s)
        # Remove leading BOS token text if it appears in decoded output
        s = s.replace("<|begin_of_text|>", "")
        results.append(s)

    return results

def write_cif_files(out_dir: str, composition: str, samples: list[str], convert_literal_newlines: bool = True):
    """
    If convert_literal_newlines=True, turns '\\n' into real newlines before saving .cif files.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for i, s in enumerate(samples):
        text = s
        if convert_literal_newlines:
            text = text.replace("\\n", "\n")
        fp = out / f"{composition}_sample{i:02d}.cif"
        fp.write_text(text, encoding="utf-8")
        print("Wrote:", fp)

"""
if __name__ == "__main__":
    model_dir = "./llama3-8b-cif-merged"
    out_dir = "./cif_out"
    composition = "Ba6Co6Si6O24" 
    space_group = "P6_3" #None #"F-43m"

    samples = generate_cif(
        model_dir=model_dir,
        composition=composition,
        space_group=space_group,
        n_samples=1000,
        max_new_tokens=4096,
        do_sample=True,
        temperature=0.9,
        top_p=0.95,
        top_k=50,
        seed=0,
    )

    # Save as proper CIF files (real newlines)
    write_cif_files(out_dir, composition, samples, convert_literal_newlines=True)
"""

if __name__ == "__main__":
    model_dir = "./llama3-8b-cif-merged"
    out_dir = "./cif_out"
    composition = "Ba6Co6Si6O24"
    #space_group = "P6_3"

    all_samples = []
    for seed in range(10):
        print(f"Generating seed {seed}/9 ...")
        samples = generate_cif(
            model_dir=model_dir,
            composition=composition,
            space_group=space_group,
            n_samples=100,
            max_new_tokens=4096,
            do_sample=True,
            temperature=0.8,
            top_p=0.90,
            top_k=50,
            repetition_penalty=1.05,
            seed=seed,
        )
        all_samples.extend(samples)
        print(f"  Got {len(samples)} samples, total so far: {len(all_samples)}")

    # Save all 1000 samples as CIF files
    write_cif_files(out_dir, composition, all_samples, convert_literal_newlines=True)
    print(f"Done. Total samples written: {len(all_samples)}")

