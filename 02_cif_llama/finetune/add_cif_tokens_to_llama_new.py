"""
1. Load the tokenizer from Meta-Llama-3-8B.
2. Filter out CIF-specific keywords already present in the tokenizer’s vocabulary.
3. Add only the new tokens.
4. Save the updated tokenizer to a new directory for fine-tuning.
"""

import os
import periodictable
from pathlib import Path
from transformers import AutoTokenizer



# Step 1: Define CIF-specific keywords
# These keywords will not be broken during tokenizing process

# Step 1.1: Get the space group names
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(THIS_DIR, "spacegroups.txt"), "rt") as f:
    SPACE_GROUPS = [sg.strip() for sg in f.readlines()]

# Step 1.2: Get the elements symbols
ATOMS = [element.symbol for element in periodictable.elements]

KEYWORDS = [
    "_cell_length_b",
    "_atom_site_occupancy",
    "_atom_site_attached_hydrogens",
    "_cell_length_a",
    "_cell_angle_beta",
    "_symmetry_equiv_pos_as_xyz",
    "_cell_angle_gamma",
    "_atom_site_fract_x",
    "_symmetry_space_group_name_H-M",
    "_symmetry_Int_Tables_number",
    "_chemical_formula_structural",
    "_chemical_name_systematic",
    "_atom_site_fract_y",
    "_atom_site_symmetry_multiplicity",
    "_chemical_formula_sum",
    "_atom_site_label",
    "_atom_site_type_symbol",
    "_cell_length_c",
    "_atom_site_B_iso_or_equiv",
    "_symmetry_equiv_pos_site_id",
    "_cell_volume",
    "_atom_site_fract_z",
    "_cell_angle_alpha",
    "_cell_formula_units_Z",
    "loop_",
    "data_"
]

EXTENDED_KEYWORDS = [
    "_atom_type_symbol",
    "_atom_type_electronegativity",  # does not exist in CIF spec
    "_atom_type_radius",  # does not exist in CIF spec
    "_atom_type_ionic_radius",  # does not exist in CIF spec
    "_atom_type_oxidation_number",
]

SPECIAL_TOKENS = [
    "<|end_of_cif|>"
]

# normal_tokens and special_tokens behave differently in LLM
normal_tokens = SPACE_GROUPS + ATOMS + KEYWORDS + EXTENDED_KEYWORDS
special_tokens = SPECIAL_TOKENS



##################################################################

# Step 2.1: Load LLAMA-3 tokenizer

base_model_dir = Path("./Meta-Llama-3-8B")
new_tokenizer_dir = Path("./Meta-Llama-3-8B-cif-tokenizer")
tokenizer = AutoTokenizer.from_pretrained(
    base_model_dir,
    use_fast=True,          # LLaMA-3 uses a fast tokenizer
)

# Step 2.2: Filter out keywords that are already in the LLAMA-3 vocabulary

normal_tokens = [t for t in normal_tokens if t not in tokenizer.get_vocab()]
special_tokens = [t for t in special_tokens if t not in tokenizer.get_vocab()]


print(normal_tokens)

print(f"Normal tokens to add: {len(normal_tokens)}")
print(f"Normal tokens to add: {len(set(normal_tokens))}")
print(f"Special tokens to add: {len(special_tokens)}")

# Step 2.3 Add normal tokens
if normal_tokens:
    num_added = tokenizer.add_tokens(normal_tokens)
    print(f"Added {num_added} normal tokens")

# Step 2.4 Add special tokens
special_tokens_dict = {}
if special_tokens:
    special_tokens_dict["additional_special_tokens"] = special_tokens

if special_tokens_dict:
    num_special_added = tokenizer.add_special_tokens(special_tokens_dict)
    print(f"Added {num_special_added} special tokens")

# Step 2.5 Save extended tokenizer
new_tokenizer_dir.mkdir(parents=True, exist_ok=True)
tokenizer.save_pretrained(new_tokenizer_dir)
print(f"Extended tokenizer saved to {new_tokenizer_dir}")


































































