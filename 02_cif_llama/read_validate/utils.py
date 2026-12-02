"""utils.py -- the five CIF functions that cif2jsonl.py needs: it imports three, and one of them, postprocess, calls
the other two.

The functions below are copied byte for byte from the project's utils.py (md5 9fe92ec9bbaf2041471a5a80a08f049c), the
module that cif2jsonl.py imported in the paper's runs, with that module's import lines for them. It also holds the helpers
of a graph-network formation-energy model that the paper does not use; they and their imports (torch, matplotlib, scipy and
the model's own module) are left out, so cif2jsonl.py needs only pymatgen. The functions are CrystaLLM's (Antunes, Butler
and Grau-Crespo, Nature Communications 2024; MIT License): replace_symmetry_operators, extract_space_group_symbol and
remove_atom_props_block from crystallm/_utils.py, is_sensible from crystallm/_metrics.py and postprocess from
bin/postprocess.py. replace_symmetry_operators carries the project's two fixes, marked FIX in its comments.
"""

import re
from pymatgen.symmetry.groups import SpaceGroup
from pymatgen.core.operations import SymmOp
from pymatgen.io.cif import CifBlock


def replace_symmetry_operators(cif_str, space_group_symbol):
    space_group = SpaceGroup(space_group_symbol)
    symmetry_ops = space_group.symmetry_ops

    loops = []
    data = {}
    symmops = []
    for op in symmetry_ops:
        v = op.translation_vector
        symmops.append(SymmOp.from_rotation_and_translation(op.rotation_matrix, v))

    # FIX: pymatgen renamed as_xyz_string() -> as_xyz_str() (old name removed in current versions)
    ops = [op.as_xyz_str() for op in symmops]
    data["_symmetry_equiv_pos_site_id"] = [f"{i}" for i in range(1, len(ops) + 1)]
    data["_symmetry_equiv_pos_as_xyz"] = ops

    loops.append(["_symmetry_equiv_pos_site_id", "_symmetry_equiv_pos_as_xyz"])

    symm_block = str(CifBlock(data, loops, "")).replace("data_\n", "")

    # ROBUSTNESS: tolerate leading whitespace / extra spaces around the identity line
    # (matches both canonical "1 'x, y, z'" and indented "  1  'x, y, z'")
    # FIX: CrystaLLM indents the loop-header tags with a leading space
    # (" _symmetry_equiv_pos_site_id"); the original pattern required the tags
    # flush-left, so it never matched and the operators were left un-expanded
    # (every declared non-P1 cell silently collapsed to the identity op).
    # [ \t]* after each newline tolerates that indentation.
    pattern = r"loop_\n[ \t]*_symmetry_equiv_pos_site_id\n[ \t]*_symmetry_equiv_pos_as_xyz\n\s*1\s+'x, y, z'"
    cif_str_updated = re.sub(pattern, symm_block, cif_str)

    return cif_str_updated


def extract_space_group_symbol(cif_str):
    match = re.search(r"_symmetry_space_group_name_H-M\s+('([^']+)'|(\S+))", cif_str)
    if match:
        return match.group(2) if match.group(2) else match.group(3)
    raise Exception(f"could not extract space group from:\n{cif_str}")


def remove_atom_props_block(cif):
    pattern = re.compile(r"(data_[^\n]*\n)loop_[\s\S]*?(_symmetry_space_group_name_H-M)", re.MULTILINE)
    new_cif = re.sub(pattern, r"\1\2", cif)
    return new_cif


def postprocess(cif: str, fname: str) -> str:
    try:
        # replace the symmetry operators with the correct operators
        space_group_symbol = extract_space_group_symbol(cif)
        if space_group_symbol is not None and space_group_symbol != "P 1":
            cif = replace_symmetry_operators(cif, space_group_symbol)

        # remove atom props
        cif = remove_atom_props_block(cif)
    except Exception as e:
        cif = "# WARNING: CrystaLLM could not post-process this file properly!\n" + cif
        print(f"error post-processing CIF file '{fname}': {e}")

    return cif


def is_sensible(cif_str, length_lo=0.5, length_hi=1000., angle_lo=10., angle_hi=170.):
    cell_length_pattern = re.compile(r"_cell_length_[abc]\s+([\d\.]+)")
    cell_angle_pattern = re.compile(r"_cell_angle_(alpha|beta|gamma)\s+([\d\.]+)")

    cell_lengths = cell_length_pattern.findall(cif_str)
    for length_str in cell_lengths:
        length = float(length_str)
        if length < length_lo or length > length_hi:
            return False

    cell_angles = cell_angle_pattern.findall(cif_str)
    for _, angle_str in cell_angles:
        angle = float(angle_str)
        if angle < angle_lo or angle > angle_hi:
            return False

    return True

