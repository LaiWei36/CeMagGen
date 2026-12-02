"""
A prompt in this context refers to the partial contents of a (pre-processed) CIF file. 
Typically, the prompt contains the cell composition, which is a formula specifying the total count of 
each type in the unit cell. 
For example, Na2Cl2 is a cell composition. 
NOTE: The elements of the cell composition must be sorted by electronegativity. 

If the prompt has with both the structure’s cell composition and space group,
then The prompt includes the first several lines of the pre-processed CIF file, 
up to the line containing the specification of the space group.

Usage:
python make_prompt_file.py Na2Cl2 my_prompt.txt

OR

python make_prompt_file.py Na2Cl2 my_sg_prompt.txt --spacegroup P4/nmm

"""


import math
import argparse
import re

from pymatgen.core import Composition
from pymatgen.io.cif import CifBlock

def get_prompt(comp, sg=None, add_literal_backslash_n=True, ):
    # NOTE: we have to use comp.formula, so that the elements are sorted by electronegativity,
    #  which is what the model saw in training; comp.formula looks something like 'Zn1 Cu1 Te1 Se1',
    #  so we have to strip the spaces
    comp_str = comp.formula.replace(" ", "")
    if sg is not None:
        # construct an input string with the space group
        block = get_atomic_props_block_for_formula(comp_str)
        cif_str = f"data_{comp_str}\n{block}\n_symmetry_space_group_name_H-M {sg}\n"
        # strip out any leading or trailing spaces from the prompt
        cif_str = re.sub(r"^[ \t]+|[ \t]+$", "", cif_str, flags=re.MULTILINE)

        if add_literal_backslash_n:
            cif_str = cif_str.replace("\n", "\\n")
        return cif_str
    else:
        cif_str = f"data_{comp_str}\n"
        if add_literal_backslash_n:
            cif_str = cif_str.replace("\n", "\\n")
        #return f"data_{comp_str}\n"
        return cif_str

def get_atomic_props_block_for_formula(formula, oxi=False):
    comp = Composition(formula)
    return get_atomic_props_block(comp, oxi)


def get_atomic_props_block(composition, oxi=False):
    noble_vdw_radii = {
        "He": 1.40,
        "Ne": 1.54,
        "Ar": 1.88,
        "Kr": 2.02,
        "Xe": 2.16,
        "Rn": 2.20,
    }

    allen_electronegativity = {
        "He": 4.16,
        "Ne": 4.79,
        "Ar": 3.24,
    }

    def _format(val):
        return f"{float(val): .4f}"

    def _format_X(elem):
        if math.isnan(elem.X) and str(elem) in allen_electronegativity:
            return allen_electronegativity[str(elem)]
        return _format(elem.X)

    def _format_radius(elem):
        if elem.atomic_radius is None and str(elem) in noble_vdw_radii:
            return noble_vdw_radii[str(elem)]
        return _format(elem.atomic_radius)

    props = {str(el): (_format_X(el), _format_radius(el), _format(el.average_ionic_radius))
             for el in sorted(composition.elements)}

    data = {}
    data["_atom_type_symbol"] = list(props)
    data["_atom_type_electronegativity"] = [v[0] for v in props.values()]
    data["_atom_type_radius"] = [v[1] for v in props.values()]
    # use the average ionic radius
    data["_atom_type_ionic_radius"] = [v[2] for v in props.values()]

    loop_vals = [
        "_atom_type_symbol",
        "_atom_type_electronegativity",
        "_atom_type_radius",
        "_atom_type_ionic_radius"
    ]

    if oxi:
        symbol_to_oxinum = {str(el): (float(el.oxi_state), _format(el.ionic_radius)) for el in sorted(composition.elements)}
        data["_atom_type_oxidation_number"] = [v[0] for v in symbol_to_oxinum.values()]
        # if we know the oxidation state of the element, use the ionic radius for the given oxidation state
        data["_atom_type_ionic_radius"] = [v[1] for v in symbol_to_oxinum.values()]
        loop_vals.append("_atom_type_oxidation_number")

    loops = [loop_vals]

    return str(CifBlock(data, loops, "")).replace("data_\n", "")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Construct a prompt file from the given composition.")
    parser.add_argument("composition", type=str,
                        help="The desired cell composition. There must be no spaces between elements. "
                             "Note that the cell composition contains the total count of each type in the unit cell."
                             "For example, Na2Cl2 is a cell composition specifying a total of 4 atoms in the "
                             "unit cell.")
    parser.add_argument("prompt_fname", type=str,
                        help="The path to the text file where the prompt will be stored.")
    parser.add_argument("--spacegroup", required=False, type=str,
                        help="The desired space group symbol. e.g. Fd-3m, P4_2/n, etc.")

    args = parser.parse_args()
    composition = args.composition
    prompt_fname = args.prompt_fname
    sg = args.spacegroup

    comp = Composition(composition)
    prompt = get_prompt(comp, sg)

    print('prompt = ')
    print( prompt)

    print(f"writing prompt to {prompt_fname} ...")
    with open(prompt_fname, "wt") as f:
        f.write(prompt)



