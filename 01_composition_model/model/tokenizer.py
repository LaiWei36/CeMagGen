"""
Element-level tokenizer for composition sequences (V1 design spec, section 3).

Sequences are electronegativity-ascending expanded element lists, exactly as
produced by the dataset pipeline's `en_sequence` column:
    "Ce Co Co Co Co Co"  <->  CeCo5

The vocabulary is FIXED (118 element symbols + 4 specials) so checkpoints are
portable across datasets. Unknown tokens map to <unk> (never generated).
"""
from math import gcd

ELEMENTS = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
]

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"


class CompositionTokenizer:
    def __init__(self):
        self.vocab = [PAD, BOS, EOS, UNK] + ELEMENTS
        self.stoi = {s: i for i, s in enumerate(self.vocab)}
        self.itos = {i: s for i, s in enumerate(self.vocab)}
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = 0, 1, 2, 3
        self.vocab_size = len(self.vocab)          # 122
        self.first_element_id = 4

    # ------------------------------------------------------------ encoding
    def encode(self, seq_str, add_bos=True, add_eos=True):
        ids = [self.bos_id] if add_bos else []
        for tok in str(seq_str).split():
            ids.append(self.stoi.get(tok, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def element_ids(self, symbols):
        """Token ids for a list/set of element symbols (for whitelist masks)."""
        out = []
        for s in symbols:
            s = s.strip()
            if s and s in self.stoi and self.stoi[s] >= self.first_element_id:
                out.append(self.stoi[s])
        return out

    # ------------------------------------------------------------ decoding
    def decode_symbols(self, ids):
        """Ids -> element symbols, stopping at EOS; specials skipped.
        Returns (symbols, ended_with_eos)."""
        syms, ended = [], False
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                ended = True
                break
            if i >= self.first_element_id:
                syms.append(self.itos[i])
        return syms, ended

    @staticmethod
    def to_counts(symbols):
        """Symbols -> ordered {element: count} (order of first appearance)."""
        counts = {}
        for s in symbols:
            counts[s] = counts.get(s, 0) + 1
        return counts

    @staticmethod
    def to_formula(counts):
        return "".join(f"{el}{n if n > 1 else ''}" for el, n in counts.items())

    @staticmethod
    def reduced_key(counts):
        """Order-independent canonical key with gcd-reduced counts."""
        if not counts:
            return ()
        g = 0
        for v in counts.values():
            g = gcd(g, v)
        g = max(g, 1)
        return tuple(sorted((el, n // g) for el, n in counts.items()))
