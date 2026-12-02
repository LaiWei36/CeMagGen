# =============================================================================
# calculate_similarity.py
# =============================================================================
#
# PURPOSE:
#   For all generated CIF files in ./cif_out matching the pattern
#   <composition>_sample<N>.cif (N = any integer), this program:
#
#   1. NORMALIZES each generated CIF using the same preprocessing logic
#      from eval_cif_util_v2.py:
#        a. Replace literal "//n" or "\n" escape sequences with real newlines
#        b. Strip special LLM end tokens: <|end_of_cif|>, <|end_of_text|>, etc.
#        c. Trim any text before the first "data_" block
#        d. Remove identity-only symmetry loops (a single "x,y,z" operation)
#           so pymatgen falls back to the space-group label for symmetry
#
#   2. PARSES both the normalized generated CIFs and ALL target CIFs
#      (every *.cif file found in the target directory, default ./cif_target)
#      into pymatgen Structure objects.
#
#   3. COMPARES structural similarity of EVERY generated CIF against EVERY
#      target CIF using TWO methods:
#
#      A) StructureMatcher (geometric similarity):
#         Checks if two structures are equivalent under tolerances for
#         lattice parameters and atomic positions. Reports:
#           - is_match : True/False whether structures match within tolerances
#           - rms_dist : RMS displacement (Angstroms) of best atomic mapping;
#                        None if no mapping found
#
#      B) XRD cosine similarity (diffraction-pattern similarity):
#         Simulates powder XRD patterns for both structures using CuKa
#         radiation and compares them via cosine similarity on a uniform
#         2-theta grid. Reports a score in [0, 1] where 1.0 = identical
#         patterns. Uses fixed-width Gaussian broadening (same as the
#         "paper_gaussian" model in eval_cif_util_v2.py). Optionally
#         applies isotropic volume scaling to find the best-matching
#         volume before comparing XRD patterns.
#         Reports:
#           - xrd_score : cosine similarity in [0, 1]; higher is better
#
# PARALLELIZATION:
#   Uses ProcessPoolExecutor to compare multiple CIF files simultaneously.
#   ALL target structures are loaded once per worker process via an initializer
#   (same pattern as eval_cif_util_v2.py's _init_xrd_worker), avoiding
#   repeated file I/O. NUM_WORKERS controls the number of parallel processes;
#   set it to match the number of CPU cores available on your node.
#
# OUTPUT:
#   - For EACH individual target CIF, prints:
#       A) StructureMatcher matches
#       B) Top N non-matches by RMS distance
#       C) Top N by XRD cosine similarity
#       D) XRD score distribution summary
#   - Also prints an overall per-target summary table, parse errors, and
#     comparison errors.
#   - Saves the full report to <cif_dir>/similarity_results.txt
#   - Saves machine-readable data (one row per generated-CIF/target pair)
#     to <cif_dir>/similarity.data
#
# COMPOSITION:
#   Pass --composition to match the prefix of your generated CIF files.
#   e.g. --composition Ba6Co6Si6O24 matches Ba6Co6Si6O24_sample0.cif, etc.
#   If omitted, DEFAULT_COMPOSITION below is used.
#
# USAGE:
#   python calculate_cif_similarity.py
#       (uses defaults: --cif-dir ./cif_out  --target-dir ./cif_target)
#
#   python calculate_cif_similarity.py --cif-dir ./cif_out --target-dir ./cif_target
#   python calculate_cif_similarity.py --cif-dir /path/to/generated --target-dir /path/to/targets
#   python calculate_cif_similarity.py --composition Ba6Co6Si6O24
#
#   --cif-dir     : directory containing the generated CIFs
#                   (<composition>_sample<N>.cif); reports are written here
#   --target-dir  : directory containing the target CIFs; EVERY *.cif file
#                   in this directory is used as a target
#   --composition : filename prefix of the generated CIFs to compare
#                   (default: DEFAULT_COMPOSITION set below)
#
# DEPENDENCIES:
#   pymatgen   (pip install pymatgen)
#   numpy
#   Python standard library: os, sys, glob, re, time, warnings, argparse,
#                             concurrent.futures
# =============================================================================

import os

# Pin BLAS/OpenMP thread pools to 1 thread per process BEFORE numpy/pymatgen
# are imported. Each worker process would otherwise spawn one BLAS thread per
# visible CPU core (e.g. 64 workers x 128 threads on a 128-core node =
# thousands of threads), causing severe contention that can slow the whole
# run to a crawl. Parallelism comes from the worker PROCESSES, not BLAS.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import re
import sys
import glob
import time
import argparse
import warnings
import shlex
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.analysis.diffraction.xrd import XRDCalculator

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

# Default directories; override on the command line with --cif-dir and
# --target-dir (see parse_args() and the USAGE section above).
DEFAULT_CIF_DIR    = "./cif_out"      # generated CIFs: <composition>_sample<N>.cif
DEFAULT_TARGET_DIR = "./cif_target"   # target CIFs: every *.cif in this folder

# Default composition prefix of generated CIF filenames; override on the
# command line with --composition.
DEFAULT_COMPOSITION = "Ba6Co6Si6O24"

# Output files are written into the generated-CIF directory (--cif-dir).
OUTPUT_BASENAME = "similarity_results.txt"
DATA_BASENAME   = "similarity.data"

# ── Parallelization ───────────────────────────────────────────────────────────
# None = auto-detect the number of CPU cores ACTUALLY ALLOCATED to this
# process (os.sched_getaffinity), which on SLURM equals --cpus-per-task.
# This avoids spawning e.g. 64 workers inside a 1-core allocation, where
# they would all time-share a single core (~64x slowdown). Override with
# --workers on the command line, and make sure your batch script requests
# a matching number of CPUs (e.g. #SBATCH --cpus-per-task=64).
NUM_WORKERS = None

# Print a "still working" heartbeat line at least this often (seconds) even
# before the first file completes, so slow runs are never silent.
HEARTBEAT_SECONDS = 60

# ── StructureMatcher tolerances ───────────────────────────────────────────────
LTOL      = 0.2   # fractional length tolerance
STOL      = 0.3   # site tolerance (fraction of avg free length per atom)
ANGLE_TOL = 5.0   # angle tolerance in degrees

# ── XRD similarity settings (matching eval_cif_util_v2.py "paper_gaussian") ──
XRD_WAVELENGTH              = "CuKa"       # X-ray source
XRD_TWO_THETA_RANGE         = (0, 180)     # 2-theta range in degrees
XRD_STEP                    = 0.01         # grid step in degrees
XRD_GAUSSIAN_WIDTH          = 0.5          # peak broadening FWHM in degrees
XRD_GAUSSIAN_WIDTH_DEFINITION = "fwhm"    # "fwhm" or "sigma"
XRD_SHIFT_TOLERANCE         = 0.0          # 2-theta shift search; 0 = disabled
XRD_SYMPREC                 = 0.0          # symmetry precision for XRD calc
XRD_SCALED                  = True         # scale intensities

# Isotropic volume scaling factors to search over (same as eval_cif_util_v2.py)
# The best-scoring factor is used as the final XRD score.
# Set USE_ISOTROPIC_VOLUME = False to skip scaling (faster but less forgiving).
USE_ISOTROPIC_VOLUME  = True
_VOLUME_FACTORS = (
    0.85, 0.90, 0.92, 0.94, 0.96, 0.97, 0.98, 0.99,
    1.00, 1.01, 1.02, 1.03, 1.04, 1.06, 1.08, 1.10, 1.15,
)

# How many top results to show in the non-match / XRD-ranked tables
TOP_N = 20


# -----------------------------------------------------------------------------
# Normalization logic (copied faithfully from eval_cif_util_v2.py)
# -----------------------------------------------------------------------------

_SPECIAL_CIF_TOKENS = (
    "<|end_of_cif|>",
    "<|endofcif|>",
    "<|end_of_text|>",
    "<|eot_id|>",
)


def _normalize_cif_newlines(text):
    """Replace literal escape sequences with real newlines."""
    if text is None:
        return ""
    text = text.replace("//n", "\n")
    text = text.replace(r"\n", "\n")
    return text


def _strip_special_cif_tokens(text):
    """Remove LLM end-of-sequence tokens and everything after them."""
    for token in _SPECIAL_CIF_TOKENS:
        idx = text.find(token)
        if idx != -1:
            text = text[:idx]
    return text.strip()


def _trim_to_data_block(text):
    """Remove any wrapper text that appears before the first 'data_' block."""
    data_idx = text.find("data_")
    if data_idx > 0:
        text = text[data_idx:]
    return text


def _normalize_symop_string(op):
    op = op.strip().strip("'").strip('"')
    op = op.replace(" ", "")
    op = op.replace("+", "")
    return op.lower()


def _row_tokens(row):
    """Tokenize a CIF data row, handling quoted strings."""
    try:
        return shlex.split(row)
    except ValueError:
        return row.split()


def _is_identity_symmetry_loop(tags, rows):
    """Return True if this loop_ block contains only the identity operation x,y,z."""
    if len(rows) != 1:
        return False

    xyz_tag_indices = [
        i for i, tag in enumerate(tags)
        if tag in {"_symmetry_equiv_pos_as_xyz", "_space_group_symop_operation_xyz"}
    ]
    if len(xyz_tag_indices) != 1:
        return False

    tokens = _row_tokens(rows[0])
    xyz_idx = xyz_tag_indices[0]
    if xyz_idx >= len(tokens):
        return False

    op = _normalize_symop_string(tokens[xyz_idx])
    return op in {"x,y,z", "x,y,z,", "x,y,z;", "x,y,z)"}


def _remove_identity_symmetry_loop(cif_text):
    """
    Remove a symmetry-operation loop that contains only the identity
    operation. This allows pymatgen to fall back to the space-group label
    for symmetry expansion.
    """
    lines = cif_text.splitlines()
    out = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        if line.strip() != "loop_":
            out.append(line)
            i += 1
            continue

        j = i + 1
        tags = []
        while j < n and lines[j].lstrip().startswith("_"):
            tags.append(lines[j].strip())
            j += 1

        if not tags:
            out.append(line)
            i += 1
            continue

        rows = []
        while j < n:
            stripped = lines[j].strip()
            if not stripped:
                rows.append(lines[j])
                j += 1
                continue
            if (stripped == "loop_" or
                    lines[j].lstrip().startswith("_") or
                    stripped.startswith("data_")):
                break
            rows.append(lines[j])
            j += 1

        data_rows = [r.strip() for r in rows if r.strip()]
        if _is_identity_symmetry_loop(tags, data_rows):
            i = j   # skip this loop entirely
            continue

        out.append(line)
        out.extend(lines[i + 1: j])
        i = j

    return "\n".join(out)


def preprocess_cif_text_for_metadata(cif_text):
    """Steps 1-3 of normalization: newlines, special tokens, data_ trim."""
    text = _normalize_cif_newlines(cif_text)
    text = _strip_special_cif_tokens(text)
    text = _trim_to_data_block(text)
    return text.strip() + "\n"


def preprocess_cif_text_for_parsing(cif_text, strip_identity_symmetry_loop=True):
    """Full normalization pipeline including identity symmetry loop removal."""
    text = preprocess_cif_text_for_metadata(cif_text)
    if strip_identity_symmetry_loop:
        text = _remove_identity_symmetry_loop(text)
    return text.strip() + "\n"


# -----------------------------------------------------------------------------
# Parsing helper
# -----------------------------------------------------------------------------

def parse_structure(cif_text, label=""):
    """
    Normalize and parse a CIF string into a pymatgen Structure.
    Returns (Structure, None) on success, (None, error_message) on failure.
    """
    try:
        normalized = preprocess_cif_text_for_parsing(cif_text)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            struct = Structure.from_str(normalized, fmt="cif")
        return struct, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


# -----------------------------------------------------------------------------
# XRD similarity (faithful port of eval_cif_util_v2.py "paper_gaussian" path)
# -----------------------------------------------------------------------------

_GAUSSIAN_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def _cosine_similarity(a, b, eps=1e-12):
    """Cosine similarity between two 1-D arrays (eval_cif_util_v2.py verbatim)."""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < eps or nb < eps:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _normalize_xrd_vector(spec, eps=1e-12):
    """Unit-normalize a spectrum vector (eval_cif_util_v2.py verbatim)."""
    spec = np.asarray(spec, dtype=float)
    norm = np.linalg.norm(spec)
    if norm < eps:
        return spec.copy()
    return spec / norm


def _gaussian_sigma_from_width(width_deg, width_definition):
    """Convert a Gaussian width spec to sigma (eval_cif_util_v2.py verbatim)."""
    width_deg = float(width_deg)
    if width_deg <= 0:
        raise ValueError(f"Gaussian width must be > 0, got {width_deg}")
    width_definition = str(width_definition).lower()
    if width_definition == "sigma":
        sigma_deg = width_deg
    elif width_definition == "fwhm":
        sigma_deg = width_deg * _GAUSSIAN_FWHM_TO_SIGMA
    else:
        raise ValueError(
            f"Unsupported gaussian_width_definition={width_definition!r}. "
            "Use 'fwhm' or 'sigma'."
        )
    return max(sigma_deg, 1e-6)


# Number of peaks broadened per chunk. Bounds the size of the temporary
# (n_peaks x n_grid) arrays so 64+ workers don't each allocate hundreds of
# MB at once. Results are mathematically identical to the unchunked version.
_BROADEN_PEAK_CHUNK = 256


def _broaden_pattern_fixed_sigma(two_theta_peaks, intensities, grid, sigma):
    """
    Broaden peaks with a single fixed sigma.
    Same math as eval_cif_util_v2.py, computed in peak chunks to bound memory.
    """
    two_theta_peaks = np.asarray(two_theta_peaks, dtype=float)
    intensities     = np.asarray(intensities, dtype=float)
    out = np.zeros_like(grid, dtype=float)
    if len(two_theta_peaks) == 0:
        return out
    inv_sigma = 1.0 / float(sigma)
    for start in range(0, len(two_theta_peaks), _BROADEN_PEAK_CHUNK):
        tt   = two_theta_peaks[start:start + _BROADEN_PEAK_CHUNK]
        ii   = intensities[start:start + _BROADEN_PEAK_CHUNK]
        diff = (grid[None, :] - tt[:, None]) * inv_sigma
        out += np.einsum("p,pg->g", ii, np.exp(-0.5 * diff * diff))
    return out


def _broaden_pattern_fixed_width_gaussian(two_theta_peaks, intensities, grid,
                                          *, gaussian_width, gaussian_width_definition):
    """
    paper_gaussian broadening: fixed-width Gaussian.
    Matches eval_cif_util_v2.py exactly — note keyword-only args (no positional).
    """
    sigma_deg = _gaussian_sigma_from_width(gaussian_width, gaussian_width_definition)
    return _broaden_pattern_fixed_sigma(two_theta_peaks, intensities, grid,
                                        sigma=sigma_deg)


def _scaled_structure_by_volume_factor(struct, volume_factor):
    """Scale structure volume (eval_cif_util_v2.py verbatim)."""
    volume_factor = float(volume_factor)
    if volume_factor <= 0:
        raise ValueError(f"volume_factor must be > 0, got {volume_factor}")
    scaled_struct = struct.copy()
    scaled_struct.scale_lattice(struct.volume * volume_factor)
    return scaled_struct


def _iter_isotropic_volume_factors(*, use_isotropic_volume, isotropic_volume_factors):
    """Return the volume factors to iterate over (eval_cif_util_v2.py verbatim)."""
    if not use_isotropic_volume:
        return np.array([1.0], dtype=float)
    if isotropic_volume_factors is None:
        isotropic_volume_factors = _VOLUME_FACTORS
    factors = np.asarray(list(isotropic_volume_factors), dtype=float)
    factors = np.unique(np.concatenate([factors, np.array([1.0], dtype=float)]))
    factors = factors[np.isfinite(factors) & (factors > 0)]
    if len(factors) == 0:
        raise ValueError("No valid isotropic volume factors were provided.")
    return factors


def _cosine_with_optional_shift(spec_a, spec_b, *, step, shift_tolerance):
    """
    Cosine similarity with optional 2-theta shift search.
    Normalizes both spectra first (eval_cif_util_v2.py verbatim).
    Returns (best_score, best_shift, norm_a, norm_b).
    """
    spec_a = _normalize_xrd_vector(spec_a)
    spec_b = _normalize_xrd_vector(spec_b)

    if shift_tolerance <= 0:
        return _cosine_similarity(spec_a, spec_b), 0.0, spec_a, spec_b

    max_shift_steps = int(round(float(shift_tolerance) / float(step)))
    best_score = -1.0
    best_shift = 0.0
    best_a = spec_a
    best_b = spec_b

    for k in range(-max_shift_steps, max_shift_steps + 1):
        if k < 0:
            a = spec_a[-k:]
            b = spec_b[: len(spec_b) + k]
        elif k > 0:
            a = spec_a[:-k]
            b = spec_b[k:]
        else:
            a = spec_a
            b = spec_b
        score = _cosine_similarity(a, b)
        if score > best_score:
            best_score  = score
            best_shift  = k * step
            best_a      = a
            best_b      = b

    return best_score, best_shift, best_a, best_b


def generate_xrd_spectrum_from_structure(struct):
    """
    Generate a powder-XRD spectrum on a uniform 2θ grid using the
    paper_gaussian broadening model (eval_cif_util_v2.py default settings).
    Returns dict with keys: pattern, grid, spectrum.
    """
    calc    = XRDCalculator(wavelength=XRD_WAVELENGTH, symprec=XRD_SYMPREC)
    pattern = calc.get_pattern(struct, scaled=XRD_SCALED,
                               two_theta_range=XRD_TWO_THETA_RANGE)
    grid    = np.arange(XRD_TWO_THETA_RANGE[0],
                        XRD_TWO_THETA_RANGE[1] + XRD_STEP / 2.0,
                        XRD_STEP)
    spectrum = _broaden_pattern_fixed_width_gaussian(
        pattern.x, pattern.y, grid,
        gaussian_width=XRD_GAUSSIAN_WIDTH,
        gaussian_width_definition=XRD_GAUSSIAN_WIDTH_DEFINITION,
    )
    return {"pattern": pattern, "grid": grid, "spectrum": spectrum}


def compute_gen_xrd_spectra(gen_struct):
    """
    Compute the XRD spectra of the generated structure for ALL isotropic
    volume factors ONCE. These spectra do not depend on the target, so they
    are computed a single time per generated CIF and reused for every target
    (the original code recomputed them for each target — identical scores,
    n_targets times the work).

    Returns list of spectra (one per volume factor), or None on error.
    """
    try:
        volume_factors = _iter_isotropic_volume_factors(
            use_isotropic_volume=USE_ISOTROPIC_VOLUME,
            isotropic_volume_factors=_VOLUME_FACTORS,
        )
        spectra = []
        for volume_factor in volume_factors:
            if abs(volume_factor - 1.0) < 1e-14:
                trial_struct = gen_struct
            else:
                trial_struct = _scaled_structure_by_volume_factor(gen_struct,
                                                                   volume_factor)
            spec_info = generate_xrd_spectrum_from_structure(trial_struct)
            spectra.append(np.asarray(spec_info["spectrum"], dtype=float))
        return spectra
    except Exception:
        return None


def compute_xrd_similarity_from_spectra(target_spectrum, gen_spectra):
    """
    Best cosine similarity between the (precomputed) target spectrum and the
    (precomputed) generated-structure spectra over all volume factors.

    Mathematically identical to xrd_similarity_from_structures() in
    eval_cif_util_v2.py: both spectra are L2-normalized inside
    _cosine_with_optional_shift, the best score is initialised to -1.0, and
    shift_tolerance=0.0 by default. Only the redundant recomputation of the
    spectra has been removed.

    Returns float in [0, 1], or None on error.
    """
    if target_spectrum is None or gen_spectra is None:
        return None
    try:
        best_score = -1.0
        found      = False
        for display_a in gen_spectra:
            score, _, _, _ = _cosine_with_optional_shift(
                display_a, target_spectrum,
                step=XRD_STEP,
                shift_tolerance=XRD_SHIFT_TOLERANCE,
            )
            if score > best_score:
                best_score = score
                found      = True
        if not found:
            best_score = 0.0
        return best_score
    except Exception:
        return None


# -----------------------------------------------------------------------------
# File discovery
# -----------------------------------------------------------------------------

def find_cif_files(cif_dir, composition):
    """
    Find all files matching <composition>_sample<N>.cif (N = any integer).
    Returns list of filepaths sorted numerically by N.
    """
    all_cifs     = glob.glob(os.path.join(cif_dir, "*.cif"))
    name_pattern = re.compile(rf"^{re.escape(composition)}_sample(\d+)\.cif$")
    matched = []
    for filepath in all_cifs:
        m = name_pattern.match(os.path.basename(filepath))
        if m:
            matched.append((int(m.group(1)), filepath))
    matched.sort(key=lambda x: x[0])
    return [fp for _, fp in matched]


def find_target_cif_files(target_dir):
    """
    Find ALL *.cif files in target_dir (any filename, not just target.cif).
    Returns list of filepaths sorted alphabetically by filename.
    """
    return sorted(glob.glob(os.path.join(target_dir, "*.cif")),
                  key=lambda p: os.path.basename(p))


# -----------------------------------------------------------------------------
# Per-worker initializer: receive ALL target structures + precomputed target
# XRD spectra ONCE per worker process (computed a single time in main; the
# old code recomputed every target spectrum for every generated CIF)
# -----------------------------------------------------------------------------

_worker_targets = None   # list of (target_name, Structure, spectrum-or-None)


def _worker_init(targets_payload):
    """
    Called once when each worker process starts.
    targets_payload: list of (target_name, Structure, target_spectrum) built
    in the main process. target_spectrum may be None if the XRD spectrum of
    that target could not be computed (XRD scores vs it will be None).
    """
    global _worker_targets
    _worker_targets = targets_payload


# -----------------------------------------------------------------------------
# Worker task: called once per generated CIF file
# -----------------------------------------------------------------------------

def _process_one_cif(filepath):
    """
    Worker function executed in a child process.
    Compares ONE generated CIF against EVERY target structure cached by
    _worker_init.

    Returns: (filename, per_target, parse_error)
      - If the generated CIF cannot be parsed: per_target = [] and
        parse_error = <str>.
      - Otherwise parse_error = None and per_target is a list with one
        entry per target CIF:
          (target_name, is_match, rms_val, xrd_score, cmp_error)
        where cmp_error is None on success, or an error message if the
        comparison against that particular target failed.
    """
    global _worker_targets

    name     = os.path.basename(filepath)
    cif_text = Path(filepath).read_text(encoding="utf-8")

    # Parse generated structure
    struct, err = parse_structure(cif_text, label=name)
    if struct is None:
        return name, [], err

    matcher = StructureMatcher(
        ltol=LTOL, stol=STOL, angle_tol=ANGLE_TOL,
        primitive_cell=True, scale=True,
        attempt_supercell=False, allow_subset=False,
    )

    # Compute the generated structure's XRD spectra (all volume factors) ONCE;
    # they are target-independent and reused for every target below.
    gen_spectra = compute_gen_xrd_spectra(struct)

    per_target = []
    for target_name, target, target_spectrum in _worker_targets:
        # ── StructureMatcher ──────────────────────────────────────────────────
        try:
            is_match  = matcher.fit(target, struct)
            rms_tuple = matcher.get_rms_dist(target, struct)
            rms_val   = rms_tuple[0] if rms_tuple is not None else None
        except Exception as e:
            per_target.append((target_name, None, None, None,
                               f"StructureMatcher error: {e}"))
            continue

        # ── XRD cosine similarity (precomputed spectra) ───────────────────────
        xrd_score = compute_xrd_similarity_from_spectra(target_spectrum,
                                                        gen_spectra)
        per_target.append((target_name, is_match, rms_val, xrd_score, None))

    return name, per_target, None


# -----------------------------------------------------------------------------
# Progress indicator (no external dependencies)
# -----------------------------------------------------------------------------

class ProgressIndicator:
    """
    Lightweight progress indicator with no external dependencies (no tqdm).

    Behaviour depends on where stdout goes:
      - Interactive terminal (TTY): renders a single in-place updating
        progress bar with percentage, counts, elapsed time, ETA, and
        throughput, e.g.
          [###############---------------]  50.0%  250/500  elapsed 00:01:02  ETA 00:01:02  (4.0 files/s)
      - Non-interactive output (e.g. SLURM/batch log files, piped output):
        prints a plain progress line every `log_every` completed items so
        the log stays readable (no carriage returns).
    """

    BAR_WIDTH = 30

    def __init__(self, total, label="Processed", min_interval=0.25,
                 log_every=None):
        self.total        = max(int(total), 1)
        self.label        = label
        self.min_interval = float(min_interval)   # TTY redraw throttle (s)
        if log_every is None:
            # Non-TTY: aim for ~20 lines on small runs, at most every 50 files
            log_every = max(1, min(50, self.total // 20))
        self.log_every    = int(log_every)
        self.is_tty       = sys.stdout.isatty()
        self.start        = time.monotonic()
        self.done         = 0
        self._last_render = 0.0
        self._finished    = False

    @property
    def elapsed(self):
        return time.monotonic() - self.start

    @staticmethod
    def _fmt_hms(seconds):
        if seconds is None or seconds < 0 or seconds == float("inf"):
            return "--:--:--"
        seconds = int(round(seconds))
        h, rem = divmod(seconds, 3600)
        m, s   = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    def _stats(self):
        elapsed = self.elapsed
        rate    = self.done / elapsed if elapsed > 0 else 0.0
        eta     = (self.total - self.done) / rate if rate > 0 else None
        pct     = 100.0 * self.done / self.total
        return elapsed, rate, eta, pct

    def _render_bar(self, final):
        elapsed, rate, eta, pct = self._stats()
        filled = int(self.BAR_WIDTH * self.done / self.total)
        bar    = "#" * filled + "-" * (self.BAR_WIDTH - filled)
        line   = (f"\r  [{bar}] {pct:5.1f}%  {self.done}/{self.total}  "
                  f"elapsed {self._fmt_hms(elapsed)}  ETA {self._fmt_hms(eta)}  "
                  f"({rate:.1f} files/s)")
        sys.stdout.write(line)
        if final:
            sys.stdout.write("\n")
        sys.stdout.flush()

    def _render_line(self):
        elapsed, rate, eta, pct = self._stats()
        print(f"  {self.label} {self.done}/{self.total} ({pct:5.1f}%)  "
              f"elapsed {self._fmt_hms(elapsed)}  ETA {self._fmt_hms(eta)}  "
              f"({rate:.1f} files/s)", flush=True)

    def update(self, n=1):
        """Advance the indicator by n completed items and redraw if due."""
        self.done += n
        final = self.done >= self.total
        if self.is_tty:
            now = time.monotonic()
            if not final and (now - self._last_render) < self.min_interval:
                return
            self._last_render = now
            self._render_bar(final)
            if final:
                self._finished = True
        else:
            if final or self.done % self.log_every == 0:
                self._render_line()
                if final:
                    self._finished = True

    def heartbeat(self):
        """
        Show liveness even when no new items have completed yet (e.g. while
        the first, slow batch of files is still being processed).
        """
        if self._finished:
            return
        if self.is_tty:
            self._render_bar(final=False)
        else:
            self._render_line()

    def finish(self):
        """Render the final state (idempotent); safe even on early exit."""
        if self._finished:
            return
        self._finished = True
        if self.is_tty:
            self._render_bar(final=True)
        else:
            self._render_line()


# -----------------------------------------------------------------------------
# Reporting helper
# -----------------------------------------------------------------------------

def _emit(lines, text=""):
    """Append text to lines list and print it."""
    lines.append(text)
    print(text)


# -----------------------------------------------------------------------------
# Per-target report builder
# -----------------------------------------------------------------------------

def _emit_target_report(lines, target_name, target_results):
    """
    Emit reports A-D for ONE target CIF.
    target_results: list of (gen_name, is_match, rms_val, xrd_score) for this
    target (comparison errors excluded).
    """
    sm_matches    = [(n, rms, xrd) for n, m, rms, xrd in target_results if m]
    sm_nonmatches = [(n, rms, xrd) for n, m, rms, xrd in target_results if not m]

    sm_matches.sort(key=lambda x: x[1] if x[1] is not None else float("inf"))
    sm_nonmatches.sort(key=lambda x: x[1] if x[1] is not None else float("inf"))

    xrd_ranked = sorted(
        [(n, m, rms, xrd) for n, m, rms, xrd in target_results if xrd is not None],
        key=lambda x: x[3],
        reverse=True,
    )

    _emit(lines, "#" * 75)
    _emit(lines, f"# TARGET: {target_name}")
    _emit(lines, "#" * 75)

    # ── Report A: StructureMatcher matches ────────────────────────────────────
    _emit(lines, "=" * 75)
    _emit(lines, f"A) STRUCTUREMATCHER MATCHES ({len(sm_matches)})")
    _emit(lines, "   Structures considered identical within SM tolerances")
    _emit(lines, "=" * 75)
    if sm_matches:
        hdr = f"  {'File':<45} {'RMS dist (A)':>12} {'XRD score':>10}"
        sep = f"  {'-'*45} {'-'*12} {'-'*10}"
        _emit(lines, hdr)
        _emit(lines, sep)
        for name, rms, xrd in sm_matches:
            rms_s = f"{rms:.6f}" if rms is not None else "       N/A"
            xrd_s = f"{xrd:.4f}" if xrd is not None else "      N/A"
            _emit(lines, f"  {name:<45} {rms_s:>12} {xrd_s:>10}")
    else:
        _emit(lines, "  None.")

    # ── Report B: Top N non-matches by RMS ────────────────────────────────────
    _emit(lines)
    _emit(lines, "=" * 75)
    _emit(lines, f"B) TOP {TOP_N} NON-MATCHES BY RMS DISTANCE (smallest = most similar)")
    _emit(lines, "=" * 75)
    top_rms = [(n, rms, xrd) for n, rms, xrd in sm_nonmatches
               if rms is not None][:TOP_N]
    if top_rms:
        hdr = f"  {'File':<45} {'RMS dist (A)':>12} {'XRD score':>10}"
        sep = f"  {'-'*45} {'-'*12} {'-'*10}"
        _emit(lines, hdr)
        _emit(lines, sep)
        for name, rms, xrd in top_rms:
            xrd_s = f"{xrd:.4f}" if xrd is not None else "      N/A"
            _emit(lines, f"  {name:<45} {rms:>12.6f} {xrd_s:>10}")
    else:
        _emit(lines, "  None with computable RMS distance.")

    # ── Report C: Top N by XRD score ──────────────────────────────────────────
    _emit(lines)
    _emit(lines, "=" * 75)
    _emit(lines, f"C) TOP {TOP_N} BY XRD COSINE SIMILARITY (highest = most similar)")
    _emit(lines, "   Score in [0, 1]; 1.0 = identical XRD pattern")
    _emit(lines, "=" * 75)
    if xrd_ranked:
        hdr = f"  {'File':<45} {'XRD score':>10} {'SM match?':>10} {'RMS dist (A)':>12}"
        sep = f"  {'-'*45} {'-'*10} {'-'*10} {'-'*12}"
        _emit(lines, hdr)
        _emit(lines, sep)
        for name, is_match, rms, xrd in xrd_ranked[:TOP_N]:
            rms_s   = f"{rms:.6f}" if rms is not None else "         N/A"
            match_s = "Yes" if is_match else "No"
            _emit(lines, f"  {name:<45} {xrd:>10.4f} {match_s:>10} {rms_s:>12}")
    else:
        _emit(lines, "  No XRD scores could be computed.")

    # ── Report D: XRD score distribution summary ──────────────────────────────
    _emit(lines)
    _emit(lines, "=" * 75)
    _emit(lines, "D) XRD SCORE DISTRIBUTION SUMMARY")
    _emit(lines, "=" * 75)
    xrd_scores = [xrd for _, _, _, xrd in target_results if xrd is not None]
    if xrd_scores:
        xrd_arr    = np.array(xrd_scores)
        thresholds = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
        _emit(lines, f"  Total with XRD score : {len(xrd_arr)}")
        _emit(lines, f"  Mean score           : {xrd_arr.mean():.4f}")
        _emit(lines, f"  Median score         : {np.median(xrd_arr):.4f}")
        _emit(lines, f"  Max score            : {xrd_arr.max():.4f}")
        _emit(lines, f"  Min score            : {xrd_arr.min():.4f}")
        _emit(lines)
        _emit(lines, f"  {'Threshold':>10}  {'Count >= thresh':>16}  {'Percentage':>10}")
        _emit(lines, f"  {'-'*10}  {'-'*16}  {'-'*10}")
        for t in thresholds:
            count = int((xrd_arr >= t).sum())
            pct   = 100.0 * count / len(xrd_arr)
            _emit(lines, f"  {t:>10.2f}  {count:>16}  {pct:>9.1f}%")
    else:
        _emit(lines, "  No XRD scores available.")
    _emit(lines)


# -----------------------------------------------------------------------------
# Command-line arguments
# -----------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare generated CIFs (<composition>_sample<N>.cif in --cif-dir) "
            "against ALL target CIFs (*.cif in --target-dir) using "
            "StructureMatcher and XRD cosine similarity."
        )
    )
    parser.add_argument(
        "--cif-dir", default=DEFAULT_CIF_DIR,
        help=(f"Directory containing the generated CIF files; reports are "
              f"written here (default: {DEFAULT_CIF_DIR})"),
    )
    parser.add_argument(
        "--target-dir", default=DEFAULT_TARGET_DIR,
        help=(f"Directory containing the target CIF files; every *.cif in "
              f"this directory is used as a target (default: {DEFAULT_TARGET_DIR})"),
    )
    parser.add_argument(
        "--composition", default=DEFAULT_COMPOSITION,
        help=(f"Composition prefix of the generated CIF filenames; only files "
              f"named <composition>_sample<N>.cif in --cif-dir are compared "
              f"(default: {DEFAULT_COMPOSITION})"),
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        help=("Number of parallel worker processes. Default: the number of "
              "CPU cores actually allocated to this job (on SLURM this is "
              "--cpus-per-task, NOT the whole node)."),
    )
    return parser.parse_args()


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    args        = parse_args()
    cif_dir     = args.cif_dir
    target_dir  = args.target_dir
    composition = args.composition

    output_file = os.path.join(cif_dir, OUTPUT_BASENAME)
    data_file   = os.path.join(cif_dir, DATA_BASENAME)

    # ── Validate directories ───────────────────────────────────────────────────
    if not os.path.isdir(cif_dir):
        print(f"ERROR: Generated-CIF directory not found: {cif_dir}")
        return
    if not os.path.isdir(target_dir):
        print(f"ERROR: Target directory not found: {target_dir}")
        return

    # ── Discover and parse ALL target CIFs ─────────────────────────────────────
    target_paths = find_target_cif_files(target_dir)
    if not target_paths:
        print(f"ERROR: No *.cif files found in target directory '{target_dir}'")
        return

    print(f"Found {len(target_paths)} target CIF file(s) in '{target_dir}'.\n")

    valid_targets      = []   # (target_name, Structure) parsed successfully
    target_names       = []   # basenames of valid targets, in sorted order
    target_load_errors = []   # (target_name, error_message)

    for tpath in target_paths:
        tname = os.path.basename(tpath)
        ttext = Path(tpath).read_text(encoding="utf-8")
        tstruct, terr = parse_structure(ttext, label=tname)
        if tstruct is None:
            target_load_errors.append((tname, terr))
            print(f"WARNING: Could not parse target CIF '{tname}': {terr}")
            print("         This target will be SKIPPED.\n")
            continue
        valid_targets.append((tname, tstruct))
        target_names.append(tname)
        print(f"Target CIF loaded : {tpath}")
        print(f"  Formula  : {tstruct.formula}")
        print(f"  Sites    : {len(tstruct)}")
        print(f"  Lattice  : a={tstruct.lattice.a:.4f}  "
              f"b={tstruct.lattice.b:.4f}  "
              f"c={tstruct.lattice.c:.4f}")
        print(f"  Angles   : alpha={tstruct.lattice.alpha:.2f}  "
              f"beta={tstruct.lattice.beta:.2f}  "
              f"gamma={tstruct.lattice.gamma:.2f}")
        print()

    if not valid_targets:
        print("ERROR: None of the target CIFs could be parsed. Nothing to do.")
        return

    # ── Precompute each target's XRD spectrum ONCE in the main process ─────────
    # These are reused by every worker for every generated CIF (the old code
    # recomputed every target spectrum for every comparison).
    print("Precomputing target XRD spectra (once)...")
    targets_payload = []   # (target_name, Structure, spectrum-or-None)
    for tname, tstruct in valid_targets:
        t0 = time.monotonic()
        try:
            spec_info = generate_xrd_spectrum_from_structure(tstruct)
            tspec     = np.asarray(spec_info["spectrum"], dtype=float)
            print(f"  {tname:<35} done in {time.monotonic() - t0:6.1f} s")
        except Exception as e:
            tspec = None
            print(f"  {tname:<35} XRD spectrum FAILED ({type(e).__name__}: {e}); "
                  f"XRD scores vs this target will be N/A")
        targets_payload.append((tname, tstruct, tspec))
    print()

    # ── Discover generated CIF files ───────────────────────────────────────────
    cif_files = find_cif_files(cif_dir, composition)
    if not cif_files:
        print(f"No generated CIF files found in '{cif_dir}' "
              f"matching '{composition}_sample<N>.cif'")
        return

    # ── Worker count: detect cores ACTUALLY ALLOCATED to this job ──────────────
    # On SLURM, sched_getaffinity reflects --cpus-per-task; os.cpu_count()
    # reports the whole node and would oversubscribe a small allocation.
    if args.workers is not None:
        n_workers = args.workers
    elif NUM_WORKERS is not None:
        n_workers = NUM_WORKERS
    else:
        try:
            n_workers = len(os.sched_getaffinity(0))
        except AttributeError:   # non-Linux
            n_workers = os.cpu_count() or 1
    n_workers = max(1, min(n_workers, len(cif_files)))

    print(f"Found {len(cif_files)} generated CIF files.")
    print(f"CPU cores allocated to this job: "
          f"{len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else 'unknown'}")
    print(f"Comparing each against {len(valid_targets)} target(s) "
          f"with {n_workers} parallel workers...\n")

    # ── Parallel processing ────────────────────────────────────────────────────
    # _worker_init receives all targets (+ precomputed spectra) once per worker.
    # _process_one_cif is called once per generated CIF file and returns one
    # result row per target.
    results_by_target = {tname: [] for tname in target_names}
    #   target_name -> [(gen_name, is_match, rms_val, xrd_score)]
    parse_errors = []   # (gen_name, error_message)            - gen CIF unparseable
    cmp_errors   = []   # (gen_name, target_name, error_message) - one pair failed

    progress     = ProgressIndicator(len(cif_files))
    wait_timeout = 1.0 if progress.is_tty else HEARTBEAT_SECONDS

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_worker_init,
        initargs=(targets_payload,),
    ) as executor:
        pending = {
            executor.submit(_process_one_cif, fp): fp
            for fp in cif_files
        }
        pending = set(pending)
        while pending:
            done_set, pending = wait(pending, timeout=wait_timeout,
                                     return_when=FIRST_COMPLETED)
            if not done_set:
                progress.heartbeat()   # nothing finished yet — show liveness
                continue
            for future in done_set:
                gen_name, per_target, parse_err = future.result()
                if parse_err is not None:
                    parse_errors.append((gen_name, parse_err))
                else:
                    for tname, is_match, rms_val, xrd_score, cmp_err in per_target:
                        if cmp_err is not None:
                            cmp_errors.append((gen_name, tname, cmp_err))
                        else:
                            results_by_target[tname].append(
                                (gen_name, is_match, rms_val, xrd_score))
                progress.update()

    progress.finish()

    # Sort for consistent ordering in reports
    for tname in results_by_target:
        results_by_target[tname].sort(key=lambda x: x[0])
    parse_errors.sort(key=lambda x: x[0])
    cmp_errors.sort(key=lambda x: (x[0], x[1]))

    n_parsed_ok = len(cif_files) - len(parse_errors)
    print(f"\nDone. {n_parsed_ok} generated CIFs compared against "
          f"{len(target_names)} target(s); {len(parse_errors)} failed to parse. "
          f"Total time {ProgressIndicator._fmt_hms(progress.elapsed)}.\n")

    # ── Build report ──────────────────────────────────────────────────────────
    lines = []

    _emit(lines, "=" * 75)
    _emit(lines, f"Similarity Results : {composition} generated CIFs vs target CIFs")
    _emit(lines, "=" * 75)
    _emit(lines, f"Generated-CIF dir  : {cif_dir}")
    _emit(lines, f"Target dir         : {target_dir}")
    _emit(lines, f"Target CIFs        : {len(target_names)} used"
          + (f", {len(target_load_errors)} skipped (parse error)"
             if target_load_errors else ""))
    for tname in target_names:
        _emit(lines, f"                     - {tname}")
    _emit(lines, f"Total CIF files    : {len(cif_files)}")
    _emit(lines, f"Workers used       : {n_workers}")
    _emit(lines, f"Successfully parsed: {n_parsed_ok}")
    _emit(lines, f"Parse errors       : {len(parse_errors)}")
    _emit(lines, f"SM tolerances      : ltol={LTOL}, stol={STOL}, "
          f"angle_tol={ANGLE_TOL}")
    _emit(lines, f"XRD method         : paper_gaussian, {XRD_WAVELENGTH}, "
          f"step={XRD_STEP}, FWHM={XRD_GAUSSIAN_WIDTH} deg ({XRD_GAUSSIAN_WIDTH_DEFINITION}), "
          f"shift_tol={XRD_SHIFT_TOLERANCE}, isotropic_volume={USE_ISOTROPIC_VOLUME}")
    _emit(lines)

    # ── Overall summary by target ─────────────────────────────────────────────
    _emit(lines, "=" * 75)
    _emit(lines, "OVERALL SUMMARY BY TARGET")
    _emit(lines, "=" * 75)
    hdr = (f"  {'Target':<30} {'Compared':>8} {'SM match':>8} "
           f"{'Best XRD':>9} {'Mean XRD':>9}")
    sep = f"  {'-'*30} {'-'*8} {'-'*8} {'-'*9} {'-'*9}"
    _emit(lines, hdr)
    _emit(lines, sep)
    for tname in target_names:
        tres       = results_by_target[tname]
        n_match    = sum(1 for _, m, _, _ in tres if m)
        xrd_scores = [x for _, _, _, x in tres if x is not None]
        best_s     = f"{max(xrd_scores):.4f}" if xrd_scores else "      N/A"
        mean_s     = f"{float(np.mean(xrd_scores)):.4f}" if xrd_scores else "      N/A"
        _emit(lines, f"  {tname:<30} {len(tres):>8} {n_match:>8} "
              f"{best_s:>9} {mean_s:>9}")
    _emit(lines)

    # ── Per-target detailed reports (A-D for EACH individual target CIF) ──────
    for tname in target_names:
        _emit_target_report(lines, tname, results_by_target[tname])

    # ── Report E: Parse errors (generated CIFs) ────────────────────────────────
    if parse_errors:
        _emit(lines, "=" * 75)
        _emit(lines, f"E) PARSE ERRORS — GENERATED CIFs ({len(parse_errors)})")
        _emit(lines, "   These files could not be compared against ANY target")
        _emit(lines, "=" * 75)
        for name, err in parse_errors:
            _emit(lines, f"  {name:<45}  {err}")
        _emit(lines)

    # ── Report F: Per-pair comparison errors ───────────────────────────────────
    if cmp_errors:
        _emit(lines, "=" * 75)
        _emit(lines, f"F) COMPARISON ERRORS — GENERATED CIF vs TARGET PAIRS "
              f"({len(cmp_errors)})")
        _emit(lines, "=" * 75)
        for gen_name, tname, err in cmp_errors:
            _emit(lines, f"  {gen_name:<45} vs {tname:<25}  {err}")
        _emit(lines)

    # ── Report G: Skipped targets ──────────────────────────────────────────────
    if target_load_errors:
        _emit(lines, "=" * 75)
        _emit(lines, f"G) SKIPPED TARGET CIFs ({len(target_load_errors)})")
        _emit(lines, "=" * 75)
        for tname, err in target_load_errors:
            _emit(lines, f"  {tname:<45}  {err}")
        _emit(lines)

    # ── Save human-readable report ─────────────────────────────────────────────
    Path(output_file).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nResults saved to: {output_file}")

    # ── Save machine-readable similarity.data ──────────────────────────────────
    # Tab-separated: filename  target  is_match  rms_dist  xrd_score
    # One row per generated-CIF/target pair.
    # Header line starts with '#'. Missing values written as 'NA'.
    data_lines = ["# filename\ttarget\tis_match\trms_dist\txrd_score"]
    for tname in target_names:
        for gen_name, is_match, rms_val, xrd_score in results_by_target[tname]:
            match_s = str(is_match)
            rms_s   = f"{rms_val:.6f}"   if rms_val   is not None else "NA"
            xrd_s   = f"{xrd_score:.6f}" if xrd_score is not None else "NA"
            data_lines.append(f"{gen_name}\t{tname}\t{match_s}\t{rms_s}\t{xrd_s}")
    # Per-pair comparison errors with NA for all scores
    for gen_name, tname, _ in cmp_errors:
        data_lines.append(f"{gen_name}\t{tname}\tNA\tNA\tNA")
    # Generated-CIF parse errors with NA for target and all scores
    for gen_name, _ in parse_errors:
        data_lines.append(f"{gen_name}\tNA\tNA\tNA\tNA")
    Path(data_file).write_text("\n".join(data_lines) + "\n", encoding="utf-8")
    print(f"Data saved to     : {data_file}")


if __name__ == "__main__":
    main()

