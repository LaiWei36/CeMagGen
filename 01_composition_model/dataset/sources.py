"""
Per-source loaders for the V1 dataset pipeline.

Every loader returns a list of *raw records* with a unified schema:

    {
      "source":  "MP" | "JARVIS" | "OQMD" | "AFLOW" | "NEMAD" | "MAGNDATA" | "CURATED",
      "sid":     source-local id (string),
      "formula": chemical formula string (may be fractional for experimental sources),
      "ordering": "FM" | "FiM" | "AFM" | "NM" | None,
      "ordering_grade": "exp" | "dft" | None,
      "moment_fu":  total magnetization in uB per (reduced) formula unit, or None,
      "moment_atom": magnetization in uB per atom, or None,
      "moment_magatom": magnetization in uB PER MAGNETIC SITE, or None
                        (v1.1: MP total_magnetization / num_magnetic_sites —
                        highest-priority moment field, no composition-fraction
                        approximation needed),
      "magmom_cell": total cell moment in uB, or None,   (JARVIS)
      "cell_elements": list of element symbols in the cell, or None,   (JARVIS)
      "tc": Curie temperature in K, or None,
      "tn": Neel temperature in K, or None,
      "e_form": formation energy, eV/atom, or None,
      "e_hull": energy above hull, eV/atom, or None,
      "note": free-text flag ("" if none),
    }

Imports of heavy/optional clients are done lazily inside each loader, so the
pipeline (and its self-test) runs even when only some clients are installed.

UNIT WARNING: cross-check the "Unit sanity" table in dataset_report.md after
the first real pull (Fe ~2.2, Co ~1.7, Ni ~0.6 uB per magnetic atom). If a
source's column is off (per-cell vs per-atom vs per-f.u.), fix its loader here.
"""
import glob
import os
import re
import time


def _f(x):
    """Safe float: '' / None / 'abc' -> None."""
    try:
        if x is None:
            return None
        v = float(x)
        if v != v:  # NaN
            return None
        return v
    except (TypeError, ValueError):
        return None


def _rec(**kw):
    base = dict(source=None, sid="", formula=None, ordering=None,
                ordering_grade=None, moment_fu=None, moment_atom=None,
                moment_magatom=None, magmom_cell=None, cell_elements=None,
                tc=None, tn=None, e_form=None, e_hull=None, note="")
    base.update(kw)
    return base


def norm_ordering(s):
    """Map free-text magnetic-type strings to {FM, FiM, AFM, NM} or None."""
    if s is None:
        return None
    t = str(s).strip().lower()
    if not t:
        return None
    if "ferri" in t or t == "fim":
        return "FiM"
    if "antiferro" in t or t in ("afm", "af"):
        return "AFM"
    if "ferro" in t or t == "fm":
        return "FM"
    if any(k in t for k in ("param", "diamag", "non-mag", "nonmag", "non mag")) or t == "nm":
        return "NM"
    return None


def parse_temperature(x):
    """Parse '632', '~632', '632(5)', '600-650 K' -> float Kelvin (mean of ranges)."""
    if x is None:
        return None
    if isinstance(x, (int, float)):
        v = _f(x)
        return v if (v is not None and v > 0) else None
    s = str(x)
    s = s.replace("–", "-").replace("≈", "").replace("~", "")
    s = re.sub(r"\(.*?\)", "", s)
    nums = re.findall(r"[-+]?\d+\.?\d*", s)
    if not nums:
        return None
    vals = [float(n) for n in nums[:2]]
    v = sum(vals) / len(vals)
    return v if v > 0 else None


# ======================================================================= MP
def load_mp(cfg, log):
    """Materials Project via mp-api. Needs cfg.MP_API_KEY.

    total_magnetization is taken as uB per (reduced) formula unit, per MP docs.
    ordering is 'description-grade' for most entries (FM-initialized SCF).
    """
    from mp_api.client import MPRester  # lazy

    # UNIT NOTE (verified on real data, 2026-07): MP's total_magnetization is
    # per CALCULATION CELL, not per formula unit — using it inflated moments
    # by the number of f.u. per cell (Gd read 15.9 instead of ~7.5). We use
    # the per-atom field instead, which is cell-size independent.
    base_fields = ["material_id", "formula_pretty", "total_magnetization",
                   "nsites", "ordering", "formation_energy_per_atom",
                   "energy_above_hull"]
    # v1.1.1 ladder FIX (22 Jul 2026, verified against live server error):
    # 'total_magnetization_normalized_atoms' is NOT a field in the current MP
    # summary API (server offers *_normalized_vol / *_normalized_formula_units
    # only), and mp-api rejects the WHOLE request when ANY field is invalid —
    # so both v1.1 tiers that carried it failed and the loader silently
    # degraded to base fields, never fetching num_magnetic_sites (which IS
    # available). num_magnetic_sites now stands alone on tier 1; per-atom
    # moment is computed in-code as |total_magnetization| / nsites (both per
    # calculation cell), needing no extra field.
    field_sets = [base_fields + ["num_magnetic_sites"],
                  base_fields]
    recs, last_exc = [], None
    with MPRester(cfg.MP_API_KEY) as mpr:
        search = mpr.materials.summary.search
        for fs in field_sets:
            recs, ok = [], True
            try:
                try:
                    docs = search(num_elements=(1, cfg.ELEMENT_CAP), fields=fs)
                except TypeError:  # older mp-api versions
                    docs = search(nelements=(1, cfg.ELEMENT_CAP), fields=fs)
                for d in docs:
                    tm = _f(getattr(d, "total_magnetization", None))
                    nms = _f(getattr(d, "num_magnetic_sites", None))
                    mm = (abs(tm) / nms) if (tm is not None and nms) else None
                    ns = _f(getattr(d, "nsites", None))
                    ma = (abs(tm) / ns) if (tm is not None and ns) else None
                    recs.append(_rec(
                        source="MP",
                        sid=str(getattr(d, "material_id", "")),
                        formula=str(getattr(d, "formula_pretty", "") or ""),
                        ordering=norm_ordering(getattr(d, "ordering", None)),
                        ordering_grade="dft",
                        moment_magatom=mm,
                        moment_atom=ma,
                        e_form=_f(getattr(d, "formation_energy_per_atom", None)),
                        e_hull=_f(getattr(d, "energy_above_hull", None)),
                    ))
            except Exception as exc:  # noqa: BLE001
                last_exc, ok = exc, False
                log(f"MP: field set {fs[-1]!r}... failed ({exc}); retrying reduced")
            if ok and recs:
                log("MP: using field set "
                    + ("WITH num_magnetic_sites (true per-magnetic-site moments)"
                       if "num_magnetic_sites" in fs
                       else "base fields only (per-atom moments, no num_magnetic_sites)"))
                n_mm = sum(1 for r in recs if r["moment_magatom"] is not None)
                log(f"MP: per-magnetic-site moments available for {n_mm}/{len(recs)} records")
                break
        if not recs and last_exc is not None:
            raise RuntimeError(f"MP search failed for all field sets: {last_exc}")
    log(f"MP: {len(recs)} raw records")
    return recs


# =================================================================== JARVIS
def load_jarvis(cfg, log):
    """JARVIS-DFT dft_3d via jarvis-tools (figshare download, no key needed).

    magmom_outcar is the total cell moment (uB); cell elements give the
    per-magnetic-atom normalization.
    """
    from jarvis.db.figshare import data as jdata  # lazy

    recs = []
    for e in jdata("dft_3d"):
        atoms = e.get("atoms") or {}
        recs.append(_rec(
            source="JARVIS",
            sid=str(e.get("jid", "")),
            formula=str(e.get("formula", "") or ""),
            ordering_grade="dft",
            magmom_cell=_f(e.get("magmom_outcar")),
            cell_elements=list(atoms.get("elements") or []) or None,
            e_form=_f(e.get("formation_energy_peratom")),
            e_hull=_f(e.get("ehull")),
        ))
    log(f"JARVIS: {len(recs)} raw records")
    return recs


# ===================================================================== OQMD
def load_oqmd(cfg, log):
    """OQMD, snapshot-first (v1.1.2 fix, 22 Jul 2026).

    PRIMARY: the OQMD snapshot hosted on the JARVIS figshare service
    ('oqmd_3d_no_cfid', ~816k entries, OQMD v1.2 vintage) — the same
    one-time-download mechanism as the JARVIS dft_3d pull, which is proven
    on the cluster. The live REST API (oqmd.org/oqmdapi) read-timed-out on
    page 1 of the 22 Jul 2026 full build, and even a healthy full pull
    needs ~1000+ slow pages — so REST is now the automatic FALLBACK only.

    Snapshot records carry formation energy and hull distance but no
    magnetization -> OQMD contributes compositions/energies only (moments
    come from MP/JARVIS; e_hull enters the merge from MP only, per the
    single-hull rule).
    """
    try:
        recs = _load_oqmd_snapshot(cfg, log)
    except Exception as exc:  # noqa: BLE001
        log(f"OQMD: snapshot path failed ({exc})")
        recs = []
    if not recs:
        log("OQMD: falling back to REST")
        recs = _load_oqmd_rest(cfg, log)
    log(f"OQMD: {len(recs)} raw records")
    return recs


def _load_oqmd_snapshot(cfg, log):
    """OQMD via jarvis-tools figshare ('oqmd_3d_no_cfid').

    Key names differ across jarvis-tools versions, so they are probed from
    the first record and LOGGED — check the log line on first real run
    (same discipline as the REST first-page-keys probe).
    """
    from jarvis.db.figshare import data as jdata  # lazy

    rows = jdata("oqmd_3d_no_cfid")
    if not rows:
        return []
    keys = set(rows[0].keys())
    log(f"OQMD snapshot: {len(rows)} entries; first-record keys = {sorted(keys)}")

    def pick(cands):
        return next((k for k in cands if k in keys), None)

    k_id = pick(["_oqmd_entry_id", "id", "entry_id", "jid"])
    k_ef = pick(["_oqmd_delta_e", "delta_e", "formation_energy_peratom"])
    k_hull = pick(["_oqmd_stability", "stability", "ehull"])
    k_form = pick(["name", "formula", "composition", "_oqmd_composition"])
    log(f"OQMD snapshot: id->{k_id} e_form->{k_ef} e_hull->{k_hull} "
        f"formula->{k_form or 'atoms.elements'}")

    recs, skipped_cap, skipped_empty = [], 0, 0
    for e in rows:
        raw_form = e.get(k_form) if k_form else None
        formula = raw_form.strip() if isinstance(raw_form, str) else ""
        if not formula:
            atoms = e.get("atoms") or {}
            elements = [str(x).strip() for x in (atoms.get("elements") or [])]
            if not elements:
                skipped_empty += 1
                continue
            if len(set(elements)) > cfg.ELEMENT_CAP:
                skipped_cap += 1  # cheap pre-filter (REST did this server-side)
                continue
            counts = {}
            for el in elements:
                counts[el] = counts.get(el, 0) + 1
            formula = " ".join(f"{el}{n}" for el, n in sorted(counts.items()))
        recs.append(_rec(
            source="OQMD",
            sid=str(e.get(k_id, "")) if k_id else "",
            formula=formula,
            ordering_grade="dft",
            e_form=_f(e.get(k_ef)) if k_ef else None,
            e_hull=_f(e.get(k_hull)) if k_hull else None,
        ))
    if skipped_cap or skipped_empty:
        log(f"OQMD snapshot: pre-filtered {skipped_cap} entries with "
            f">{cfg.ELEMENT_CAP} elements, {skipped_empty} without element lists")
    return recs


def _load_oqmd_rest(cfg, log):
    """OQMD via the public REST API (fallback; slow, supports paging).

    NOTE: the magnetization field name has varied across API versions. The
    loader inspects the first page and picks from OQMD_MOMENT_KEYS; if none is
    present, OQMD contributes formulas/energies only (moments come from MP/JARVIS).
    """
    import requests  # lazy

    OQMD_MOMENT_KEYS = ["magnetization", "magnetic_moment", "magmom"]
    base = "https://oqmd.org/oqmdapi/formationenergy"
    fields = "name,entry_id,ntypes,natoms,delta_e,stability"
    recs, offset, page_i, mom_key = [], 0, 0, None
    while True:
        params = {"fields": fields, "filter": f"ntypes<{cfg.ELEMENT_CAP + 1}",
                  "limit": cfg.OQMD_PAGE, "offset": offset, "format": "json"}
        try:
            r = requests.get(base, params=params, timeout=120)
            r.raise_for_status()
            payload = r.json()
        except Exception as exc:  # noqa: BLE001
            log(f"OQMD: stopping at offset {offset} ({exc})")
            break
        rows = payload.get("data", payload if isinstance(payload, list) else [])
        if not rows:
            break
        if page_i == 0:
            keys = set(rows[0].keys())
            mom_key = next((k for k in OQMD_MOMENT_KEYS if k in keys), None)
            log(f"OQMD: first-page keys = {sorted(keys)}; moment key -> {mom_key}")
        for row in rows:
            recs.append(_rec(
                source="OQMD",
                sid=str(row.get("entry_id", "")),
                formula=str(row.get("name", "") or ""),
                ordering_grade="dft",
                moment_atom=_f(row.get(mom_key)) if mom_key else None,
                e_form=_f(row.get("delta_e")),
                e_hull=_f(row.get("stability")),
            ))
        offset += cfg.OQMD_PAGE
        page_i += 1
        if cfg.OQMD_MAX_PAGES and page_i >= cfg.OQMD_MAX_PAGES:
            break
        time.sleep(0.3)
    return recs


# ==================================================================== AFLOW
def load_aflow(cfg, log):
    """AFLOW via AFLUX (best-effort; catalog restricted for tractability).

    spin_atom is uB per atom. Off by default in DEFAULT_SOURCES.
    """
    import requests  # lazy

    recs, k = [], 1
    while True:
        q = (f"compound,nspecies(*{cfg.ELEMENT_CAP}),spin_atom,natoms,"
             f"enthalpy_formation_atom,$catalog({cfg.AFLOW_CATALOG}),"
             f"$paging({k},1000),format(json)")
        try:
            r = requests.get("https://aflow.org/API/aflux/?" + q, timeout=180)
            r.raise_for_status()
            rows = r.json()
        except Exception as exc:  # noqa: BLE001
            log(f"AFLOW: stopping at page {k} ({exc})")
            break
        if not rows:
            break
        for row in rows:
            recs.append(_rec(
                source="AFLOW",
                sid=str(row.get("auid", "")),
                formula=str(row.get("compound", "") or ""),
                ordering_grade="dft",
                moment_atom=_f(row.get("spin_atom")),
                e_form=_f(row.get("enthalpy_formation_atom")),
            ))
        k += 1
        time.sleep(0.3)
    log(f"AFLOW: {len(recs)} raw records")
    return recs


# ==================================================================== NEMAD
_FORMULA_COLS = ["formula", "chemical formula", "chemical_formula",
                 "material_name", "compound_name", "composition",
                 "material", "compound", "name"]
_TC_COLS = ["curie temperature", "curie_temperature", "curie temperature (k)",
            "tc", "t_c", "tc (k)", "curie"]
_TN_COLS = ["neel temperature", "neel_temperature", "néel temperature", "tn",
            "t_n", "tn (k)", "neel"]
_ORD_COLS = ["type", "magnetic type", "magnetic_type", "magnetic order",
             "magnetic_order", "ordering", "classification", "label",
             "magnetic classification", "material type"]


def _find_col(cols, candidates):
    low = {c.lower().strip(): c for c in cols}
    for cand in candidates:
        if cand in low:
            return low[cand]
    for cand in candidates:  # loose contains-match
        for lc, orig in low.items():
            if cand in lc:
                return orig
    return None


def _formula_candidates(cols):
    """All columns matching the formula-name candidates, priority-ordered
    (exact matches first, then contains-matches)."""
    low = {c.lower().strip(): c for c in cols}
    ordered, seen = [], set()
    for cand in _FORMULA_COLS:
        if cand in low and low[cand] not in seen:
            ordered.append(low[cand])
            seen.add(low[cand])
    for cand in _FORMULA_COLS:
        for lc, orig in low.items():
            if cand in lc and orig not in seen:
                ordered.append(orig)
                seen.add(orig)
    return ordered


def _parse_rate(series):
    """Fraction of a sample of values that parse as chemical compositions."""
    import warnings
    from pymatgen.core import Composition
    vals = [str(v).strip() for v in series.dropna().head(80)]
    vals = [v for v in vals if v][:40]
    if not vals:
        return 0.0
    ok = 0
    for v in vals:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if len(Composition(v)) > 0:
                    ok += 1
        except Exception:  # noqa: BLE001
            pass
    return ok / len(vals)


def _pick_formula_col(df, log, fname):
    """Choose the formula column by NAME + CONTENT: a candidate only wins if
    at least half of a sample of its values parse as compositions. Prevents
    silently ingesting a wrong column (e.g. 'Material_Density')."""
    for col in _formula_candidates(df.columns):
        r = _parse_rate(df[col])
        if r >= 0.5:
            log(f"{fname}: formula column '{col}' (sample parse rate {r:.0%})")
            return col
        log(f"{fname}: rejected formula candidate '{col}' (parse rate {r:.0%})")
    log(f"{fname}: NO usable formula column. Columns present: {list(df.columns)}")
    return None


def load_nemad(cfg, log):
    """NEMAD from local CSV exports: put nemad*.csv under data/raw/.

    Download from https://www.nemad.org (magnetic-materials and, optionally,
    anisotropy collections). Columns are auto-detected; the chosen mapping is
    logged — check it on first run. Experimental-grade ordering labels.
    """
    import pandas as pd  # lazy

    paths = sorted(glob.glob(os.path.join(cfg.RAW_DIR, "nemad*.csv")))
    if not paths:
        log("NEMAD: no data/raw/nemad*.csv found — skipping (download from nemad.org)")
        return []
    recs = []
    for p in paths:
        df = pd.read_csv(p, low_memory=False)
        fname = f"NEMAD {os.path.basename(p)}"
        fcol = _pick_formula_col(df, log, fname)
        tccol = _find_col(df.columns, _TC_COLS)
        tncol = _find_col(df.columns, _TN_COLS)
        ocol = _find_col(df.columns, _ORD_COLS)
        log(f"{fname}: formula={fcol!r} tc={tccol!r} "
            f"tn={tncol!r} ordering={ocol!r} rows={len(df)}")
        if fcol is None:
            log(f"{fname}: no usable formula column — skipped")
            continue
        for i, row in df.iterrows():
            formula = str(row[fcol]) if row[fcol] == row[fcol] else ""
            if not formula.strip():
                continue
            tc = parse_temperature(row[tccol]) if tccol else None
            tn = parse_temperature(row[tncol]) if tncol else None
            ordering, note = None, ""
            if ocol is not None:
                ordering = norm_ordering(row[ocol])
            if ordering is None and tc is not None and tn is None:
                ordering, note = "FM", "nemad_ordering_inferred_from_tc"
            if ordering is None and tn is not None and tc is None:
                ordering, note = "AFM", "nemad_ordering_inferred_from_tn"
            recs.append(_rec(source="NEMAD", sid=f"{os.path.basename(p)}:{i}",
                             formula=formula, ordering=ordering,
                             ordering_grade="exp" if ordering else None,
                             tc=tc, tn=tn, note=note))
    log(f"NEMAD: {len(recs)} raw records")
    return recs


# ================================================================= MAGNDATA
def load_magndata(cfg, log):
    """MAGNDATA from data/raw/magndata.csv as produced by fetch_magndata.py
    (v1.6+ schema: label, formula, ordering, ordering_page, ordering_mcif,
    net_uB_per_magatom, transition_temperature_K, incommensurate, msg, url).
    Gold-standard experimental orderings (top of ORDERING_RANK). Rules:

      - COMMENSURATE rows: ordering used as experimental evidence;
        transition T -> tc for FM/FiM, tn for AFM.
      - INCOMMENSURATE rows (label 1.*): ordering NOT used (modulated
        structures; the fetcher's classification is advisory there) — loaded
        for temperature metadata only, note-tagged.
      - net_uB_per_magatom is NOT fed into the merge: the pipeline's moment
        columns keep DFT semantics (JARVIS > MP); the experimental net moment
        stays available in the raw CSV if ever needed.

    Legacy CSVs without the fetcher columns fall back to generic detection."""
    import csv as _csv

    p = os.path.join(cfg.RAW_DIR, "magndata.csv")
    if not os.path.exists(p):
        log("MAGNDATA: no data/raw/magndata.csv — skipping "
            "(run fetch_magndata.py, or use a maintainer dump)")
        return []
    with open(p, newline="", encoding="utf-8") as fh:
        rows = list(_csv.DictReader(fh))
    if not rows:
        log("MAGNDATA: magndata.csv is empty — skipping")
        return []
    if not {"label", "formula", "ordering", "incommensurate"} <= set(rows[0]):
        return _load_magndata_legacy(cfg, log, p)

    recs, n_noformula, n_incomm = [], 0, 0
    for row in rows:
        formula = (row.get("formula") or "").strip()
        if not formula:
            n_noformula += 1
            continue
        ordering = norm_ordering(row.get("ordering"))
        T = _f(row.get("transition_temperature_K"))
        tc = T if (ordering in ("FM", "FiM") and T) else None
        tn = T if (ordering == "AFM" and T) else None
        if (row.get("incommensurate") or "0").strip() == "1":
            n_incomm += 1
            recs.append(_rec(source="MAGNDATA", sid=str(row.get("label", "")),
                             formula=formula, ordering=None,
                             ordering_grade=None, tc=tc, tn=tn,
                             note="magndata_incommensurate_ordering_not_used"))
        else:
            recs.append(_rec(source="MAGNDATA", sid=str(row.get("label", "")),
                             formula=formula, ordering=ordering,
                             ordering_grade="exp" if ordering else None,
                             tc=tc, tn=tn))
    log(f"MAGNDATA: {len(recs)} raw records "
        f"({n_incomm} incommensurate -> ordering withheld; "
        f"{n_noformula} rows without formula skipped)")
    return recs


def _load_magndata_legacy(cfg, log, p):
    """Pre-fetcher CSVs (columns: formula, ordering) via generic detection."""
    import pandas as pd  # lazy

    df = pd.read_csv(p, low_memory=False)
    fcol = _pick_formula_col(df, log, "MAGNDATA magndata.csv (legacy)")
    ocol = _find_col(df.columns, _ORD_COLS)
    if fcol is None:
        return []
    recs = []
    for i, row in df.iterrows():
        ordering = norm_ordering(row[ocol]) if ocol else None
        if ordering is None:
            continue
        recs.append(_rec(source="MAGNDATA", sid=f"magndata:{i}",
                         formula=str(row[fcol]), ordering=ordering,
                         ordering_grade="exp"))
    log(f"MAGNDATA (legacy format): {len(recs)} raw records")
    return recs


# ============================================================== curated Tc
def load_curated(cfg, log):
    """Curated experimental Curie-temperature set.

    Expected file: data/raw/curated_tc.csv with columns formula, Tc (K).
    All entries are ferromagnets by construction -> ordering FM, grade exp.

    Where to get one (the Nelson-Sanvito 2019 set itself was never made
    public - no data-availability statement; proprietary sources):
      - github.com/malaei/Magnetic_data (FM folder): ~2,500 DOI-referenced
        experimental Tc values (arXiv:2509.17464). Recommended.
      - github.com/StefanoSanvitoGroup/BERT-PSIE-TC (Tc_dataset.csv):
        BERT-extracted from literature (noisier; tag accordingly).
    """
    import pandas as pd  # lazy

    p = os.path.join(cfg.RAW_DIR, "curated_tc.csv")
    if not os.path.exists(p):
        log("CURATED: no data/raw/curated_tc.csv — skipping")
        return []
    df = pd.read_csv(p, low_memory=False)
    fcol = _pick_formula_col(df, log, "CURATED curated_tc.csv")
    tccol = _find_col(df.columns, _TC_COLS)
    if fcol is None:
        return []
    recs = []
    for i, row in df.iterrows():
        tc = parse_temperature(row[tccol]) if tccol else None
        recs.append(_rec(source="CURATED", sid=f"curated:{i}",
                         formula=str(row[fcol]), ordering="FM",
                         ordering_grade="exp", tc=tc))
    log(f"CURATED: {len(recs)} raw records")
    return recs


LOADERS = {
    "mp": load_mp,
    "jarvis": load_jarvis,
    "oqmd": load_oqmd,
    "aflow": load_aflow,
    "nemad": load_nemad,
    "magndata": load_magndata,
    "curated": load_curated,
}
