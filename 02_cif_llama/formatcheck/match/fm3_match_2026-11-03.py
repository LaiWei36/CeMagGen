"""fm3_match_2026-11-03.py -- compare each format-check output with its own test CIF.

For every line k of work/pairs_2026-11-03.jsonl.gz (written by fm2):

  generated structure  the multiplicity-checked reader (CIF_LLaMA/structure_generation/
                       cif_read_repair.py, 0.02 A, coordinates written at 5 decimals) repairs the
                       generated CIF, and the same reader rebuilds the structure from the repaired
                       CIF (strict: only a resolved CIF yields a structure). This is the scoring
                       path of formatcheck_june_score.slurm. Cross-check: the atom count of the
                       repaired CIF parsed the way compare_to_prototype.py parses it
                       (calculate_cif_similarity.parse_structure, pymatgen after removing the
                       identity-only operator loop).
  reference structure  the test CIF, from the CrystaLLM corpus, has the generated CIFs' format
                       (identity-only operator loop, 4-decimal coordinates; fm2 log), so it is
                       rebuilt with the same reader. Rule: the reader's structure if it resolves
                       to the atom count of the data_ header; else the normalized pymatgen parse
                       if that has the header's atom count; else no reference. The pymatgen parse
                       and the plain pymatgen parse (operator loop kept) are recorded for every
                       line, so the log can say how each parser fares on the test CIFs.
  comparison           pymatgen StructureMatcher at the tolerances of the structure-type
                       comparison of Methods 2.2.5 (the defaults, as in compare_to_prototype.py):
                       ltol 0.2, stol 0.3, angle_tol 5, primitive_cell True, scale True,
                       attempt_supercell False, SpeciesComparator, no species mapping (the
                       species are the same here). fit(reference, generated) is the verdict; for
                       a match the normalized RMS displacement is get_rms_dist's first value.

Each line runs in a worker process with a wall-clock budget (--timeout, seconds). A worker
that exceeds it is terminated and replaced, and the line is recorded as a timeout with whatever
stage it had reached. Output: one JSON record per line, appended to --out (resumable: lines
already recorded are skipped unless --retry-timeouts). The analysis is fm4.

Run: python -I -B fm3_match_2026-11-03.py [--workers 12] [--timeout 600] > fm3_match_2026-11-03.log
Test: python -I -B fm3_match_2026-11-03.py --subset largest:40 --out work/match_test_2026-11-03.jsonl
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gzip
import importlib.util
import json
import random
import re
import sys
import time
import warnings
from collections import deque

ROOT = "<path to the project tree>"
READER_PY = ROOT + "/CIF_LLaMA/structure_generation/cif_read_repair.py"
CCS_PY = ROOT + "/CIF_LLaMA/scripts/calculate_cif_similarity.py"
HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = os.path.join(HERE, "work", "pairs_2026-11-03.jsonl.gz")
OUT = os.path.join(HERE, "work", "match_results_2026-11-03.jsonl")

MATCHER_KW = dict(ltol=0.2, stol=0.3, angle_tol=5.0, primitive_cell=True, scale=True,
                  attempt_supercell=False, allow_subset=False)
READER_TOL = 0.02
DECIMALS = 5
EL_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
SG_RE = re.compile(r"_symmetry_space_group_name_H-M\s+('([^']+)'|\"([^\"]+)\"|(\S+))")


def natoms(cellcomp):
    return sum(int(n) if n else 1 for _, n in EL_RE.findall(cellcomp))


def declared_sg(text):
    m = SG_RE.search(text or "")
    return next((g for g in (m.group(2), m.group(3), m.group(4)) if g), "") if m else ""


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------ worker
_W = {}


def _init_worker():
    warnings.simplefilter("ignore")
    _W["crr"] = load_module("cif_read_repair_fm3", READER_PY)
    _W["ccs"] = load_module("calculate_cif_similarity_fm3", CCS_PY)
    from pymatgen.core import Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher
    _W["Structure"] = Structure
    _W["sm"] = StructureMatcher(**MATCHER_KW)


def _err(e):
    return f"{type(e).__name__}: {e}"[:200]


def process(task):
    """Yields ('parsed' | 'fitted', line, partial record) and finally ('done', line, record)."""
    crr, ccs, Structure, sm = _W["crr"], _W["ccs"], _W["Structure"], _W["sm"]
    k = task["line"]
    hdr = natoms(task["cellcomp"])
    rec = {"line": k, "material_id": task["material_id"], "test_id": task["test_id"], "cell_atoms": hdr,
           "gen_sg": declared_sg(task["gen_cif"]), "test_sg": declared_sg(task["test_cif"])}
    t0 = time.perf_counter()

    gen = None
    try:
        repaired, rep = crr.repair_cif_text(task["gen_cif"], tol_ang=READER_TOL, decimals=DECIMALS,
                                            material_id=task["material_id"])
        rec["gen_resolved"] = bool(rep.resolved)
        rec["gen_reasons"] = "; ".join(rep.reasons)[:300]
        if repaired is not None:
            gen, rep2 = crr.read_generated_cif(repaired, tol_ang=READER_TOL, strict=True)
            rec["gen_reread_resolved"] = bool(rep2.resolved)
            if gen is not None:
                rec["gen_atoms"] = len(gen)
                rec["gen_formula"] = gen.composition.reduced_formula
            pm, err = ccs.parse_structure(repaired)
            rec["gen_pm_atoms"] = len(pm) if pm is not None else None
            rec["gen_pm_error"] = err or ""
    except Exception as e:
        gen = None
        rec["gen_error"] = _err(e)

    rs = None
    try:
        rs, trep = crr.read_generated_cif(task["test_cif"], tol_ang=READER_TOL, strict=True)
        rec["ref_reader_resolved"] = bool(trep.resolved)
        rec["ref_reader_atoms"] = len(rs) if rs is not None else None
        rec["ref_reader_reasons"] = "; ".join(trep.reasons)[:300]
    except Exception as e:
        rs = None
        rec["ref_reader_error"] = _err(e)
    pm, err = ccs.parse_structure(task["test_cif"])
    rec["ref_pm_atoms"] = len(pm) if pm is not None else None
    rec["ref_pm_error"] = err or ""
    try:
        plain = Structure.from_str(task["test_cif"], fmt="cif")
        rec["ref_plain_atoms"] = len(plain)
    except Exception as e:
        rec["ref_plain_atoms"] = None
        rec["ref_plain_error"] = _err(e)
    if rs is not None and len(rs) == hdr:
        ref, src = rs, "reader"
    elif pm is not None and len(pm) == hdr:
        ref, src = pm, "pymatgen"
    else:
        ref, src = None, "none"
    rec["ref_source"] = src
    rec["ref_formula"] = ref.composition.reduced_formula if ref is not None else ""
    rec["t_parse"] = round(time.perf_counter() - t0, 4)
    yield ("parsed", k, dict(rec))

    if gen is None or ref is None:
        rec["fit"] = None
        rec["fit_note"] = "no_generated_structure" if gen is None else "no_reference"
        yield ("done", k, rec)
        return
    gen.remove_oxidation_states()
    ref.remove_oxidation_states()
    t1 = time.perf_counter()
    try:
        rec["fit"] = bool(sm.fit(ref, gen))
        rec["fit_note"] = ""
    except Exception as e:
        rec["fit"] = None
        rec["fit_note"] = "fit_error:" + _err(e)
    rec["t_fit"] = round(time.perf_counter() - t1, 4)
    yield ("fitted", k, dict(rec))

    if rec["fit"]:
        t2 = time.perf_counter()
        try:
            r = sm.get_rms_dist(ref, gen)
            rec["rms"] = float(r[0]) if r is not None else None
            rec["max_dist"] = float(r[1]) if r is not None else None
        except Exception as e:
            rec["rms_note"] = "rms_error:" + _err(e)
        rec["t_rms"] = round(time.perf_counter() - t2, 4)
    yield ("done", k, rec)


def worker_main(conn):
    _init_worker()
    conn.send(("ready", None, None))
    while True:
        task = conn.recv()
        if task is None:
            break
        try:
            for msg in process(task):
                conn.send(msg)
        except Exception as e:
            conn.send(("done", task["line"], {"line": task["line"], "worker_error": _err(e)}))
    conn.close()


# ------------------------------------------------------------------------------------ main
def parse_subset(spec, tasks):
    if not spec:
        return tasks
    kind, _, rest = spec.partition(":")
    if kind == "largest":
        return sorted(tasks, key=lambda t: -natoms(t["cellcomp"]))[:int(rest)]
    if kind == "random":
        nn, _, seed = rest.partition(":")
        rng = random.Random(int(seed or 0))
        return rng.sample(tasks, int(nn))
    if kind == "lines":
        want = {int(x) for x in rest.split(",") if x}
        return [t for t in tasks if t["line"] in want]
    raise SystemExit(f"unknown --subset {spec!r}")


def main():
    import multiprocessing as mp
    from multiprocessing.connection import wait

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--timeout", type=float, default=600.0, help="wall-clock seconds per line")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--subset", default="", help="largest:N | random:N:seed | lines:k1,k2,...")
    ap.add_argument("--retry-timeouts", action="store_true")
    ap.add_argument("--serial", action="store_true", help="run in this process, no timeout (smoke test)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    out_path = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)

    with gzip.open(PAIRS, "rt", encoding="utf-8") as fh:
        tasks = [json.loads(x) for x in fh if x.strip()]
    print(f"pairs {len(tasks):,} from {PAIRS}")
    tasks = parse_subset(a.subset, tasks)
    done = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            for x in fh:
                if x.strip():
                    r = json.loads(x)
                    done[r["line"]] = r
    skip = {k for k, r in done.items() if not (a.retry_timeouts and r.get("timeout"))}
    tasks = [t for t in tasks if t["line"] not in skip]
    tasks.sort(key=lambda t: -natoms(t["cellcomp"]))
    print(f"to run {len(tasks):,} (already recorded and skipped {len(skip):,}); workers {a.workers}; "
          f"timeout {a.timeout:.0f} s per line; matcher {MATCHER_KW}; reader tol {READER_TOL} A, "
          f"decimals {DECIMALS}", flush=True)
    if not tasks:
        return
    if a.serial:
        _init_worker()
        with open(out_path, "a", encoding="utf-8") as fo:
            for t in tasks:
                t0 = time.time()
                for kind, k, rec in process(t):
                    pass
                fo.write(json.dumps(rec) + "\n")
                print(f"   line {k} {t['cellcomp']} ({rec['cell_atoms']} atoms): ref {rec.get('ref_source')}, "
                      f"fit {rec.get('fit')} {rec.get('fit_note', '')}, {time.time() - t0:.1f} s", flush=True)
        return

    ctx = mp.get_context("spawn")
    pending = deque(tasks)
    fo = open(out_path, "a", encoding="utf-8")

    class Slot:
        def __init__(self):
            self.conn, child = ctx.Pipe(duplex=True)
            self.proc = ctx.Process(target=worker_main, args=(child,), daemon=True)
            self.proc.start()
            child.close()
            self.ready = False
            self.task = None
            self.t0 = time.time()
            self.partial = None
            self.stage = "start"

        def assign(self):
            if pending:
                self.task = pending.popleft()
                self.partial = {"line": self.task["line"], "material_id": self.task["material_id"],
                                "cell_atoms": natoms(self.task["cellcomp"])}
                self.stage = "parse"
                self.t0 = time.time()
                self.conn.send(self.task)
            else:
                self.task = None
                try:
                    self.conn.send(None)
                except Exception:
                    pass

        def kill(self):
            try:
                self.proc.terminate()
                self.proc.join(10)
            except Exception:
                pass
            try:
                self.conn.close()
            except Exception:
                pass

    slots = [Slot() for _ in range(min(a.workers, len(tasks)))]
    n_done = n_timeout = n_crash = n_match = n_fit = 0
    t_start = last = time.time()
    total = len(tasks)

    def write(r):
        fo.write(json.dumps(r) + "\n")
        fo.flush()

    def replace(s):
        s.kill()
        slots[slots.index(s)] = Slot()

    while True:
        live = [s for s in slots if (not s.ready) or s.task is not None]
        if not live:
            break
        ready = wait([s.conn for s in live], timeout=1.0)
        for conn in ready:
            s = next(x for x in slots if x.conn is conn)
            try:
                kind, k, payload = conn.recv()
            except (EOFError, OSError):
                if not s.ready:
                    for x in slots:
                        x.kill()
                    raise SystemExit("a worker failed while starting; see its traceback above")
                if s.task is not None:
                    write(dict(s.partial, crash=True, crash_stage=s.stage))
                    n_crash += 1
                    n_done += 1
                replace(s)
                continue
            if kind == "ready":
                s.ready = True
                s.assign()
            elif kind in ("parsed", "fitted"):
                s.partial = payload
                s.stage = "fit" if kind == "parsed" else "rms"
            elif kind == "done":
                write(payload)
                n_done += 1
                if payload.get("fit") is not None:
                    n_fit += 1
                    n_match += bool(payload["fit"])
                s.assign()
        now = time.time()
        for s in list(slots):
            if not s.ready and now - s.t0 > 300:
                raise SystemExit("a worker did not start within 300 s")
            if s.task is not None and now - s.t0 > a.timeout:
                write(dict(s.partial, timeout=True, timeout_stage=s.stage, timeout_s=a.timeout))
                n_timeout += 1
                n_done += 1
                print(f"   timeout: line {s.task['line']} ({natoms(s.task['cellcomp'])} atoms, "
                      f"{s.task['cellcomp']}) at stage {s.stage}", flush=True)
                replace(s)
        if now - last > 60:
            last = now
            el = now - t_start
            print(f"[{time.strftime('%H:%M:%S')}] {n_done:,}/{total:,} lines in {el / 60:.1f} min; "
                  f"compared {n_fit:,}, matched {n_match:,}; timeouts {n_timeout}; crashes {n_crash}; "
                  f"ETA {(total - n_done) * el / max(n_done, 1) / 60:.1f} min", flush=True)
    for s in slots:
        s.kill()
    fo.close()
    el = time.time() - t_start
    print(f"finished {n_done:,} lines in {el / 60:.1f} min; compared {n_fit:,}, matched {n_match:,}; "
          f"timeouts {n_timeout}; crashes {n_crash}; results appended to {out_path}", flush=True)


if __name__ == "__main__":
    main()
