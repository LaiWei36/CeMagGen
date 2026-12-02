"""formatcheck_june.py -- held-out format check with the deployed (June) CIF-LLaMA weights,
scored the way the batch was scored (decisions of 2026-10-05: A = the batch's sampling
settings, B = the multiplicity-checked reader, then the four validity criteria, plus the
cell-range check).

Two subcommands, run by formatcheck_june_score.slurm (pandas not needed, stdlib only):

  convert    the generator's records {"id": "test-<line>-<cellcomp>-sample-00", "cif": "...//n..."}
             -> {"material_id": <id>, "cif": <CIF text with real newlines>}, the record form that
             cif_read_repair.py and is_valid_paper.py read (the batch's form). Checks that every
             prompt line 1..N appears exactly once and that each file starts with its prompt.
  summarize  joins the reader's report (one row per generated file = the denominators) and the
             validity verdicts (one row per resolved file), adds the cell-range check, and writes
             one row per file plus a summary with rates over ALL generated files, by prompted
             cell size.

Usage (cluster, from structure_generation/; see the slurm file):
  python formatcheck_june.py convert   --in-glob 'formatcheck_june/generated.rank0*.jsonl' \
         --expect 35000 --out formatcheck_june/score/heldout_cifs.jsonl
  python formatcheck_june.py summarize --converted formatcheck_june/score/heldout_cifs.jsonl \
         --report formatcheck_june/score/repair_report.csv --verdicts formatcheck_june/score/verdicts.csv \
         --out-csv formatcheck_june_results.csv --out-summary formatcheck_june_summary.txt
"""
import argparse
import csv
import glob
import json
import re
import sys
from collections import Counter, OrderedDict

ID_RE = re.compile(r"^test-(\d+)-(.+)-sample-(\d+)$")
EL_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
CELL_RE = {k: re.compile(r"^\s*_cell_" + k + r"\s+([-+0-9.eE]+)", re.M)
           for k in ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")}
END = "<|end_of_cif|>"
# Size bins of the batch (Table tab:batch-size), plus the cells outside the batch window.
BINS = [(1, 3, "1-3"), (4, 20, "4-20"), (21, 40, "21-40"), (41, 60, "41-60"), (61, 80, "61-80"),
        (81, 100, "81-100"), (101, 112, "101-112"), (113, 10 ** 9, ">112")]
VERDICTS = ["valid", "formula", "multiplicity", "bond_length", "space_group", "error", "postprocess_error"]


def cell_atoms(cellcomp):
    return sum(int(n) if n else 1 for _, n in EL_RE.findall(cellcomp))


def size_bin(n):
    for lo, hi, name in BINS:
        if lo <= n <= hi:
            return name
    return "none"


def cell_range_ok(cif):
    """January's is_sensible on the written cell: lengths 0.5-1000 A, angles 10-170 degrees.
    Read from the text, so it is defined for every file, resolved or not."""
    v = {}
    for k, rx in CELL_RE.items():
        m = rx.search(cif)
        if not m:
            return False
        try:
            v[k] = float(m.group(1))
        except ValueError:
            return False
    lengths = (v["length_a"], v["length_b"], v["length_c"])
    angles = (v["angle_alpha"], v["angle_beta"], v["angle_gamma"])
    return all(0.5 <= x <= 1000.0 for x in lengths) and all(10.0 <= x <= 170.0 for x in angles)


def cmd_convert(a):
    files = sorted(glob.glob(a.in_glob))
    if not files:
        sys.exit(f"no input files match {a.in_glob}")
    seen = {}
    n_in = n_dup = n_badid = n_noprompt = 0
    with open(a.out, "w", encoding="utf-8") as out:
        for f in files:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    n_in += 1
                    rec = json.loads(line)
                    gid = rec.get("id", "")
                    m = ID_RE.match(gid)
                    if not m:
                        n_badid += 1
                        continue
                    ln = int(m.group(1))
                    if ln in seen:
                        n_dup += 1
                        continue
                    seen[ln] = gid
                    cif = rec.get("cif", "").replace("\r\n", "\n").replace("//n", "\n").replace("\\n", "\n")
                    cif = cif.replace(END, "").strip() + "\n"
                    if not cif.startswith("data_" + m.group(2)):
                        n_noprompt += 1
                    out.write(json.dumps({"material_id": gid, "cif": cif}) + "\n")
    missing = [i for i in range(1, a.expect + 1) if i not in seen] if a.expect else []
    extra = [i for i in seen if a.expect and not 1 <= i <= a.expect]
    print(f"input files {len(files)} | records read {n_in} | written {len(seen)} | duplicate lines dropped {n_dup} "
          f"| unreadable ids {n_badid} | files not starting with their prompt {n_noprompt}")
    if a.expect:
        print(f"expected prompt lines 1..{a.expect}: missing {len(missing)}"
              + (f" (first {missing[:10]})" if missing else "") + f" | outside the range {len(extra)}")
        if missing or extra or n_badid:
            sys.exit("STOP: the generated set is not exactly lines 1..N; resubmit the missing ranks first")


def read_csv(path, key="material_id"):
    with open(path, newline="", encoding="utf-8") as fh:
        return {r[key]: r for r in csv.DictReader(fh)}


def pct(k, n):
    return f"{100.0 * k / n:6.2f}%" if n else "   n/a"


def cmd_summarize(a):
    conv = OrderedDict()
    with open(a.converted, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                conv[d["material_id"]] = d["cif"]
    rep = read_csv(a.report)
    ver = read_csv(a.verdicts)
    if set(rep) != set(conv):
        sys.exit(f"STOP: repair report has {len(rep)} rows for {len(conv)} files (ids differ)")
    rows = []
    for gid, cif in conv.items():
        m = ID_RE.match(gid)
        cc = m.group(2)
        r = rep[gid]
        resolved = str(r.get("resolved", "")).strip().lower() == "true"
        v = ver.get(gid)
        verdict = v["reason"] if v else ("not_repaired" if not resolved else "missing_verdict")
        rows.append({"material_id": gid, "truth_line": int(m.group(1)), "cellcomp": cc,
                     "cell_atoms": cell_atoms(cc), "size_bin": size_bin(cell_atoms(cc)),
                     "space_group": r.get("space_group", ""), "resolved": resolved, "verdict": verdict,
                     "bond_length_score": v.get("bond_length_score", "") if v else "",
                     "cell_range_ok": cell_range_ok(cif)})
    n_missing_verdict = sum(1 for x in rows if x["verdict"] == "missing_verdict")
    if n_missing_verdict:
        sys.exit(f"STOP: {n_missing_verdict} resolved files have no validity verdict")
    with open(a.out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    L = []
    N = len(rows)
    res = [x for x in rows if x["resolved"]]
    val = [x for x in rows if x["verdict"] == "valid"]
    L.append("Held-out format check, deployed CIF-LLaMA weights (June 2026 merge)")
    L.append(f"prompts: test.txt lines 1..{N}, one structure each; sampling as the batch (T 0.8, top-p 0.90, "
             "top-k 50, repetition penalty 1.05, 4,096 new tokens)")
    L.append(f"files generated                  {N:7d}")
    L.append(f"resolved by the reader           {len(res):7d}  {pct(len(res), N)} of all files")
    L.append(f"flagged by the reader            {N - len(res):7d}  {pct(N - len(res), N)}")
    vc = Counter(x["verdict"] for x in res)
    L.append("verdicts of the resolved files, at the first criterion failed (as in the batch):")
    for k in VERDICTS:
        L.append(f"   {k:18s} {vc.get(k, 0):7d}  {pct(vc.get(k, 0), N)} of all files")
    other = sum(c for k, c in vc.items() if k not in VERDICTS)
    if other:
        L.append(f"   {'other':18s} {other:7d}")
    cr = sum(1 for x in rows if x["cell_range_ok"])
    L.append(f"cell-range check passed          {cr:7d}  {pct(cr, N)} of all files")
    vcr = sum(1 for x in val if x["cell_range_ok"])
    L.append(f"valid AND cell range             {vcr:7d}  {pct(vcr, N)} of all files")
    L.append(f"valid                            {len(val):7d}  {pct(len(val), N)} of all files")
    L.append("")
    L.append("by prompted cell size (atoms); rates over all files of the bin")
    L.append(f"   {'bin':8s} {'files':>7s} {'resolved':>9s} {'valid':>8s} {'bond fail':>10s} {'cell range':>11s}")
    for _, _, name in BINS:
        sub = [x for x in rows if x["size_bin"] == name]
        if not sub:
            continue
        n = len(sub)
        L.append(f"   {name:8s} {n:7d} {pct(sum(x['resolved'] for x in sub), n):>9s} "
                 f"{pct(sum(x['verdict'] == 'valid' for x in sub), n):>8s} "
                 f"{pct(sum(x['verdict'] == 'bond_length' for x in sub), n):>10s} "
                 f"{pct(sum(x['cell_range_ok'] for x in sub), n):>11s}")
    win = [x for x in rows if 4 <= x["cell_atoms"] <= 112]
    L.append(f"   inside the batch window 4-112 atoms: {len(win)} files, valid {pct(sum(x['verdict'] == 'valid' for x in win), len(win))}")
    text = "\n".join(L) + "\n"
    with open(a.out_summary, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--in-glob", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--expect", type=int, default=0, help="prompt lines 1..N that must each appear once (0 = no check)")
    s = sub.add_parser("summarize")
    s.add_argument("--converted", required=True)
    s.add_argument("--report", required=True)
    s.add_argument("--verdicts", required=True)
    s.add_argument("--out-csv", required=True)
    s.add_argument("--out-summary", required=True)
    a = ap.parse_args()
    cmd_convert(a) if a.cmd == "convert" else cmd_summarize(a)


if __name__ == "__main__":
    main()
