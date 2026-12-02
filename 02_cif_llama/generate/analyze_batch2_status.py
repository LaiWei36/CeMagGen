"""Batch-2 status from the files copied back into batch2_logs/ (stdlib only).

Inputs (the status files of the run):
    batch2_logs/slurm-<job>_<task>.out          every batch-2 log, all job ids
    batch2_logs/batch2_sacct_<date>.txt         sacct -P (JobID,JobName,State,ExitCode,Elapsed,Start,End,NodeList)
    batch2_logs/batch2_squeue_<date>.txt        squeue -r (JOBID ARRAY_TASK_ID NAME STATE TIME REASON)
    batch2_logs/batch2_jsonl_wc_<date>.txt      wc -l batch2_out/shard_*/*_cifs.jsonl
    batch2_cfg_NNN.py                           expected structures per formula (N_PER_CELL x cells)

Usage:  python analyze_batch2_status.py 2026-09-23
Prints: scheduler summary, disk completeness per shard and per formula, the
latest log's verdict for every short shard (OOM / TIMEOUT / other), resume
consistency of resubmitted shards, timing, and the resubmit line.
"""
import importlib.util
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "batch2_logs"
DATE = sys.argv[1] if len(sys.argv) > 1 else "2026-09-23"
NSHARDS = 200
JOB_NAME = "cif_batch2"


def load_cfg(k):
    p = ROOT / f"batch2_cfg_{k:03d}.py"
    spec = importlib.util.spec_from_file_location(f"batch2_cfg_{k:03d}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def elapsed_s(t):
    d = 0
    if "-" in t:
        d, t = t.split("-")
        d = int(d)
    h, m, s = (int(x) for x in t.split(":"))
    return d * 86400 + h * 3600 + m * 60 + s


# ---- expected counts -------------------------------------------------------
exp_shard, exp_formula, n_files = {}, {}, {}
for k in range(NSHARDS):
    cfg = load_cfg(k)
    per_f = {f: cfg.N_PER_CELL * len(cfg.Z_MAP[f]) for f in cfg.FORMULAS}
    exp_formula[k] = per_f
    exp_shard[k] = sum(per_f.values())
    n_files[k] = len(cfg.FORMULAS)
    doc = re.search(r"(\d+) structures", cfg.__doc__).group(1)
    assert int(doc) == exp_shard[k], (k, doc, exp_shard[k])
EXP_TOTAL = sum(exp_shard.values())

# ---- sacct ------------------------------------------------------------------
attempts = defaultdict(list)     # task -> [(jobid, state, exit, elapsed, start, end, node)]
other_jobs = defaultdict(Counter)
for line in (LOGS / f"batch2_sacct_{DATE}.txt").read_text().splitlines()[1:]:
    jid, name, state, ex, el, st, en, node = line.split("|")
    m = re.fullmatch(r"(\d+)_(\d+)", jid)
    if name == JOB_NAME and m:
        attempts[int(m.group(2))].append((int(m.group(1)), state, ex, el, st, en, node))
    elif name == JOB_NAME:
        other_jobs[name][f"{jid} {state}"] += 1   # unsplit pending range, if any
    else:
        other_jobs[name][state.split()[0]] += 1
latest = {k: max(v) for k, v in attempts.items()}          # highest job id = latest attempt
state_counts = Counter(v[1].split()[0] for v in latest.values())

# ---- squeue -----------------------------------------------------------------
queued = set()
for line in (LOGS / f"batch2_squeue_{DATE}.txt").read_text().splitlines()[1:]:
    parts = line.split()
    if len(parts) >= 3 and parts[2] == JOB_NAME and parts[1].isdigit():
        queued.add(int(parts[1]))

# ---- wc ---------------------------------------------------------------------
act_formula = defaultdict(dict)
for line in (LOGS / f"batch2_jsonl_wc_{DATE}.txt").read_text().splitlines():
    n, path = line.split()
    if path == "total":
        continue
    m = re.search(r"shard_(\d{3})/(.+)_cifs\.jsonl$", path)
    act_formula[int(m.group(1))][m.group(2)] = int(n)
act_shard = {k: sum(act_formula.get(k, {}).values()) for k in range(NSHARDS)}
ACT_TOTAL = sum(act_shard.values())

# ---- logs -------------------------------------------------------------------
RE_RESUME = re.compile(r"--resume: (\d+) structures already in .*?, (\d+) work items skipped")
RE_TOTAL = re.compile(r"Total structures to generate: (\d+)")
RE_PROG = re.compile(r"\[(\d+)/(\d+)\] done")
RE_DONE = re.compile(r"=== shard (\d{3}) done: (\d+) JSONL files")


def read_log(path):
    txt = path.read_text(errors="replace")
    info = {"path": path.name, "resume": None, "total": None, "prog": None, "done": None, "verdict": None}
    m = RE_RESUME.search(txt)
    if m:
        info["resume"] = (int(m.group(1)), int(m.group(2)))
    m = RE_TOTAL.search(txt)
    if m:
        info["total"] = int(m.group(1))
    progs = RE_PROG.findall(txt)
    if progs:
        info["prog"] = (int(progs[-1][0]), int(progs[-1][1]))
    m = RE_DONE.search(txt)
    if m:
        info["done"] = int(m.group(2))
    if info["done"] is not None:
        info["verdict"] = "DONE"
    elif "OutOfMemoryError" in txt or "CUDA out of memory" in txt:
        info["verdict"] = "OOM"
    elif "DUE TO TIME LIMIT" in txt:
        info["verdict"] = "TIMEOUT"
    elif "CANCELLED" in txt:
        info["verdict"] = "CANCELLED"
    elif "Traceback" in txt:
        info["verdict"] = "PYTHON-ERROR"
    else:
        info["verdict"] = "NO-END-MARKER"
    return info


logs_by_task = defaultdict(list)   # task -> [(jobid, info)]
for p in LOGS.glob("slurm-*_*.out"):
    m = re.fullmatch(r"slurm-(\d+)_(\d+)\.out", p.name)
    if m:
        logs_by_task[int(m.group(2))].append((int(m.group(1)), read_log(p)))
for k in logs_by_task:
    logs_by_task[k].sort()

# ---- report -----------------------------------------------------------------
print(f"=== batch 2 status from batch2_logs/ files dated {DATE} ===\n")
print("Scheduler (latest attempt per task, sacct):")
for s, n in sorted(state_counts.items()):
    print(f"   {s:<12} {n}")
print(f"   tasks with a record: {len(latest)} of {NSHARDS}; attempts in all: {sum(len(v) for v in attempts.values())}")
print(f"   still queued or running now (squeue): {sorted(queued) if queued else 'none'}")
if other_jobs:
    print("   other jobs in the sacct window (not this batch):")
    for name, c in sorted(other_jobs.items()):
        print(f"      {name}: " + ", ".join(f"{s} x{n}" for s, n in sorted(c.items())))
print()

short = {k for k in range(NSHARDS) if act_shard[k] < exp_shard[k]}
over = {k for k in range(NSHARDS) if act_shard[k] > exp_shard[k]}
complete = [k for k in range(NSHARDS) if act_shard[k] == exp_shard[k]]
print("Disk (wc -l of every formula JSONL against the config counts):")
print(f"   lines on disk {ACT_TOTAL:,} of {EXP_TOTAL:,} expected  ({ACT_TOTAL / EXP_TOTAL:.2%}); missing {EXP_TOTAL - ACT_TOTAL:,}")
print(f"   shards complete {len(complete)}, short {len(short)}, over {len(over)}")
missing_files = {k: n_files[k] - len(act_formula.get(k, {})) for k in range(NSHARDS) if len(act_formula.get(k, {})) != n_files[k]}
if missing_files:
    print(f"   shards with missing formula files: {missing_files}")
bad_formula = [(k, f, act_formula[k].get(f, 0), e) for k in complete for f, e in exp_formula[k].items() if act_formula[k].get(f, 0) != e]
print(f"   per-formula mismatches inside complete shards: {bad_formula if bad_formula else 'none'}")
print()

print("Consistency (scheduler against disk):")
comp_short = sorted(k for k in short if k in latest and latest[k][1].startswith("COMPLETED"))
print(f"   latest attempt COMPLETED but short on disk: {comp_short if comp_short else 'none'}")
short_ok = sorted(k for k in short if k in latest and latest[k][1].startswith(("RUNNING", "PENDING")))
print(f"   short but still running or pending: {short_ok if short_ok else 'none'}")
no_rec = sorted(k for k in range(NSHARDS) if k not in latest)
print(f"   tasks without any sacct record: {no_rec if no_rec else 'none'}")
print()

print("Short shards (latest attempt, latest log):")
print(f"   {'task':>4} {'on disk':>8} {'expected':>8} {'missing':>7}  {'job':>8} {'state':<11} {'exit':<5} {'elapsed':>9}  verdict        last progress      resume line")
for k in sorted(short):
    jid, state, ex, el, st, en, node = latest.get(k, (0, "no record", "", "", "", "", ""))
    lg = logs_by_task[k][-1][1] if logs_by_task.get(k) else None
    verdict = lg["verdict"] if lg else "no log"
    prog = f"{lg['prog'][0]}/{lg['prog'][1]}" if lg and lg["prog"] else "-"
    res = f"{lg['resume'][0]} on disk, {lg['resume'][1]} skipped" if lg and lg["resume"] else "-"
    print(f"   {k:>4} {act_shard[k]:>8} {exp_shard[k]:>8} {exp_shard[k] - act_shard[k]:>7}  {jid:>8} {state.split()[0]:<11} {ex:<5} {el:>9}  {verdict:<14} {prog:<18} {res}")
print()

print("Resubmitted tasks (more than one attempt), all attempts:")
for k in sorted(k for k, v in attempts.items() if len(v) > 1):
    for jid, state, ex, el, st, en, node in sorted(attempts[k]):
        lg = next((i for j, i in logs_by_task.get(k, []) if j == jid), None)
        v = lg["verdict"] if lg else "no log"
        res = f"resume {lg['resume'][0]}/{lg['resume'][1]}" if lg and lg["resume"] else ""
        tot = f"to do {lg['total']}" if lg and lg["total"] is not None else ""
        prog = f"{lg['prog'][0]}/{lg['prog'][1]}" if lg and lg["prog"] else ""
        print(f"   task {k:>3} job {jid} {state.split()[0]:<10} exit {ex:<4} {el:>9} {node:<8} {v:<13} {res:<22} {tot:<12} {prog}")
    print(f"           disk now {act_shard[k]} of {exp_shard[k]}")
print()

verdict_counts = Counter()
for k in range(NSHARDS):
    for jid, info in logs_by_task.get(k, []):
        verdict_counts[info["verdict"]] += 1
print(f"Log verdicts over all {sum(verdict_counts.values())} logs: " + ", ".join(f"{v} x{n}" for v, n in sorted(verdict_counts.items())))
print()

print("Timing of COMPLETED attempts (sacct Elapsed):")
for label, jobs in (("original job 22122469 (batch 32)", {22122469}), ("resubmissions (batch 16)", None)):
    xs = [elapsed_s(el) for k, v in attempts.items() for jid, state, ex, el, *_ in v
          if state.startswith("COMPLETED") and ((jid in jobs) if jobs else jid != 22122469)]
    if xs:
        print(f"   {label}: n={len(xs)}, mean {sum(xs) / len(xs) / 3600:.2f} h, min {min(xs) / 3600:.2f} h, max {max(xs) / 3600:.2f} h")
print()

resubmit = sorted(k for k in short if k not in queued)
ids = ",".join(str(k) for k in resubmit)
print("Resubmit (short and not queued):")
print(f"   {len(resubmit)} shards, {sum(exp_shard[k] - act_shard[k] for k in resubmit):,} structures to generate")
print(f"   BATCH_SIZE=16 sbatch --array={ids} gen_batch2.slurm" if resubmit else "   nothing to resubmit")
