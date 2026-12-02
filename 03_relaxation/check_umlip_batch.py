"""check_umlip_batch.py -- progress of the batch relaxation (relax_batch_umlip.slurm): per shard, the rows written
against the valid ids expected, errors, converged, time; the scheduler's view of the latest attempt per task; the
list of incomplete shards in resubmittable form.

Usage (umlip env, from umlip_batch/ on a login node):
  python check_umlip_batch.py --ids magscreen_valid_ids_2026-10-10.csv --out ../batch2_score/umlip_relax [--job <id>] [--pot mace]
"""
import argparse
import csv
import io
import os.path as osp
import subprocess
import sys
from collections import Counter, defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--ids", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--job", default=None, help="array job id for the sacct view (optional)")
ap.add_argument("--pot", default="mace")
ap.add_argument("--shards", type=int, default=200)
a = ap.parse_args()

expected = Counter()
with io.open(a.ids, encoding="utf-8", newline="") as fh:
    for r in csv.DictReader(fh):
        expected[int(r["shard"])] += 1

def expand_task_ids(jid):
    """Array task ids of one sacct JobID: '123_7' -> [7]; the compressed pending form '123_[14-199%100]' or
    '123_[3,5-9]' -> every id in it (the %N concurrency suffix is dropped)."""
    if "_" not in jid:
        return []
    spec = jid.split("_", 1)[1].strip("[]").split("%")[0]
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        elif part.isdigit():
            out.append(int(part))
    return out


states = {}
if a.job:
    try:
        txt = subprocess.run(["sacct", "-j", a.job, "-X", "-P", "--noheader", "--format=JobID,State,Elapsed"],
                             capture_output=True, text=True, check=True).stdout
        for line in txt.splitlines():
            jid, state, el = line.split("|")[:3]
            for k in expand_task_ids(jid):
                if k not in states or states[k][0] not in ("RUNNING", "COMPLETED"):   # the latest attempt wins
                    states[k] = (state.split()[0], el)
    except Exception as e:  # noqa: BLE001
        print(f"(sacct not available: {e})")

tot_rows = tot_err = tot_conv = 0
tot_time = 0.0
incomplete, complete = [], []
print(f"{'shard':>5s} {'rows':>5s} {'/exp':>6s} {'err':>4s} {'conv':>5s} {'min':>7s} {'state':>10s} {'elapsed':>9s}")
for k in range(a.shards):
    tag = f"{k:03d}"
    p = osp.join(a.out, f"shard_{tag}", f"relax_{a.pot}_shard_{tag}.csv")
    rows = err = conv = 0
    t = 0.0
    if osp.exists(p):
        with io.open(p, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                rows += 1
                err += bool(r["error"])
                conv += r["converged"] == "True"
                try:
                    t += float(r["time_s"])
                except ValueError:
                    pass
    tot_rows += rows
    tot_err += err
    tot_conv += conv
    tot_time += t
    st, el = states.get(k, ("-", "-"))
    done = rows >= expected[k]
    (complete if done else incomplete).append(k)
    if not done or err:
        print(f"{tag:>5s} {rows:5d} {expected[k]:6d} {err:4d} {conv:5d} {t/60:7.1f} {st:>10s} {el:>9s}")
print(f"\ncomplete shards {len(complete)} of {a.shards}; rows {tot_rows:,} of {sum(expected.values()):,}; errors {tot_err}; "
      f"converged {tot_conv:,} ({100 * tot_conv / max(1, tot_rows):.1f} % of rows); GPU time so far {tot_time / 3600:.1f} h")
pending = [k for k in incomplete if states.get(k, ("-",))[0] in ("RUNNING", "PENDING")]
resub = [k for k in incomplete if k not in pending]
if resub:
    print(f"incomplete and not running or pending ({len(resub)}): sbatch --array={','.join(str(k) for k in resub)} relax_batch_umlip.slurm")
elif incomplete:
    print(f"incomplete but running or pending: {len(pending)}")
else:
    print("ALL SHARDS COMPLETE")
