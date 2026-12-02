"""fm1_extract_2026-11-03.py -- extract the format check's generated CIFs (data only).

Archive: CIF_LLaMA/structure_generation/formatcheck_june_generated_2026-10-09.tar.gz, the eight
generator record files of job 22689686 (formatcheck_june/generated.rank0[0-7].jsonl).
The archive is treated as data: its member list is checked first (regular files only, the
expected names, no absolute or parent paths), then it is extracted with tarfile's 'data'
filter into a new, empty folder beside this script. Nothing inside it is ever run.

Run: python -I -B fm1_extract_2026-11-03.py > fm1_extract_2026-11-03.log
"""
import hashlib
import os
import re
import sys
import tarfile

sys.stdout.reconfigure(encoding="utf-8")
ROOT = "<path to the project tree>"
ARCH = ROOT + "/CIF_LLaMA/structure_generation/formatcheck_june_generated_2026-10-09.tar.gz"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "archive_extracted")
NAME_RE = re.compile(r"^formatcheck_june/generated\.rank0[0-7]\.jsonl$")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


print(f"archive {ARCH}")
print(f"   bytes {os.path.getsize(ARCH):,}  md5 {md5(ARCH)}")
with tarfile.open(ARCH, "r:gz") as tar:
    members = tar.getmembers()
    print(f"members {len(members)}")
    for m in members:
        print(f"   {m.name}  {m.size:,} bytes  type {'file' if m.isfile() else 'OTHER'}")
        assert m.isfile(), f"not a regular file: {m.name}"
        assert NAME_RE.match(m.name), f"unexpected member name: {m.name}"
    assert len(members) == 8
    if os.path.exists(OUT):
        assert not os.listdir(OUT), f"{OUT} exists and is not empty"
    os.makedirs(OUT, exist_ok=True)
    tar.extractall(path=OUT, filter="data")
print(f"extracted into {OUT}")
total = 0
for m in sorted(members, key=lambda m: m.name):
    p = os.path.join(OUT, *m.name.split("/"))
    with open(p, "rb") as fh:
        n = sum(1 for line in fh if line.strip())
    total += n
    print(f"   {m.name}  {os.path.getsize(p):,} bytes  {n:,} records  md5 {md5(p)}")
print(f"records in all {total:,}")
