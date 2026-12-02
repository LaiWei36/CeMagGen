"""extract_return_2026-10-23.py -- extract an untrusted archive from the DFT collaborator into its own folder.

Checks the archive's md5 against the expected value, lists every member, refuses absolute names, parent references,
links and device members, extracts with the tarfile data filter into <folder>/extracted, and prints the counts per
name pattern. Run from outside the folder with python -I -B; paths as arguments; nothing else is written.

Usage: python -I -B extract_return_2026-10-23.py <archive> <expected md5> <folder>
"""
import collections
import hashlib
import os
import os.path as osp
import re
import sys
import tarfile

sys.stdout.reconfigure(encoding="utf-8")
archive, expected, folder = sys.argv[1:4]
data = open(archive, "rb").read()
md5 = hashlib.md5(data).hexdigest()
print(f"archive {osp.basename(archive)}: {len(data):,} bytes, md5 {md5}")
if md5 != expected:
    sys.exit(f"STOP: expected md5 {expected}")
out = osp.join(folder, "extracted")
if osp.exists(out):
    sys.exit(f"STOP: {out} exists")
with tarfile.open(archive, "r:gz") as tf:
    members = tf.getmembers()
    bad = []
    for m in members:
        n = m.name
        if n.startswith("/") or n.startswith("\\") or re.search(r"(^|[\\/])\.\.([\\/]|$)", n) or ":" in n:
            bad.append((n, "unsafe name"))
        if m.issym() or m.islnk():
            bad.append((n, "link"))
        if m.isdev() or m.isfifo():
            bad.append((n, "device or fifo"))
    if bad:
        for n, why in bad[:20]:
            print("  REFUSED", why, n)
        sys.exit(f"STOP: {len(bad)} unsafe members")
    kinds = collections.Counter()
    for m in members:
        kinds[("dir" if m.isdir() else "file", re.sub(r"\d+", "N", m.name))] += 1
    os.makedirs(out)
    tf.extractall(out, filter="data")
print(f"members {len(members)}; extracted into {out}")
for (kind, pat), n in sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0])):
    print(f"  {n:5d}  {kind:4s}  {pat}")
total = sum(len(fs) for _, _, fs in os.walk(out))
print(f"files on disk after extraction: {total}")
