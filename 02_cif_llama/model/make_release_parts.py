"""For the maintainer: split the released adapter's weights into the parts attached to the repository's release (GitHub
takes release files of up to 2 GiB) and write cif_llama_adapter_parts.tsv beside this script; with --check, check parts
already made against that table, joined in order as get_cif_llama.py joins them.

Usage: python make_release_parts.py <adapter_model.safetensors> <new folder for the parts> [--n 3]
       python make_release_parts.py --check <folder holding the parts>
"""
import argparse
import csv
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TSV = os.path.join(HERE, "cif_llama_adapter_parts.tsv")
JOINED = "adapter_model.safetensors"
LIMIT = 2 ** 31


def split(src, out_dir, n):
    size = os.path.getsize(src)
    step = -(-size // n)
    if step >= LIMIT:
        sys.exit(f"{n} parts of {step:,} bytes are over 2 GiB; use more parts")
    os.makedirs(out_dir)
    whole, rows = hashlib.sha256(), []
    with open(src, "rb") as fh:
        for i in range(n):
            name = f"cif_llama_adapter_model.safetensors.part{i + 1}of{n}"
            h, left, k = hashlib.sha256(), min(step, size - i * step), 0
            with open(os.path.join(out_dir, name), "wb") as out:
                while left > 0:
                    c = fh.read(min(1 << 24, left))
                    out.write(c)
                    h.update(c)
                    whole.update(c)
                    left -= len(c)
                    k += len(c)
            rows.append((name, k, h.hexdigest()))
            print(name, k, h.hexdigest())
    rows.append((JOINED, size, whole.hexdigest()))
    with open(TSV, "w", encoding="utf-8", newline="\n") as fo:
        fo.write("file\tbytes\tsha256\n")
        for r in rows:
            fo.write(f"{r[0]}\t{r[1]}\t{r[2]}\n")
    print("wrote", TSV)


def check(folder):
    with open(TSV, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    whole = next(r for r in rows if r["file"] == JOINED)
    h, n, bad = hashlib.sha256(), 0, 0
    for r in rows:
        if r["file"] == JOINED:
            continue
        p = os.path.join(folder, r["file"])
        if not os.path.isfile(p):
            sys.exit(f"MISSING {r['file']}")
        hp, k = hashlib.sha256(), 0
        with open(p, "rb") as fh:
            for c in iter(lambda: fh.read(1 << 24), b""):
                hp.update(c)
                h.update(c)
                k += len(c)
        n += k
        ok = k == int(r["bytes"]) and hp.hexdigest() == r["sha256"] and k < LIMIT
        bad += not ok
        print("ok" if ok else "MISMATCH", r["file"], k)
    ok = n == int(whole["bytes"]) and h.hexdigest() == whole["sha256"]
    print("ok" if ok else "MISMATCH", f"the parts joined in order ({n:,} bytes) against {JOINED}")
    if bad or not ok:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description="Make or check the release parts of the CIF-LLaMA adapter.")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    if args.check:
        check(args.paths[0])
    elif len(args.paths) == 2:
        split(args.paths[0], args.paths[1], args.n)
    else:
        ap.error("give the adapter file and a new folder, or --check and the folder of the parts")


if __name__ == "__main__":
    main()
