"""
Batch CIF generation from test.txt (one CIF per line, with literal \\n in the text).

NEW behavior:
  - Writes outputs into a single JSONL file (one JSON object per generated CIF).
  - Each JSON object looks like:
        {"id":"test-<line>-<composition>-sample-XX","cif":"data_...//nloop_...//n"}
    where CIF newlines are stored as the literal string "//n".

Resume logic (optional):
  - If --skip_existing is set: scan the existing JSONL output file once at startup,
    parse existing IDs, and skip any line numbers that already have >=1 generated CIF.
  - If --dedup_composition is set: generate once per unique composition.
"""

import argparse
import inspect
import json
import os
import re
from pathlib import Path
from typing import List, Tuple, Optional

from pymatgen.core import Composition
from make_prompt_file import get_prompt

from inference_merged_model import generate_cif_batch



SG_KEY = "_symmetry_space_group_name_H-M"


def extract_composition(line: str) -> str:
    """
    Extract composition from: data_<COMP>\\n...
    where \\n is literal backslash+n in the txt file.
    """
    s = line.lstrip()

    if s.startswith("data_"):
        start = len("data_")
        end = s.find("\\n", start)
        if end != -1:
            return s[start:end].strip()

    pos = s.find("data_")
    if pos != -1:
        start = pos + len("data_")
        end = s.find("\\n", start)
        if end != -1:
            return s[start:end].strip()

    raise ValueError("Cannot parse composition from line (no data_<comp>\\\\n).")


def extract_space_group(line: str) -> Optional[str]:
    """
    Extract space group from:
      _symmetry_space_group_name_H-M   F-43m\\n
    Captures up to the next literal \\n.
    """
    pos = line.find(SG_KEY)
    if pos == -1:
        return None

    after = line[pos + len(SG_KEY) :].lstrip()
    end = after.find("\\n")
    sg = (after[:end] if end != -1 else after).strip().strip("'").strip('"')
    return sg or None


def parse_generated_id(gen_id: str) -> tuple[Optional[int], Optional[str]]:
    """
    Parse IDs like:
      test-<line>-<comp>-sample-XX
    Also tolerates:
      test-<line>-<comp>_sample-XX

    Returns (line_no, comp) or (None, None) on failure.
    """
    # Split off the sample suffix
    if "-sample-" in gen_id:
        base, _ = gen_id.rsplit("-sample-", 1)
    elif "_sample-" in gen_id:
        base, _ = gen_id.rsplit("_sample-", 1)
    else:
        return None, None

    if not base.startswith("test-"):
        return None, None

    rest = base[len("test-") :]  # "<line>-<comp>"
    dash = rest.find("-")
    if dash <= 0:
        return None, None

    line_str = rest[:dash]
    if not line_str.isdigit():
        return None, None

    line_no = int(line_str)
    comp = rest[dash + 1 :].strip()
    if not comp:
        return None, None

    return line_no, comp


def load_existing_jsonl(out_file: Path) -> tuple[set[int], set[str], set[str]]:
    """
    Read an existing JSONL file and return:
      - existing_lines: set of line numbers that already have >=1 generated CIF
      - existing_comps : compositions seen in existing outputs (best-effort)
      - existing_ids   : full IDs seen (best-effort)
    """
    existing_lines: set[int] = set()
    existing_comps: set[str] = set()
    existing_ids: set[str] = set()

    if not out_file.exists():
        return existing_lines, existing_comps, existing_ids

    with out_file.open("r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except Exception:
                continue

            gen_id = obj.get("id")
            if not isinstance(gen_id, str):
                continue

            existing_ids.add(gen_id)
            line_no, comp = parse_generated_id(gen_id)
            if line_no is not None:
                existing_lines.add(line_no)
            if comp is not None:
                existing_comps.add(comp)

    return existing_lines, existing_comps, existing_ids


def _get_tqdm():
    """Import tqdm if available; otherwise return a tiny fallback."""
    try:
        from tqdm import tqdm  # type: ignore
        return tqdm
    except Exception:
        class _TqdmFallback:
            def __init__(self, total=None, desc=None, unit=None, dynamic_ncols=None):
                self.total = total
                self.desc = desc or ""
                self.n = 0

            def __enter__(self):
                if self.desc:
                    print(self.desc)
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def update(self, k=1):
                self.n += k
                if self.n % 5000 == 0:
                    if self.total:
                        print(f"{self.desc} {self.n}/{self.total}")
                    else:
                        print(f"{self.desc} {self.n}")

            def set_postfix(self, *args, **kwargs):
                pass

        return _TqdmFallback


def normalize_to_double_slash_n(text: str) -> str:
    """
    Normalize model output to ensure CIF newlines are represented as literal '//n'.

    Handles:
      - literal '\\n' sequences in text
      - actual newline characters
      - Windows newlines
    """
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = t.replace("\\n", "\n")         # convert literal backslash-n to real newline
    t = t.replace("\n", "//n")         # then store as literal double-slash-n
    return t


def flush_generation_batch(
    *,
    args,
    out_fh,
    prompts: List[str],
    metas: List[Tuple[int, str]],  # (line_idx, comp)
    supports_verbose: bool,
) -> int:
    """
    Run one batched generate() call and append JSONL records.

    Returns the number of prompts processed.
    """
    if not prompts:
        return 0

    # Seed once per batch (batching trades per-line seeding for throughput).
    seed_for_batch = args.seed + metas[0][0]

    kwargs = dict(
        model_dir=args.model_dir,
        prompts=prompts,
        n_samples=args.n_samples,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        seed=seed_for_batch,
    )
    if supports_verbose:
        kwargs["verbose"] = False

    batch_outputs = generate_cif_batch(**kwargs)  # list[list[str]]

    if len(batch_outputs) != len(prompts):
        raise RuntimeError(
            f"generate_cif_batch returned {len(batch_outputs)} groups for {len(prompts)} prompts."
        )

    for (line_idx, comp), samples in zip(metas, batch_outputs):
        for i, s in enumerate(samples):
            gen_id = f"test-{line_idx}-{comp}-sample-{i:02d}"
            cif_field = normalize_to_double_slash_n(s)
            rec = {"id": gen_id, "cif": cif_field}
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    out_fh.flush()
    return len(prompts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="./llama3-8b-cif-merged")
    ap.add_argument("--test_file", default="../dataset_crystal_cifs/test.txt")
    ap.add_argument("--out_dir", default="./cif_out")
    ap.add_argument(
        "--out_file",
        default="",
        help="JSONL output file path. Default: <out_dir>/generated.jsonl",
    )

    ap.add_argument("--start", type=int, default=1, help="Start line number (1-based, inclusive).")
    ap.add_argument("--end", type=int, default=0, help="End line number (1-based, inclusive). 0 = EOF.")

    ap.add_argument(
        "--batch_prompts",
        type=int,
        default=12,
        help="Number of prompts to accumulate and generate in one batched forward pass.",
    )

    ap.add_argument("--n_samples", type=int, default=1)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--do_sample", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--repetition_penalty", type=float, default=1.05)

    ap.add_argument("--use_space_group", action="store_true", help="Optionally include parsed space group in prompt")
    ap.add_argument("--dedup_composition", action="store_true", help="Generate once per unique composition")
    ap.add_argument("--seed", type=int, default=0, help="Base seed; used per-batch (seed + first line in batch)")
    ap.add_argument(
        "--skip_existing",
        action="store_true",
        help="Resume-safe: if ANY output already exists for a line number (in JSONL), skip that line",
    )

    args = ap.parse_args()

    if args.start < 1:
        raise ValueError("--start must be >= 1.")
    if args.end != 0 and args.end < args.start:
        raise ValueError("--end must be 0 (EOF) or >= --start.")
    if args.batch_prompts < 1:
        raise ValueError("--batch_prompts must be >= 1.")

    test_path = Path(args.test_file)
    if not test_path.exists():
        raise FileNotFoundError(f"Missing test file: {test_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_file = Path(args.out_file) if args.out_file else (out_dir / "generated.jsonl")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Compatibility whether or not generate_cif_batch has verbose=...
    sig = inspect.signature(generate_cif_batch)
    supports_verbose = "verbose" in sig.parameters

    # Dedup / resume state
    seen: set[str] = set()
    generated_items = 0

    existing_lines: set[int] = set()
    if args.skip_existing:
        existing_lines, existing_comps, _existing_ids = load_existing_jsonl(out_file)
        if existing_lines:
            print(
                f"[skip_existing] Found existing outputs for {len(existing_lines)} line(s) in {out_file}. "
                f"Will skip those lines."
            )
        if args.dedup_composition and existing_comps:
            seen.update(existing_comps)
            print(
                f"[dedup_composition] Seeded seen set with {len(existing_comps)} composition(s) "
                f"from existing outputs."
            )

    tqdm = _get_tqdm()
    total = (args.end - args.start + 1) if args.end != 0 else None
    desc = f"Lines {args.start}-{args.end if args.end != 0 else 'EOF'}"

    prompt_batch: List[str] = []
    meta_batch: List[Tuple[int, str]] = []

    with out_file.open("a", encoding="utf-8") as out_fh:
        with tqdm(total=total, desc=desc, unit="line", dynamic_ncols=True) as pbar:
            with test_path.open("r", encoding="utf-8") as f:
                for line_idx, raw_line in enumerate(f, start=1):
                    if line_idx < args.start:
                        continue
                    if args.end != 0 and line_idx > args.end:
                        break

                    pbar.update(1)

                    if args.skip_existing and line_idx in existing_lines:
                        continue

                    line = raw_line.strip()
                    if not line:
                        continue

                    comp = extract_composition(line)

                    if args.dedup_composition:
                        if comp in seen:
                            continue
                        seen.add(comp)

                    sg = extract_space_group(line) if args.use_space_group else None

                    comp_obj = Composition(comp)
                    prompt = get_prompt(comp=comp_obj, sg=sg)

                    prompt_batch.append(prompt)
                    meta_batch.append((line_idx, comp))

                    if len(prompt_batch) >= args.batch_prompts:
                        generated_items += flush_generation_batch(
                            args=args,
                            out_fh=out_fh,
                            prompts=prompt_batch,
                            metas=meta_batch,
                            supports_verbose=supports_verbose,
                        )
                        prompt_batch.clear()
                        meta_batch.clear()
                        pbar.set_postfix(generated=generated_items)

                if prompt_batch:
                    generated_items += flush_generation_batch(
                        args=args,
                        out_fh=out_fh,
                        prompts=prompt_batch,
                        metas=meta_batch,
                        supports_verbose=supports_verbose,
                    )
                    pbar.set_postfix(generated=generated_items)

    print(f"Done. Generated for {generated_items} item(s). JSONL output: {out_file}")


if __name__ == "__main__":
    main()

