
# Add "question type" to your processed JSON graphs (2WikiMultihopQA or HotpotQA), with verification.
# Matches JSON files to dataset examples using meta.id with an offset (--id_offset).
#
# Usage (2Wiki):
#   python enrich_question_type.py \
#     --dataset 2wiki \
#     --in_dir /path/to/in_jsons \
#     --out_dir /path/to/out_jsons \
#     --split train \
#     --verify_n 5
#
# Usage (HotpotQA; config in {"distractor","fullwiki"}):
#   python enrich_question_type.py \
#     --dataset hotpotqa \
#     --hotpot_config distractor \
#     --in_dir /path/to/in_jsons \
#     --out_dir /path/to/out_jsons \
#     --split train \
#     --verify_n 5

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional

# HF dataset loaders
def _load_2wiki(split: str):
    from datasets import load_dataset
    return load_dataset("framolfese/2WikiMultihopQA", split=split)

def _load_hotpotqa(split: str, config: str):
    from datasets import load_dataset
    # Common configs: "distractor" or "fullwiki"
    return load_dataset("hotpot_qa", config, split=split)

# Utilities
def find_in(obj: Dict[str, Any], dotted_path: str) -> Any:
    cur = obj
    for part in dotted_path.split('.'):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise KeyError(f"Path '{dotted_path}' not found in JSON (missing '{part}').")
    return cur

def extract_qtype(ex: Dict[str, Any]) -> Optional[str]:
    # Try common field names first
    candidates = ['type', 'question_type', 'qtype', 'questionType', 'category']
    for k in candidates:
        if k in ex and isinstance(ex[k], (str, int)):
            return str(ex[k])
    # Nested dicts
    for k in candidates:
        for _, vv in ex.items():
            if isinstance(vv, dict) and k in vv and isinstance(vv[k], (str, int)):
                return str(vv[k])
    return None

def insert_after_question(orig: Dict[str, Any], qtype_value: Any) -> OrderedDict:
    out = OrderedDict()
    inserted = False
    for k, v in orig.items():
        out[k] = v
        if (k == 'question') and (not inserted):
            out['question type'] = qtype_value
            inserted = True
    if not inserted:
        out['question type'] = qtype_value
    return out

def _norm(s: Optional[str]) -> str:
    if s is None:
        return ""
    return " ".join(str(s).strip().split()).lower()

# Main
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=['2wiki', 'hotpotqa', 'ngqa'],
                   help='Which dataset to use as the source of question type.')
    p.add_argument('--hotpot_config', default='distractor',
                   help='HotpotQA config (distractor or fullwiki). Ignored for 2wiki.')
    p.add_argument('--in_dir', required=True, type=Path)
    p.add_argument('--out_dir', required=True, type=Path)
    p.add_argument('--split', default='train', choices=['train', 'validation', 'test'])
    p.add_argument('--glob', default="*.json",
                   help='Glob pattern for input files (default: *.json)')
    p.add_argument('--skip_if_exists', action='store_true',
                   help='Skip writing file if it already exists')
    p.add_argument('--verify_n', default=5, type=int,
                   help='Print up to N question pairs for sanity check (0 = disable)')
    p.add_argument('--id_offset', default=0, type=int,
                   help='meta.id offset: dataset_index = meta.id - id_offset (e.g. 501 if meta.id starts at 501 for the first example)')
    p.add_argument('--id_path', default='meta.id',
                   help='Dot path to the example id inside JSON (default: meta.id)')
    args = p.parse_args()

    if not args.in_dir.exists():
        print(f"[Error] Input dir not found: {args.in_dir}", file=sys.stderr)
        sys.exit(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # NGQA: question type is derived from difficulty in the graph JSON itself
    if args.dataset == 'ngqa':
        NGQA_DIFF_TO_TYPE = {'easy': 'Sparse', 'medium': 'Standard', 'hard': 'Complex'}
        print(f"[Info] NGQA mode: mapping difficulty -> type: {NGQA_DIFF_TO_TYPE}")

        in_files = sorted(args.in_dir.glob(args.glob))
        if not in_files:
            print(f"[Warn] No files matched {args.glob} under {args.in_dir}")
        ok, fail = 0, 0

        for src in in_files:
            dst = args.out_dir / src.name
            if args.skip_if_exists and dst.exists():
                print(f"[Skip] {dst} exists")
                continue
            try:
                with src.open('r', encoding='utf-8') as f:
                    data = json.load(f, object_pairs_hook=OrderedDict)

                diff = ''
                if 'meta' in data and isinstance(data['meta'], dict):
                    diff = str(data['meta'].get('difficulty', '')).strip().lower()
                qtype = NGQA_DIFF_TO_TYPE.get(diff, 'Standard')

                if 'question type' in data:
                    data['question type'] = qtype
                    out_obj = data
                else:
                    out_obj = insert_after_question(data, qtype)

                with dst.open('w', encoding='utf-8') as f:
                    json.dump(out_obj, f, ensure_ascii=False, indent=2)
                ok += 1
            except Exception as e:
                print(f"[Error] {src.name}: {e}", file=sys.stderr)
                fail += 1

        print(f"[Done] Wrote {ok} files to {args.out_dir} ({fail} failed).")
        return

    # Load dataset (2wiki / hotpotqa)
    if args.dataset == '2wiki':
        print(f"[Info] Loading 2WikiMultihopQA split='{args.split}' ...")
        ds = _load_2wiki(args.split)
    else:
        print(f"[Info] Loading HotpotQA config='{args.hotpot_config}', split='{args.split}' ...")
        ds = _load_hotpotqa(args.split, args.hotpot_config)

    n = len(ds)
    print(f"[Info] Loaded {n} examples.")

    # Cache qtypes & questions for fast lookup
    qtypes = {}
    questions = {}
    for i in range(n):
        ex = ds[i]
        qtypes[i] = extract_qtype(ex)
        questions[i] = ex.get("question")

    in_files = sorted(args.in_dir.glob(args.glob))
    if not in_files:
        print(f"[Warn] No files matched {args.glob} under {args.in_dir}")
    ok, fail = 0, 0
    verify_left = max(0, int(args.verify_n))

    for src in in_files:
        dst = args.out_dir / src.name
        if args.skip_if_exists and dst.exists():
            print(f"[Skip] {dst} exists")
            continue
        try:
            with src.open('r', encoding='utf-8') as f:
                data = json.load(f, object_pairs_hook=OrderedDict)

            raw_id = find_in(data, args.id_path)
            idx = int(raw_id) - args.id_offset
            if idx < 0 or idx >= n:
                raise IndexError(
                    f"Example index {idx} out of range for split size {n}. "
                    f"(raw_id={raw_id}, id_offset={args.id_offset})"
                )

            qtype = qtypes.get(idx, None)
            if qtype is None:
                print(f"[Warn] No question type found for dataset index {idx}; writing 'unknown'. (file={src.name})")
                qtype = 'unknown'

            # ---- Verification block ----
            if verify_left > 0:
                json_q = data.get("question")
                ds_q = questions.get(idx)
                match = _norm(json_q) == _norm(ds_q)
                print("\n[Verify] file=", src.name)
                print("  meta.id (raw):", raw_id, " -> dataset idx:", idx)
                print("  JSON question:", json_q if json_q is not None else "<missing>")
                print("  DS   question:", ds_q if ds_q is not None else "<missing>")
                print("  MATCH:", match)
                verify_left -= 1

            # Insert/overwrite while preserving order
            if 'question type' in data:
                if str(data['question type']) != str(qtype):
                    print(f"[Info] Overwriting existing 'question type' in {src.name}: '{data['question type']}' -> '{qtype}'")
                data['question type'] = qtype
                out_obj = data
            else:
                out_obj = insert_after_question(data, qtype)

            with dst.open('w', encoding='utf-8') as f:
                json.dump(out_obj, f, ensure_ascii=False, indent=2)

            ok += 1
        except Exception as e:
            print(f"[Error] {src.name}: {e}", file=sys.stderr)
            fail += 1

    print(f"[Done] Wrote {ok} files to {args.out_dir} ({fail} failed).")

if __name__ == '__main__':
    main()
