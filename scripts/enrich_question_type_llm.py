
#Process sample JSON files: for each file, extract the question and answer,
#ask GPT-4o-mini to classify the question content type, and update the JSON.

#Usage:
#   python enrich_qtype_with_gpt.py \
#     --in_dir /path/to/in_jsons \
#     --out_dir /path/to/out_jsons

import argparse
import json
import os
import sys
from pathlib import Path
from collections import OrderedDict
from openai import OpenAI

PROMPT_TEMPLATE = """You are a strict classifier.
I will give you a question, its answer, and optional context.
Classify the question into exactly one of the following types:

- wordmatching
- paraphrasing
- inference
- bridge
- descriptive
- temporal
- numeric
- other

Rules:
- Use the context only to help decide the type.
- Return exactly one label from the list above.
- Use lowercase only, no quotes, no punctuation, no extra words.

Context:
{context}

Question: {question}
Answer: {answer}
"""

VALID_TYPES = {
    "wordmatching",
    "paraphrasing",
    "inference",
    "bridge",
    "descriptive",
    "temporal",
    "numeric",
    "other",
}
DEFAULT_FALLBACK = "other"


def _normalize_prediction(text: str) -> str:
    """Keep only a single valid option; fallback to DEFAULT_FALLBACK if invalid."""
    if not text:
        return DEFAULT_FALLBACK
    t = text.strip().split()[0].strip().strip(",.;:!?").lower()
    if t in VALID_TYPES:
        return t
    # Sometimes model returns like "Type: inference" — try to find a valid token inside.
    low = text.lower()
    for opt in VALID_TYPES:
        if opt in low:
            return opt
    return DEFAULT_FALLBACK


def _stringify_context(ctx) -> str:
    """Convert context of various shapes (str/list/dict/other) into a readable string."""
    if not ctx:
        return ""
    try:
        if isinstance(ctx, str):
            return ctx.strip()
        if isinstance(ctx, list):
            parts = []
            for item in ctx:
                if isinstance(item, str):
                    parts.append(item.strip())
                elif isinstance(item, dict):
                    parts.append("\n".join(f"{k}: {v}" for k, v in item.items()))
                else:
                    parts.append(str(item))
            return "\n\n".join(p for p in parts if p)
        if isinstance(ctx, dict):
            return json.dumps(ctx, ensure_ascii=False, indent=2)
        return str(ctx)
    except Exception:
        return str(ctx)


def classify_question(client, question: str, answer: str, context: str,
                      model: str = "gpt-4o-mini") -> str:
    """Call LLM to classify the question type."""
    prompt = PROMPT_TEMPLATE.format(question=question, answer=answer, context=context or "")
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a strict classifier."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=5,
    )
    raw = (resp.choices[0].message.content or "").strip()
    return _normalize_prediction(raw)


def _insert_after_question(od: OrderedDict, key: str, value):
    """
    Insert new key after "question" if present; otherwise append to end.
    Only called when the key does not already exist.
    """
    if key in od:
        return
    new_od = OrderedDict()
    inserted = False
    for k, v in od.items():
        new_od[k] = v
        if k == "question" and not inserted:
            new_od[key] = value
            inserted = True
    if not inserted:
        new_od[key] = value
    od.clear()
    od.update(new_od)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_dir", required=True, type=Path)
    p.add_argument("--out_dir", required=True, type=Path)
    p.add_argument("--glob", default="*.json", help="Pattern for input files (default: *.json)")
    p.add_argument("--skip_if_exists", action="store_true", help="Skip if output file already exists")
    args = p.parse_args()

    if not args.in_dir.exists():
        print(f"[Error] Input dir not found: {args.in_dir}", file=sys.stderr)
        sys.exit(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Support OpenRouter via OPENROUTER_API_KEY, fallback to default OpenAI
    or_key = os.environ.get("OPENROUTER_API_KEY", "")
    if or_key:
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=or_key,
        )
        model_name = "openai/gpt-4o-mini"
        print("[LLM] Using OpenRouter API")
    else:
        client = OpenAI()
        model_name = "gpt-4o-mini"
        print("[LLM] Using OpenAI API")

    in_files = sorted(args.in_dir.glob(args.glob))
    if not in_files:
        print(f"[Warn] No files matched {args.glob} under {args.in_dir}")
        return

    ok, fail = 0, 0
    for src in in_files:
        dst = args.out_dir / src.name
        if args.skip_if_exists and dst.exists():
            continue
        try:
            with src.open("r", encoding="utf-8") as f:
                data = json.load(f, object_pairs_hook=OrderedDict)

            q = (data.get("question") or "").strip()
            a = (data.get("answer") or "").strip()
            ctx_text = _stringify_context(data.get("context"))
            if not q or not a:
                raise ValueError("Missing question or answer")

            predicted = classify_question(client, q, a, ctx_text, model=model_name)

            if "question type" not in data or not str(data.get("question type", "")).strip():
                _insert_after_question(data, "question type", predicted)
            else:
                old_qt = str(data.get("question type")).strip()
                new_qt = f"{old_qt}::{predicted}"
                data["question type"] = new_qt

            with dst.open("w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            ok += 1
        except Exception as e:
            print(f"[Error] {src.name}: {e}", file=sys.stderr)
            fail += 1

    print(f"[Done] Wrote {ok} files to {args.out_dir} ({fail} failed).")


if __name__ == "__main__":
    main()
