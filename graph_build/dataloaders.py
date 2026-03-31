
"""
Load four tasks into a unified list[dict], each sample contains:
    { "id": str, "question": str, "context": str, "answer": Optional[str],
        "orig_idx": int, "row_idx": int }
Supports specifying an absolute row range [start, end) in the original data (0-based,
end can be None to indicate up to the end).
"""
from typing import List, Dict, Any, Optional
from datasets import load_dataset
import json
import csv
from pathlib import Path

def _serial_id(split: str, orig_idx: int) -> int:
        s = (split or "").lower()
        if s.startswith("train"):
                return int(orig_idx) + 1           # 1..500 (e.g. you selected the first 500)
        if s.startswith("val") or s.startswith("dev"):
                return int(orig_idx) + 501         # 501..600 (first 100), 601..700 (next 100), slice as needed
        # Other splits (e.g. test) are left unchanged for now; if needed, add offset rules here
        return int(orig_idx) + 1


def _trim(s): return (s or "").strip()

def _first_text(ans) -> str:
        if isinstance(ans, dict) and ans.get("text") and len(ans["text"])>0:
                return str(ans["text"][0]).strip()
        return ""

def _add_orig_idx(ds):
        # Add the original row index before any subsequent filter/select
        return ds.map(lambda ex, idx: {"orig_idx": idx}, with_indices=True)

def _apply_absolute_slice(ds, start: Optional[int], end: Optional[int]):
        """Apply an absolute slice [start, end) on the original split; None means no lower/upper bound."""
        if start is None and end is None:
                return ds
        n = ds.num_rows
        s = 0 if start is None else max(0, min(start, n))
        e = n if end   is None else max(s, min(end, n))
        if s == 0 and e == n:
                return ds
        return ds.select(range(s, e))

def load_data_samples(
    task: str = "newsqa",
    split: str = "validation",
    max_samples: int = 500,
    start: Optional[int] = None,
    end: Optional[int] = None,
    apply_filter: bool = True,
    csv_path: Optional[str] = None,
    csv_encoding: str = "utf-8",
    keep_difficulty: str = "medium",
) -> List[Dict[str,Any]]:
        """
        - start/end: absolute row indices based on the original split, half-open interval [start, end)
        - apply_filter: if True, use your original data-cleaning filters for some tasks;
                                        if False, return the selected rows as-is
        """
        task = (task or "").lower()
        out: List[Dict[str,Any]] = []

        if task == "newsqa":
                ds_all = load_dataset(
                        "elsayed2002/newsqa-dataset",
                        data_files={
                                "train": "data/train-00000-of-00001.parquet",
                                "validation": "data/validation-00000-of-00001.parquet",
                        },
                )
                # First tag the "original split" with indices and apply absolute row slicing
                base = _add_orig_idx(ds_all[split])
                base = _apply_absolute_slice(base, start, end)

                # Whether to keep your original filtering (ensure question/context/answers are available)
                if apply_filter:
                        base = base.filter(
                                lambda ex: bool(_trim(ex.get("question",""))) and
                                                     bool(_trim(ex.get("context",""))) and
                                                     isinstance(ex.get("answers"), dict) and
                                                     ex["answers"].get("text") and
                                                     len(ex["answers"]["text"])>0 and
                                                     bool(_trim(str(ex["answers"]["text"][0])))
                        )
                ds = base

                n = min(max_samples, len(ds))
                for i in range(n):
                        ex = ds[i]
                        out.append({
                                "id": str(_serial_id(split, int(ex["orig_idx"]))),
                                "question": _trim(ex["question"]),
                                "context":  _trim(ex["context"]),
                                "answer":   _first_text(ex["answers"]),
                                "orig_idx": int(ex["orig_idx"]),  # original split absolute row index
                                "row_idx":  i,                    # order index in the returned list
                        })
                return out

        if task == "2wiki":
                ds_all = load_dataset("framolfese/2WikiMultihopQA")
                base = _add_orig_idx(ds_all[split])
                base = _apply_absolute_slice(base, start, end)
                ds = base

                n = min(max_samples, len(ds))
                for i in range(n):
                        ex = ds[i]
                        ctx_parts = []
                        for title, sentences in zip(ex["context"]["title"], ex["context"]["sentences"]):
                                ctx_parts.append(f"Title: {title}\n" + " ".join(sentences))
                        out.append({
                                "id": str(_serial_id(split, int(ex["orig_idx"]))),
                                "question": _trim(ex["question"]),
                                "context":  "\n\n".join(ctx_parts) if ctx_parts else "",
                                "answer":   _trim(ex.get("answer","")),
                                "orig_idx": int(ex["orig_idx"]),
                                "row_idx":  i,
                        })
                return out

        if task == "hotpotqa":
                ds_all = load_dataset("hotpotqa/hotpot_qa", "distractor")
                base = _add_orig_idx(ds_all[split])
                base = _apply_absolute_slice(base, start, end)
                ds = base

                n = min(max_samples, len(ds))
                for i in range(n):
                        ex = ds[i]
                        ctx_parts = []
                        for title, sentences in zip(ex["context"]["title"], ex["context"]["sentences"]):
                                ctx_parts.append(f"Title: {title}\n" + " ".join(sentences))
                        out.append({
                                "id": str(_serial_id(split, int(ex["orig_idx"]))),
                                "question": _trim(ex["question"]),
                                "context":  "\n\n".join(ctx_parts) if ctx_parts else "",
                                "answer":   _trim(ex.get("answer","")),
                                "orig_idx": int(ex["orig_idx"]),
                                "row_idx":  i,
                        })
                return out

        if task == "triviaqa":
                ds_all = load_dataset("trivia_qa", "rc")
                base = _add_orig_idx(ds_all[split])
                base = _apply_absolute_slice(base, start, end)
                ds = base
                n = min(max_samples, len(ds))
                for i in range(n):
                        ex = ds[i]

                        # Prefer entity_pages.wiki_context as context
                        ctx_docs = []
                        ep = ex.get("entity_pages", {})
                        wiki_ctx = None
                        if isinstance(ep, dict):
                                wiki_ctx = ep.get("wiki_context") or ep.get("wiki_contexts")
                        if wiki_ctx:
                                if isinstance(wiki_ctx, str):
                                        ctx_docs.append(wiki_ctx)
                                elif isinstance(wiki_ctx, list):
                                        for s in wiki_ctx:
                                                if isinstance(s, str):
                                                        ctx_docs.append(s)
                                                elif s is not None:
                                                        ctx_docs.append(str(s))
                        else:
                                # Fallback to evidence.content if wiki_context is unavailable
                                for doc in ex.get("evidence", []):
                                        if isinstance(doc, dict) and "content" in doc:
                                                ctx_docs.append(str(doc["content"]))

                        context_text = _trim("\n\n".join(ctx_docs))

                        ans = ex.get("answer", {})
                        if isinstance(ans, dict):
                                gold = ans.get("normalized_value", ans.get("value", ""))
                        else:
                                gold = str(ans)
                        out.append({
                                "id": str(_serial_id(split, int(ex["orig_idx"]))),
                                "question": _trim(ex["question"]),
                                "context":  context_text,
                                "answer":   _trim(gold),
                                "orig_idx": int(ex["orig_idx"]),
                                "row_idx":  i,
                        })
                return out
        
        if task in {"ngqa", "glen"}:
                if not csv_path:
                        raise ValueError("For task ngqa_csv, you must pass csv_path (e.g., --csv_path /path/to/file.csv)")

                p = Path(csv_path)
                if not p.exists():
                        raise FileNotFoundError(f"CSV not found: {p}")

                keep = _trim(keep_difficulty).lower() if keep_difficulty else "all"

                samples: List[Dict[str, Any]] = []
                with p.open("r", encoding=csv_encoding, newline="") as f:
                        reader = csv.DictReader(f)
                        if not reader.fieldnames:
                                raise RuntimeError("CSV appears to have no header row.")

                        all_rows = list(reader)

                n_all = len(all_rows)
                s = 0 if start is None else max(0, min(int(start), n_all))
                e = n_all if end is None else max(s, min(int(end), n_all))

                row_idx_out = 0
                for orig_i in range(s, e):
                        row = all_rows[orig_i]
                        diff = _trim(row.get("difficulty", "")).lower()
                        # Filter by difficulty if specified (skip if keep=="all")
                        if keep != "all" and diff != keep:
                                continue

                        # Always use medium question/answer (nutrient tags format)
                        q = _trim(row.get("question_medium", ""))
                        a = _trim(row.get("answer_medium", ""))

                        node_raw = row.get("node_list", "") or ""
                        sem_edges_raw = row.get("sematic edge list", "") or row.get("semantic edge list", "") or ""
                        edge_raw = row.get("edge_list", "") or ""

                        samples.append({
                                "id": f"{task}_{orig_i:06d}",
                                "question": q,
                                "context": "",
                                "answer": a,
                                "orig_idx": orig_i,
                                "row_idx": row_idx_out,
                                "difficulty": diff,
                                "node_list_raw": node_raw,
                                "sem_edges_raw": sem_edges_raw,
                                "edge_list_raw": edge_raw,
                                "question_easy": row.get("question_easy", ""),
                                "answer_easy": row.get("answer_easy", ""),
                                "question_hard": row.get("question_hard", ""),
                                "answer_hard": row.get("answer_hard", ""),
                        })
                        row_idx_out += 1

                        if len(samples) >= max_samples:
                                break

                return samples


        raise ValueError(f"Unknown task: {task}")
