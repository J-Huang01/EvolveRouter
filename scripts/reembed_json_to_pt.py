#!/usr/bin/env python
# -*- coding: utf-8 -*-
import sys, os, argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

"""
Re-embed JSON graphs and save ordered .pt (FIXED: attach question_type/question/answer/agent_names)

Usage:
  python reembed_json_to_pt.py \
      --json_dir path/to/json_graphs \
      --out_pt  path/to/output/graphs_ordered.pt \
      --embed 1 \
      --model_name bert-base-uncased \
      --pooling mean \
      --max_length 256 \
      --batch_size 64 \
      --device auto \
      --hash_dim 256 \
      --verify_n 5
"""

import re
import json
from typing import List, Optional, Tuple, Dict, Any

from tqdm import tqdm
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel  # HF embedder


# Args
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--json_dir", type=str, required=True, help="Folder containing *.graph.json")
    p.add_argument("--out_pt", type=str, required=True, help="Output .pt path")
    p.add_argument("--embed", type=int, default=1, help="1 = BERT embedder; 0 = hashed embeddings via project code")
    p.add_argument("--model_name", type=str, default="bert-base-uncased")
    p.add_argument("--pooling", type=str, choices=["mean", "cls", "first_last_avg"], default="mean")
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", type=str, default="auto", help="'auto'|'cpu'|'cuda'|'mps'")
    p.add_argument("--hash_dim", type=int, default=256, help="dim for hash_vec when --embed=0")
    p.add_argument("--file_suffix", type=str, default=".graph.json", help="File suffix to load")
    p.add_argument("--verify_n", type=int, default=5, help="Print N samples' question/type/agents for sanity check")
    return p.parse_args()


# HFBertEmbedder
class HFBertEmbedder:
    def __init__(self, model_name: str = "bert-base-uncased",
                 pooling: str = "mean",
                 max_length: int = 256, batch_size: int = 64,
                 device: Optional[str] = None):

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(
            model_name,
            output_hidden_states=(pooling == "first_last_avg")
        )
        self.model.eval()

        if device is None or device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = device
        self.model.to(self.device)
        self.pooling = pooling
        self.max_length = max_length
        self.batch_size = batch_size

    @torch.inference_mode()
    def encode(self, texts: List[str], normalize_embeddings: bool = True) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            tok = self.tokenizer(batch, padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors="pt")
            tok = {k: v.to(self.device) for k, v in tok.items()}
            outp = self.model(**tok)
            if self.pooling == "cls":
                emb = outp.pooler_output if getattr(outp, "pooler_output", None) is not None \
                    else outp.last_hidden_state[:, 0, :]
            elif self.pooling == "first_last_avg":
                hs = outp.hidden_states
                mask = tok["attention_mask"].unsqueeze(-1).float()
                first = (hs[1] * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-9)
                last = (hs[-1] * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-9)
                emb = 0.5 * (first + last)
            else:
                mask = tok["attention_mask"].unsqueeze(-1).float()
                seq = outp.last_hidden_state
                emb = (seq * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-9)

            if normalize_embeddings:
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)

            out.append(emb.detach().cpu().numpy())
        return np.concatenate(out, axis=0)


# Utilities
def try_parse_leading_int(s: str) -> Optional[int]:
    m = re.match(r"^\s*0*([0-9]{1,})", s)
    return int(m.group(1)) if m else None


def collect_json_files(json_dir: str, suffix: str) -> List[str]:
    files = [os.path.join(json_dir, f) for f in os.listdir(json_dir) if f.endswith(suffix)]
    return sorted(files)


def extract_example_id(g: Dict[str, Any], fname: str, fallback_idx: int) -> int:
    exid = None
    meta = g.get("meta", {})
    if isinstance(meta, dict):
        exid = meta.get("example_id", None)
        if isinstance(exid, str):
            try:
                exid = int(exid)
            except Exception:
                exid = None
    if isinstance(exid, int):
        return exid
    base = os.path.basename(fname)
    n = try_parse_leading_int(base)
    if isinstance(n, int):
        return n
    return fallback_idx + 1


# Main
def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_pt)), exist_ok=True)

    # Import your project builders (must provide embed_nodes, to_hetero)
    try:
        from graph_build import embed_nodes, to_hetero  # your implementations
        from graph_build import hash_vec, normalize_space  # noqa: F401
    except Exception as e:
        print("[ImportError] Please ensure graph_build.py is importable and provides embed_nodes/to_hetero")
        raise e

    embedder = None
    if int(args.embed) == 1:
        embedder = HFBertEmbedder(
            model_name=args.model_name,
            pooling=args.pooling,
            max_length=args.max_length,
            batch_size=args.batch_size,
            device=(None if args.device == "auto" else args.device)
        )

    files = collect_json_files(args.json_dir, args.file_suffix)
    if not files:
        raise FileNotFoundError(f"No *{args.file_suffix} found under {args.json_dir}")

    hetero_list: List[Tuple[int, Any]] = []

    pbar = tqdm(total=len(files), desc="Re-embed JSON graphs", unit="file")
    for idx, fp in enumerate(files):
        try:
            with open(fp, "r", encoding="utf-8") as f:
                g = json.load(f)

            exid = extract_example_id(g, fp, idx)

            # Embed + build heterodata via your project code
            emb_map = embed_nodes(embedder if int(args.embed) == 1 else None,
                                  g, dim_hash=args.hash_dim)
            hetero = to_hetero(g, emb_map)

            # ===== Attach essential attributes for RouterGNN & Trainer =====
            # 1) question / answer
            try:
                hetero.question_text = g.get("question", "")
                hetero.answer_text   = g.get("answer", "")
            except Exception:
                pass

            # 2) question type (JSON uses "question type" with a space!)
            try:
                qtype = g.get("question type", None)
                if isinstance(qtype, str) and qtype.strip():
                    hetero.question_type = qtype  # RouterGNN.forward expects this
            except Exception:
                pass

            # 3) agent names (Trainer expects a flat list of agent ids)
            try:
                agents = g.get("agents", [])
                if isinstance(agents, list):
                    hetero.agent_names = [str(a.get("id")) for a in agents if isinstance(a, dict) and a.get("id")]
            except Exception:
                pass

            # 4) meta/example_id
            try:
                hetero.example_id = int(exid)
                hetero.meta = g.get("meta", {})
            except Exception:
                pass

            hetero_list.append((exid, hetero))

        except Exception as e:
            print(f"[WARN] Failed on {fp}: {e}")

        pbar.update(1)
    pbar.close()

    # Sort by example id and save
    hetero_list.sort(key=lambda x: x[0])
    data_in_order = [h for _, h in hetero_list]
    torch.save(data_in_order, args.out_pt)

    print(f"[OK] Saved {len(data_in_order)} graphs (ordered by example_id) -> {args.out_pt}")
    print(f"[Info] Source JSON dir: {args.json_dir}")
    print(f"[Info] Embed mode: {'BERT' if int(args.embed)==1 else f'hash(dim={args.hash_dim})'}")

    # ------ Quick verification ------
    ver_n = max(0, int(args.verify_n))
    for i in range(min(ver_n, len(data_in_order))):
        d = data_in_order[i]
        q  = getattr(d, "question_text", None)
        qt = getattr(d, "question_type", None)
        an = getattr(d, "agent_names", None)
        ex = getattr(d, "example_id", None)
        print("\n[VERIFY]", {
            "i": i,
            "example_id": ex,
            "question": (q[:120] + "..." if isinstance(q, str) and len(q) > 120 else q),
            "question_type": qt,
            "num_agents": (len(an) if isinstance(an, list) else 0),
            "first_agents": (an[:5] if isinstance(an, list) else []),
        })


if __name__ == "__main__":
    main()
