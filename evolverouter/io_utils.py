# -*- coding: utf-8 -*-
import os, json, glob
import regex as re
from typing import Dict, Any, Tuple, Optional, List
from torch_geometric.data import HeteroData
import torch
from .text_utils import normalize_space
from collections import defaultdict

def load_pyg(pt_path: str) -> List[HeteroData]:
    data = torch.load(pt_path, map_location="cpu", weights_only=False)
    return data

def find_json_by_question(json_dir: str, question_text: str) -> Optional[str]:
    md = __import__("hashlib").md5(question_text.encode("utf-8")).hexdigest()[:12]
    pats = sorted(glob.glob(os.path.join(json_dir, f"*_{md}.graph.json")))
    return pats[0] if pats else None

def read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# Build agent subgraph prompt inputs
def truncate(s: str, max_chars: int = 3500) -> str:
    s = normalize_space(s)
    if len(s) <= max_chars:
        return s
    head = s[: max_chars // 2]
    tail = s[- max_chars // 2 :]
    return head + "\n...\n" + tail

def subgraph_blocks(graph_json: Dict[str, Any], agent_id: str,
                    include_q_edges: bool = True,
                    max_entities: int = 80,
                    max_relations: int = 400) -> Tuple[str, str]:
    """
    Minimal version using graph_json['rel_triples']:
      - ENTITIES: list entities managed by this agent (excluding type='REL')
      - RELATIONS: filter rel_triples to those between managed entities
      - Optionally includes QUESTION-entity anchor edges (q_ref/support)
    """
    ents  = graph_json.get("entities", []) or []
    edges = graph_json.get("edges", []) or []

    # --- entity metadata ---
    meta = {e.get("id"): e for e in ents if isinstance(e, dict) and e.get("id") is not None}
    def is_rel_node(nid: str) -> bool:
        return (nid in meta) and (str(meta[nid].get("type", "")).upper() == "REL")

    managed: set = set()
    for ed in edges:
        if isinstance(ed, dict) and ed.get("rel") == "manages" and ed.get("source") == agent_id:
            tgt = ed.get("target")
            if tgt in meta and not is_rel_node(tgt):
                managed.add(tgt)

    # ---------- ENTITIES block ----------
    lines = []
    for name in sorted(managed):
        m = meta.get(name, {})
        flags = []
        if m.get("is_positive", 0) == 1:
            flags.append("positive")
        line = f"- {name} :: type={m.get('type','?')}, mentions={m.get('mentions',0)}" \
               + (f", flags={','.join(flags)}" if flags else "")
        lines.append(line)
    if len(lines) > max_entities:
        lines = lines[:max_entities] + [f"- ... ({len(managed) - max_entities} more)"]
    entity_block = "\n".join(lines) if lines else "- (none)"

    rel_lines: List[str] = []
    rel_seen: set = set()

    rel_triples = graph_json.get("rel_triples") or []
    if isinstance(rel_triples, list):
        for tpl in rel_triples:
            if not isinstance(tpl, (list, tuple)) or len(tpl) != 3:
                continue
            a, r, b = tpl
            if (a in managed) and (b in managed):
                key = (a, str(r), b)
                if key in rel_seen:
                    continue
                rel_seen.add(key)
                rel_lines.append(f"{a} --{r}--> {b}")

    if include_q_edges:
        QUESTION_IDS = {"QUESTION::q", "QUESTION", "Q", "question"}
        for ed in edges:
            if not isinstance(ed, dict):
                continue
            a, b, r = ed.get("source"), ed.get("target"), ed.get("rel")
            if r in {"q_ref", "support"}:
                if a in QUESTION_IDS and (b in managed) and not is_rel_node(b):
                    rel_lines.append(f"QUESTION --{r}--> {b}")
                elif b in QUESTION_IDS and (a in managed) and not is_rel_node(a):
                    rel_lines.append(f"{a} --{r}--> QUESTION")

    if len(rel_lines) > max_relations:
        extra = len(rel_lines) - max_relations
        rel_lines = rel_lines[:max_relations] + [f"... ({extra} more relations)"]

    relation_block = "\n".join(rel_lines) if rel_lines else "(none)"
    return entity_block, relation_block

