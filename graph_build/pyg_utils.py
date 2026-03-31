# -*- coding: utf-8 -*-
import re
from collections import defaultdict
from typing import Dict, Any
import torch
from torch_geometric.data import HeteroData
from .utils import normalize_space, hash_vec

def embed_nodes(embedder, graph: Dict[str,Any], dim_hash: int = 64) -> Dict[str, torch.Tensor]:
    texts = ["QUESTION::q"] + [a["id"] for a in graph["agents"]] + [e["id"] for e in graph["entities"]]
    if embedder is not None:
        vecs = embedder.encode(texts, normalize_embeddings=True)
    else:
        vecs = [hash_vec(t, dim_hash) for t in texts]
    return { t: torch.tensor(v, dtype=torch.float) for t,v in zip(texts, vecs) }

def to_hetero(graph: Dict[str,Any], emb_map: Dict[str,torch.Tensor]) -> HeteroData:
    hetero = HeteroData()
    dim = next(iter(emb_map.values())).shape[0]

    hetero["question"].x = emb_map["QUESTION::q"].unsqueeze(0)

    agent_ids=[a["id"] for a in graph["agents"]]
    hetero["agent"].x = torch.stack([emb_map[i] for i in agent_ids], dim=0) if agent_ids else torch.zeros((0,dim))

    ent_ids=[e["id"] for e in graph["entities"]]
    hetero["entity"].x = torch.stack([emb_map[i] for i in ent_ids], dim=0) if ent_ids else torch.zeros((0,dim))

    ent_map={nid:i for i,nid in enumerate(ent_ids)}
    agent_map={nid:i for i,nid in enumerate(agent_ids)}

    buckets=defaultdict(lambda:([],[]))
    trainable_masks=defaultdict(list)
    def B(st, rel, dt, s, d, trainable: bool):
        buckets[(st,rel,dt)][0].append(s)
        buckets[(st,rel,dt)][1].append(d)
        trainable_masks[(st,rel,dt)].append(1 if trainable else 0)

    for ed in graph["edges"]:
        a,b,rel = ed["source"], ed["target"], ed["rel"]
        frozen = bool(ed.get("frozen", True))
        trainable = (not frozen)
        if a == "QUESTION::q" and b in ent_map and rel in ("q_ref","support"):
            B("question", rel, "entity", 0, ent_map[b], trainable)
        elif a in ent_map and b == "QUESTION::q" and rel in ("q_ref","support"):
            B("entity", rel, "question", ent_map[a], 0, trainable)
        elif a in agent_map and b in ent_map and rel == "manages":
            B("agent", "manages", "entity", agent_map[a], ent_map[b], trainable)
        elif a in ent_map and b in agent_map and rel == "managed_by":
            B("entity", "managed_by", "agent", ent_map[a], agent_map[b], trainable)
        elif a in ent_map and b in ent_map:
            B("entity", rel, "entity", ent_map[a], ent_map[b], trainable)
        elif a == "QUESTION::q" and b in agent_map and rel == "q2agent":
            B("question", "q2agent", "agent", 0, agent_map[b], trainable)
        elif a in agent_map and b == "QUESTION::q" and rel == "q2agent_rev":
            B("agent", "q2agent_rev", "question", agent_map[a], 0, trainable)

    for (stype,rel,dtype), (s_list,d_list) in buckets.items():
        hetero[(stype,rel,dtype)].edge_index = torch.tensor([s_list, d_list], dtype=torch.long)
        hetero[(stype,rel,dtype)].trainable_mask = torch.tensor(trainable_masks[(stype,rel,dtype)], dtype=torch.uint8)

    pos_set = { e["id"] for e in graph["entities"] if e.get("is_positive",0) == 1 }
    hetero["entity"].pos_mask = torch.tensor([1 if eid in pos_set else 0 for eid in ent_ids], dtype=torch.uint8)

    def _canon(s: str) -> str:
        s = normalize_space(str(s)).lower()
        s = re.sub(r"[^a-z0-9 ]", "", s)
        return normalize_space(s)

    answer = graph.get("answer", None)
    ans_mask = [0]*len(ent_ids)
    if isinstance(answer, str) and answer.strip():
        cand = {_canon(answer)}
        v2 = _canon(answer.split('(')[0]) if '(' in answer else ""
        if v2: cand.add(v2)
        v3 = _canon(answer.split(',')[0]) if ',' in answer else ""
        if v3: cand.add(v3)

        norm2idx={}
        for i,name in enumerate(ent_ids):
            variants = [name, name.split('(')[0], name.split(',')[0]]
            for v in variants:
                key=_canon(v)
                if key and key not in norm2idx: norm2idx[key] = i

        found = set(i for k in cand if k in norm2idx for i in [norm2idx[k]])
        if not found:
            ent_canon=[_canon(n) for n in ent_ids]
            for i,en in enumerate(ent_canon):
                if any((k and (k in en or en in k)) for k in cand): found.add(i)

        if not found and cand:
            toks_ans=set(next(iter(cand)).split())
            best_i, best = -1, 0.0
            ent_canon=[_canon(n) for n in ent_ids]
            for i,en in enumerate(ent_canon):
                toks_en=set(_canon(en).split())
                if not toks_en: continue
                inter=len(toks_ans & toks_en)
                union=len(toks_ans | toks_en)
                score=inter/union if union else 0.0
                if score > best:
                    best, best_i = score, i
            if best >= 0.6 and best_i >= 0: found.add(best_i)

        for i in found: ans_mask[i]=1

    hetero["entity"].answer_mask = torch.tensor(ans_mask, dtype=torch.uint8)
    hetero.agent_names = agent_ids
    hetero.entity_names = ent_ids
    hetero.sample_id = graph.get("meta",{}).get("id")
    hetero.question_text = graph.get("question")
    hetero.answer_text = graph.get("answer")
    return hetero
