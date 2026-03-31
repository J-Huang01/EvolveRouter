# -*- coding: utf-8 -*-
import os, json, torch, asyncio, ast, re
from typing import Any
from tqdm import tqdm

from .agents import AgentLLMConnector
from .utils import md5
from .pyg_utils import embed_nodes, to_hetero
from .builders import build_graph_qa, agent_init_links_threaded

from concurrent.futures import ThreadPoolExecutor, as_completed



# ----------------- Utility functions -----------------
def _is_hf_dataset(obj):
    try:
        from datasets import Dataset
        return isinstance(obj, Dataset)
    except Exception:
        return False


def _take_first_n(ds, n):
    if _is_hf_dataset(ds):
        return ds.select(range(n))
    return ds[:n]


def _materialize(ds_obj):
    if _is_hf_dataset(ds_obj):
        return [ds_obj[i] for i in range(len(ds_obj))]
    return list(ds_obj)

def _parse_exid(exid_raw: str, fallback: int) -> int:
    exid_raw = (exid_raw or "").strip()
    try:
        return int(exid_raw)
    except Exception:
        m = re.search(r"(\d+)$", exid_raw)
        return int(m.group(1)) if m else fallback


# ----------------- CSV graph helpers (match agents/entities schema) -----------------

def _safe_literal_eval(txt: Any):
    if txt is None:
        return None
    if not isinstance(txt, str):
        return txt
    s = txt.strip()
    if not s:
        return None
    try:
        return ast.literal_eval(s)
    except Exception:
        return None


def _build_graph_from_csv_sample(sample, agents, llm_connector=None):
    """
    Build a graph dict from a CSV-based ngqa sample, compatible with embed_nodes / to_hetero.
    Also runs agent entity selection (LLM or heuristic) to produce manages/managed_by edges,
    matching the behavior of build_graph_qa for other datasets.
    """
    diff = str(sample.get("difficulty", "") or "").strip().lower()

    q = str(sample.get("question", "") or "")
    a = sample.get("answer", None)
    if a is not None:
        a = str(a)

    node_raw = sample.get("node_list_raw", "") or ""
    sem_raw  = sample.get("sem_edges_raw", "") or ""
    edge_raw = sample.get("edge_list_raw", "") or ""

    node_list_obj = _safe_literal_eval(node_raw)
    sem_edges_obj = _safe_literal_eval(sem_raw)
    edge_list_obj = _safe_literal_eval(edge_raw)

    # ---- entities ----
    # node_list format: [[id, {'name': <type>, 'attr': <entity_name>}], ...]
    entities = []
    seen_ent = set()
    if isinstance(node_list_obj, (list, tuple)):
        for item in node_list_obj:
            if not (isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], dict)):
                continue
            meta = item[1]
            ent_name = meta.get("attr", "")
            ent_type = meta.get("name", "")
            if ent_name is None:
                continue
            ent_id = str(ent_name).strip()
            if not ent_id or ent_id in seen_ent:
                continue
            seen_ent.add(ent_id)
            entities.append({
                "id": ent_id,
                "type": "" if ent_type is None else str(ent_type),
                "mentions": 1,
                "is_qhit": 0,
            })

    ent_ids = {e["id"] for e in entities}

    # ---- Build node-ID → entity-name mapping (for ID-based edge_list fallback) ----
    id_to_name = {}
    if isinstance(node_list_obj, (list, tuple)):
        for item in node_list_obj:
            if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], dict):
                nid = item[0]
                attr = item[1].get("attr", "")
                if attr is not None:
                    id_to_name[nid] = str(attr).strip()

    # ---- edges ----
    # sematic edge list format: [[src, rel, tgt], ...] where src/tgt are already entity strings
    edges = []
    context_triplets = []

    # helper: ensure endpoints exist as entities (prevents silently dropped edges in to_hetero)
    def _add_missing_entity(eid: str):
        nonlocal entities, ent_ids
        if eid and eid not in ent_ids:
            entities.append({"id": eid, "type": "UNK", "mentions": 1, "is_qhit": 0})
            ent_ids.add(eid)

    # If semantic edge list is available, use it directly (NGQA);
    # otherwise fall back to ID-based edge_list and resolve via node mapping (GLEN).
    triplet_source = sem_edges_obj
    use_id_edges = not isinstance(sem_edges_obj, (list, tuple)) or len(sem_edges_obj) == 0
    if use_id_edges and isinstance(edge_list_obj, (list, tuple)):
        triplet_source = edge_list_obj

    if isinstance(triplet_source, (list, tuple)):
        for tri in triplet_source:
            if isinstance(tri, (list, tuple)) and len(tri) == 3:
                s, r, t = tri
                # Resolve node IDs to entity names if using ID-based edge_list
                if use_id_edges:
                    s = id_to_name.get(s, str(s) if s is not None else "")
                    t = id_to_name.get(t, str(t) if t is not None else "")
                s = "" if s is None else str(s).strip()
                r = "" if r is None else str(r).strip()
                t = "" if t is None else str(t).strip()
                if not s or not t or not r:
                    continue

                # IMPORTANT: keep all edges; if endpoints are missing from node_list, add them as UNK nodes
                _add_missing_entity(s)
                _add_missing_entity(t)

                edges.append({"source": s, "target": t, "rel": r, "frozen": True})
                context_triplets.append([s, r, t])

    # ---- Build a text context string from triples (for agent LLM prompts) ----
    context_text = "\n".join(f"{s} --{r}--> {t}" for s, r, t in context_triplets)

    # ---- question links ----
    # Add bidirectional q_ref between QUESTION::q and:
    #   - first quoted entity in question text (if exists in ent_ids)
    #   - 'user' entity (if exists)
    qhit_entities = []
    if q:
        m = re.findall(r'"([^"]+)"', q)
        if m:
            ent = m[0].strip()
            if ent in ent_ids:
                edges.append({"source": "QUESTION::q", "target": ent, "rel": "q_ref", "frozen": True})
                edges.append({"source": ent, "target": "QUESTION::q", "rel": "q_ref", "frozen": True})
                qhit_entities.append(ent)
                # Mark is_qhit on the entity
                for e in entities:
                    if e["id"] == ent:
                        e["is_qhit"] = 1
        if "user" in ent_ids:
            edges.append({"source": "QUESTION::q", "target": "user", "rel": "q_ref", "frozen": True})
            edges.append({"source": "user", "target": "QUESTION::q", "rel": "q_ref", "frozen": True})
            qhit_entities.append("user")
            for e in entities:
                if e["id"] == "user":
                    e["is_qhit"] = 1

    # ---- agents ----
    agents_out = []
    for ag in (agents or []):
        if isinstance(ag, dict) and ag.get("id"):
            agents_out.append(ag)   # keep as-is
        else:
            continue

    # ---- Agent → Entity selection (LLM or heuristic, same as build_graph_qa) ----
    agent_entity_links = {}
    if agents_out and entities:
        entities_for_agents = [e for e in entities if e.get("type") != "REL"]

        def add_edge(a, b, rel, frozen):
            edges.append({"source": a, "target": b, "rel": rel, "frozen": bool(frozen)})

        if llm_connector is not None:
            agent_entity_links = agent_init_links_threaded(
                agents=agents_out,
                question=q,
                context=context_text,
                entities=entities_for_agents,
                llm_connector=llm_connector,
                rel_triples_for_prompt=context_triplets,
                add_edge_fn=lambda a, b, rel, frozen: add_edge(a, b, rel, frozen),
                max_agent_workers=4,
            )
        else:
            # No LLM connector: link all entities to all agents (simple fallback)
            ent_names = [e["id"] for e in entities_for_agents]
            for ag in agents_out:
                top_k = int(ag.get("top_k", 20))
                picked = ent_names[:top_k]
                agent_entity_links[ag["id"]] = picked
                for name in picked:
                    add_edge(ag["id"], name, "manages", True)
                    add_edge(name, ag["id"], "managed_by", True)

    # question → agent edges (trainable, same as build_graph_qa)
    for ag in agents_out:
        edges.append({"source": "QUESTION::q", "target": ag["id"], "rel": "q2agent", "frozen": False})
        edges.append({"source": ag["id"], "target": "QUESTION::q", "rel": "q2agent_rev", "frozen": False})

    agent_entity_num = sum(len(v) for v in agent_entity_links.values())

    g = {
        "question": q,
        "answer": a,
        "context": context_text,   # string, consistent with other datasets
        "entity_num": len([e for e in entities if e.get("type") != "REL"]),
        "rel_num": 0,
        "agent_entity_num": agent_entity_num,
        "question_entity_num": len(qhit_entities),
        "agents": agents_out,
        "entities": entities,
        "edges": edges,
        "agent_entity_links": agent_entity_links,
        "question_linked_entities": qhit_entities,
        "rel_triples": context_triplets,
        "meta": {
            "difficulty": diff or "medium",
            "frozen_rels": sorted(set(e["rel"] for e in edges if e.get("frozen", True))),
            "trainable_rels": sorted(set(e["rel"] for e in edges if not e.get("frozen", True))),
        },
    }
    return g


# ----------------- Single-sample graph construction (synchronous) -----------------
def _build_one_sample(sample, args, nlp, embedder, agents):
    
    # === CSV graph path (ngqa): agents/entities schema ===
    if ("node_list_raw" in sample) and ("sem_edges_raw" in sample):
        llm_connector = AgentLLMConnector(
            use_llm=bool(getattr(args, "use_llm", 1)),
            temperature=float(getattr(args, "llm_temp", 0.0)),
            max_tokens=int(getattr(args, "llm_max_tokens", 400)),
        )
        g = _build_graph_from_csv_sample(sample, agents, llm_connector=llm_connector)
        if g is None:
            return None, None
        emb_map = embed_nodes(embedder if getattr(args, "embed", 1) else None, g, dim_hash=getattr(args, "hash_dim", 256))
        hetero = to_hetero(g, emb_map)
        return g, hetero

    # === Standard NLP-based path (newsqa, hotpotqa, 2wiki, triviaqa) ===
    llm_connector = AgentLLMConnector(
        use_llm=bool(getattr(args, "use_llm", 1)),
        temperature=float(getattr(args, "llm_temp", 0.0)),
        max_tokens=int(getattr(args, "llm_max_tokens", 400)),
    )
    g = build_graph_qa(
        sample, nlp, embedder, agents, llm_connector,
        window_size=getattr(args, "window_size", 0),
        top_k_sem=getattr(args, "top_k_sem", 6),
        min_sim=getattr(args, "min_sim", 0.35),
    )
    if g is None:
        return None, None
    
    emb_map = embed_nodes(embedder if getattr(args, "embed", 1) else None, g, dim_hash=getattr(args, "hash_dim", 256))
    hetero = to_hetero(g, emb_map)
    return g, hetero


 
def process_dataset_parallel(ds, args, nlp, embedder, agents, max_workers: int = 4):
    """
    Parallel version: use a thread pool to build graphs concurrently
    """
    os.makedirs(args.out_json, exist_ok=True)
    graphs = []  # store (exid, data_obj) pairs
    kept = 0

    n_total = len(ds)
    limit = getattr(args, "limit", None)
    if (not limit) or (limit <= 0) or (limit > n_total):
        limit = n_total
    print(f"[AutoLimit] dataset size = {n_total}, using limit = {limit}")

    subset = _take_first_n(ds, limit)
    samples = _materialize(subset)

    def worker(idx, sample):
        exid_raw = str(sample.get("id", "")).strip()
        exid = _parse_exid(exid_raw, idx + 1)
        g, data_obj = _build_one_sample(sample, args, nlp, embedder, agents)
        return idx, exid, g, data_obj

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(worker, i, s): i for i, s in enumerate(samples)}
        pbar = tqdm(total=len(futures), desc="BuildGraphs", unit="sample")

        for fut in as_completed(futures):
            try:
                idx, exid, g, data_obj = fut.result()
                if g is None:
                    pbar.update(1)
                    continue

                # Write JSON
                g.setdefault("meta", {})
                g["meta"]["example_id"] = int(exid)
                seq = f"{exid:06d}"
                fname = f"{seq}_{md5(g['question'])}.graph.json"
                tmp = os.path.join(args.out_json, f".tmp_{seq}.json")
                dst = os.path.join(args.out_json, fname)
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(g, f, ensure_ascii=False)
                os.replace(tmp, dst)

                # Attach example_id to PyG Data
                try:
                    data_obj.example_id = int(exid)
                except Exception:
                    pass

                graphs.append((exid, data_obj))
                kept += 1
            except Exception as e:
                print("Error while processing sample:", e)

            pbar.update(1)

        pbar.close()

    # === Sort by id before saving ===
    graphs.sort(key=lambda x: x[0])
    graphs_in_order = [obj for _, obj in graphs]

    torch.save(graphs_in_order, args.out_pyg)
    print(f"[OK] Saved {len(graphs_in_order)} graphs (ordered by id) -> {args.out_pyg}")
    print(f"[Info] JSON graphs dir: {args.out_json}")


# ----------------- Sequential run entry -----------------
def process_dataset(ds, args, nlp, embedder, agents):
    os.makedirs(args.out_json, exist_ok=True)
    graphs = []     # store (exid, data_obj) pairs
    kept = 0

    n_total = len(ds)
    limit = getattr(args, "limit", None)
    if (not limit) or (limit <= 0) or (limit > n_total):
        limit = n_total
    print(f"[AutoLimit] dataset size = {n_total}, using limit = {limit}")

    subset = _take_first_n(ds, limit)
    samples = _materialize(subset)

    pbar = tqdm(total=len(samples), desc="BuildGraphs", unit="sample")

    for idx, sample in enumerate(samples):
        exid_raw = str(sample.get("id", "")).strip()
        exid = _parse_exid(exid_raw, idx + 1)

        try:
            g, data_obj = _build_one_sample(sample, args, nlp, embedder, agents)
            if g is None:
                pbar.update(1)
                continue

            # Write example_id into JSON
            g.setdefault("meta", {})
            g["meta"]["example_id"] = int(exid)

            # JSON files named by id (files will naturally sort numerically)
            seq = f"{exid:06d}"
            fname = f"{seq}_{md5(g['question'])}.graph.json"
            tmp = os.path.join(args.out_json, f".tmp_{seq}.json")
            dst = os.path.join(args.out_json, fname)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(g, f, ensure_ascii=False)
            os.replace(tmp, dst)

            # Also write id into data_obj for tracing/resorting after loading
            try:
                data_obj.example_id = int(exid)
            except Exception:
                pass

            # Save as (exid, data_obj)
            graphs.append((exid, data_obj))
            kept += 1
        except Exception as e:
            print("Error while processing sample:", e)

        pbar.update(1)

    pbar.close()

    # === Sort by id before saving ===
    graphs.sort(key=lambda x: x[0])                 # x = (exid, data_obj)
    graphs_in_order = [obj for _, obj in graphs]    # only take data_obj; order is by id

    torch.save(graphs_in_order, args.out_pyg)
    print(f"[OK] Saved {len(graphs_in_order)} graphs (ordered by id) -> {args.out_pyg}")
    print(f"[Info] JSON graphs dir: {args.out_json}")