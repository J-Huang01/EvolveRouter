# -*- coding: utf-8 -*-
from typing import List, Dict, Any, Optional, Tuple
from .utils import (
    normalize_space,
    extract_entities, semantic_entity_edges, extract_entities_and_semantic_edges,
    cooccurrence_edges,
    question_hit_entities,
    match_question_entities_sem,
)
from .agents import AgentLLMConnector

from concurrent.futures import ThreadPoolExecutor, as_completed

# ===== Pure synchronous: use a thread pool inside each sample to concurrently call multiple agents' LLMs =====
def agent_init_links_threaded(
    agents: List[Dict[str, Any]],
    question: str,
    context: str,
    entities: list,
    llm_connector: AgentLLMConnector,
    rel_triples_for_prompt=None,   # currently not used by choose; reserved placeholder
    add_edge_fn=None,
    max_agent_workers: int = 4,    # ← You set this: how many agents to run concurrently per sample
) -> Dict[str, List[str]]:
    """
    Synchronous + thread-pool agent->entity initialization.
    - Compatible with dataset-level parallelism: the dataset layer controls "samples concurrency" via
      process_dataset_parallel(..., max_workers=M); this function controls "in-sample agent concurrency"
      via max_agent_workers.
    - No global concurrency limiting; total concurrency ≈ M * max_agent_workers (bounded by number of agents per sample).
    Returns {agent_id: [entity_name, ...]}.
    """
    # Prepare entity metadata for agents (if outer layer already filtered, the passed entities are the "real entities")
    ent_meta = {
        e["id"]: {
            "type": e.get("type", "UNK"),
            "mentions": int(e.get("mentions", 0)),
            "is_support": 0,
            "is_qhit": int(e.get("is_qhit", 0)),
        } for e in entities
    }
    ent_names = [e["id"] for e in entities]

    agent_entity_links: Dict[str, List[str]] = {}
    max_agent_workers = max(1, int(max_agent_workers))

    def _choose(ag: Dict[str, Any]) -> Tuple[str, List[str]]:
        picked = llm_connector.choose(ag, question, context, ent_names, ent_meta)
        top_k = int(ag.get("top_k", 20))
        if isinstance(picked, (list, tuple)):
            picked = list(picked)[:top_k]
        else:
            picked = []
        # Add edges (use entity names directly)
        if add_edge_fn and picked:
            for name in picked:
                add_edge_fn(ag["id"], name, "manages", True)
                add_edge_fn(name, ag["id"], "managed_by", True)
        return ag["id"], picked

    # In-sample thread pool: run agents' choose concurrently (synchronous)
    with ThreadPoolExecutor(max_workers=max_agent_workers) as ex:
        futs = {ex.submit(_choose, ag): ag["id"] for ag in agents}
        for fut in as_completed(futs):
            agid = futs[fut]
            try:
                agid, chosen = fut.result()
            except Exception as e:
                print(f"[Error] Agent {agid} choose() failed:", e)
                chosen = []
            agent_entity_links[agid] = chosen

    return agent_entity_links


def build_graph_qa(
    sample: Dict[str, Any],
    nlp,
    embedder,
    agents: List[Dict[str, Any]],
    llm_connector: AgentLLMConnector,
    window_size: int = 0,
    top_k_sem: int = 6,
    min_sim: float = 0.35,
    use_llm: bool = True
) -> Optional[Dict[str, Any]]:
    question = normalize_space(sample.get("question",""))
    context  = normalize_space(sample.get("context","") or question)
    answer   = sample.get("answer")
    if not question:
        return None

    # —— Entity and relation extraction —— 
    ents_raw, inc_edges, triples_for_prompt = extract_entities_and_semantic_edges(
        nlp, context, max_entities=800
    )

    # Collect entities (including relation nodes)
    entities, seen = [], set()
    for e in ents_raw:
        eid = normalize_space(e.get("id", ""))
        if not eid or eid in seen:
            continue
        seen.add(eid)
        rec = {
            "id": eid,                              # normal entity name or "verb:center"
            "type": e.get("type", "ENT"),           # normal entity: original NER type; relation node: "REL"
            "mentions": int(e.get("mentions", 1)),
            "is_positive": 0,
        }
        if e.get("type") == "REL":
            rec["rel"] = e.get("rel", eid)          # text embedding for relation node (optional)
        entities.append(rec)

    # Count entities
    rel_num = sum(int(e.get("mentions", 1)) for e in entities if e.get("type") == "REL")
    entity_num = sum(1 for e in entities if e.get("type") != "REL")

    # Only "real entities" are used for direct question/agent links
    real_entity_names = {e["id"] for e in entities if e.get("type") != "REL"}

    edges: List[Dict[str, Any]] = []
    frozen_rels, trainable_rels = set(), set()
    def add(u, v, rel, frozen=True):
        edges.append({"source": u, "target": v, "rel": rel, "frozen": bool(frozen)})
        (frozen_rels if frozen else trainable_rels).add(rel)

    # Edge-as-node incoming edges
    for (src, tgt, rel) in inc_edges:
        add(src, tgt, rel, True)

    # Relation triples for LLM (text)
    rel_triples_for_prompt: List[Tuple[str, str, str]] = list(triples_for_prompt)

    # QUESTION ↔ Entities (only real entities)
    qhits = question_hit_entities(question, [{"id": n} for n in real_entity_names])
    qhit_list = sorted(qhits)
    for name in qhit_list:
        add("QUESTION::q", name, "q_ref", True)
        add(name, "QUESTION::q", "q_ref", True)
    question_entity_num = len(qhit_list)

    # —— Agent initialization: in-sample concurrency (synchronous) —— 
    entities_for_agents = [e for e in entities if e.get("type") != "REL"]
    agent_entity_links = agent_init_links_threaded(
        agents=agents,
        question=question,
        context=context,
        entities=entities_for_agents,
        llm_connector=llm_connector,
        rel_triples_for_prompt=rel_triples_for_prompt,
        add_edge_fn=lambda a,b,rel,frozen: add(a,b,rel,frozen),
        # You control in-sample agent concurrency:
        max_agent_workers=4,   # ← change this; e.g. set to 8
    )
    agent_entity_num = sum(len(v) for v in agent_entity_links.values())

    # Trainable q2agent candidates
    for ag in agents:
        add("QUESTION::q", ag["id"], "q2agent", False)
        add(ag["id"], "QUESTION::q", "q2agent_rev", False)

    return {
        "question": question,
        "answer": answer,
        "context": context,
        "entity_num": entity_num,
        "rel_num": rel_num,
        "agent_entity_num": agent_entity_num,
        "question_entity_num": question_entity_num,
        "entities": entities,
        "agents": agents,
        "edges": edges,
        "agent_entity_links": agent_entity_links,
        "question_linked_entities": qhit_list,
        "rel_triples": rel_triples_for_prompt,
        "meta": {
            "id": sample.get("id"),
            "frozen_rels": sorted(frozen_rels),
            "trainable_rels": sorted(trainable_rels),
        }
    }
