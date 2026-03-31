import re, hashlib
from typing import List, Dict, Any, Tuple, Set, Optional
import numpy as np

_space_re = re.compile(r"\s+")
def normalize_space(t: str) -> str:
    return _space_re.sub(" ", str(t).strip())

def md5(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:12]

def hash_vec(text: str, dim=64):
    h = int(hashlib.md5(text.encode()).hexdigest(), 16)
    rng = np.random.default_rng(h % (2**32))
    v = rng.standard_normal(dim)
    v /= (np.linalg.norm(v) + 1e-9)
    return v

def extract_entities(nlp, text: str, max_entities=800):
    doc = nlp(text)
    ents=[]; seen={}
    for ent in doc.ents:
        name = normalize_space(ent.text)
        if not name: continue
        key = name.lower()
        if key not in seen:
            ents.append({"id": name, "type": ent.label_, "mentions": 1})
            seen[key] = len(ents)-1
        else:
            ents[seen[key]]["mentions"] += 1
        if len(ents) >= max_entities: break
    return ents


def extract_entities_and_semantic_edges(nlp, text: str, max_entities=800, max_per_pair: int = 1):
    """
    Edge-as-node (relation node id = semantic string):
      Returns:
        ents: original entities + relation nodes ({id: rel, type: "REL", mentions: count})
        inc_edges: [(a, rel, "inc:src"), (rel, b, "inc:tgt"), ...]
        triples_for_prompt: [(a, rel, b), ...] for LLM prompting
    """
    import re
    from collections import defaultdict

    def normalize_rel(rel: str) -> str:
        rel = (rel or "").strip().lower()
        rel = re.sub(r"\s+", " ", rel)
        return rel or "dep:related"

    doc = nlp(text)

    # === Entity extraction (consistent with original logic) ===
    ents = []
    seen_entity = {}
    for ent in doc.ents:
        name = normalize_space(ent.text)
        if not name:
            continue
        key = name.lower()
        if key not in seen_entity:
            ents.append({"id": name, "type": ent.label_ or "ENT", "mentions": 1})
            seen_entity[key] = len(ents) - 1
        else:
            ents[seen_entity[key]]["mentions"] += 1
        if len(seen_entity) >= max_entities:
            break

    # === In-sentence (a,b,rel) extraction (keep left-to-right order) ===
    pair2rel = {}  # key=(a,b) -> rel (at most one per pair)
    for sent in doc.sents:
        sent_ents = [e for e in sent.ents if e.text.strip()]
        if len(sent_ents) < 2:
            continue
        for i in range(len(sent_ents)):
            for j in range(i + 1, len(sent_ents)):
                a = normalize_space(sent_ents[i].text)
                b = normalize_space(sent_ents[j].text)
                if (not a) or (not b) or (a.lower() == b.lower()):
                    continue

                ha, hb = sent_ents[i].root, sent_ents[j].root
                cand = []
                tokens = set([ha, hb] + list(ha.ancestors) + list(hb.ancestors))
                for t in tokens:
                    if t.pos_ == "VERB":
                        cand.append(f"verb:{t.lemma_.lower()}")
                for t in tokens:
                    if t.dep_ in ("prep", "appos", "attr", "nsubj", "dobj", "pobj", "conj"):
                        cand.append(f"dep:{t.dep_.lower()}")

                rel = next((c for c in cand if c.startswith("verb:")), None) \
                      or next((c for c in cand if c.startswith("dep:")), None) \
                      or "dep:related"

                key = (a, b)
                if key not in pair2rel:
                    pair2rel[key] = normalize_rel(rel)

    # === Construct relation nodes (id = rel semantic string) and incident edges ===
    rel_mentions = defaultdict(int)
    for (a, b), rel in pair2rel.items():
        rel_mentions[rel] += 1

    # Relation nodes: type="REL", do not include src/tgt; id is the rel semantic string
    added_rels = set()
    for rel, m in rel_mentions.items():
        if rel in added_rels:
            continue
        ents.append({
            "id": rel,           # Key point: use the semantic string directly as node ID
            "type": "REL",
            "mentions": int(m),  # Number of (a,b) pairs connected by this relation
        })
        added_rels.add(rel)

    inc_edges = []
    triples_for_prompt = []
    for (a, b), rel in pair2rel.items():
        # a -> rel, rel -> b
        inc_edges.append((a,  rel, "inc:src"))
        inc_edges.append((rel, b,  "inc:tgt"))
        triples_for_prompt.append((a, rel, b))

    return ents, inc_edges, triples_for_prompt




def question_hit_entities(question: str, entities: List[Dict[str,Any]]) -> Set[str]:
    ql = question.lower()
    hits=set()
    for e in entities:
        name=e["id"]
        if name.lower() in ql or any(tok and tok.lower() in ql for tok in name.split()):
            hits.add(name)
    return hits

