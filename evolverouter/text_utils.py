# -*- coding: utf-8 -*-
import re
from collections import Counter

def normalize_space(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip())

def canon_for_match(s: str) -> str:
    s = normalize_space(s).lower()
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return normalize_space(s)

def exact_match(pred: str, gold: str) -> int:
    p_tokens = sorted(canon_for_match(pred).split())
    g_tokens = sorted(canon_for_match(gold).split())
    return int(p_tokens == g_tokens)

def f1_score(pred: str, gold: str) -> float:
    ps = canon_for_match(pred).split()
    gs = canon_for_match(gold).split()
    if len(ps) == 0 and len(gs) == 0:
        return 1.0
    if len(ps) == 0 or len(gs) == 0:
        return 0.0
    common = Counter(ps) & Counter(gs)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(ps)
    recall    = num_same / len(gs)
    return 2 * precision * recall / (precision + recall + 1e-9)
