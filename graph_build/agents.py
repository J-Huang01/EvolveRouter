# -*- coding: utf-8 -*-
import os, json, yaml, time
import regex as re
from typing import List, Dict, Any, Optional, Tuple, Set
from openai import OpenAI

# Backbones × Strategies → 24 agents (all use OpenAI)
BACKBONES: List[Dict[str, Any]] = [
    {
        "bb_id": "BACKBONE::mixtral_8x7b",
        "provider": "openai",
        "model": "gpt-4o-mini",
        "ctx": 32000,
        "desc": (
            "Behavioral profile for emulation:\n"
            "- Architecture: Sparse Mixture-of-Experts (8 experts, top-2 routing)\n"
            "- Priorities: long-context multi-hop recall; pick minimal BRIDGE entities that reduce hop length\n"
            "- Style: concise, schema-faithful; avoid redundancy; high precision on question-linked nodes\n"
            "- Risk control: resist OOD names; prefer edges with clear relation support"
        )
    },
    {
        "bb_id": "BACKBONE::llama3_8b_lite",
        "provider": "openai",
        "model": "gpt-4o-mini",
        "ctx": 8000,
        "desc": (
            "Behavioral profile for emulation:\n"
            "- Architecture: Llama 3 family, 8B instruction-tuned\n"
            "- Priorities: strict instruction following; stable low-latency selection\n"
            "- Style: exact schema output; prioritize entities explicitly mentioned in the question\n"
            "- Risk control: zero hallucinations; drop any candidate not in the provided list"
        )
    },
    {
        "bb_id": "BACKBONE::gpt_oss_20b",
        "provider": "openai",
        "model": "gpt-4o-mini",
        "ctx": 128000,
        "desc": (
            "Behavioral profile for emulation:\n"
            "- Architecture: open-weight 20B reasoning model\n"
            "- Priorities: deep but auditably concise planning distilled to final list\n"
            "- Style: structured, verifiable selection; prefer entities with strongest direct support\n"
            "- Risk control: aggressively reject invented names; if tie, choose more general bridge"
        )
    },
    {
        "bb_id": "BACKBONE::qwen2p5_7b_turbo",
        "provider": "openai",
        "model": "gpt-4o-mini",
        "ctx": 32000,
        "desc": (
            "Behavioral profile for emulation:\n"
            "- Architecture: modern 7B (RoPE, SwiGLU, RMSNorm), instruction-optimized\n"
            "- Priorities: coverage-first then deduplicate; cost-efficient long-context handling\n"
            "- Style: crisp structured outputs; emphasize relation-linked tags\n"
            "- Risk control: prefer candidates that appear in both question-hits and relation hubs"
        )
    },
]

STRATEGY_TEMPLATES: List[Dict[str, Any]] = [
    {"sid": "raw",           "role": "retriever",        "top_k": 30, "prompt":
     "You are a retrieval-focused QA agent.\nTask: Given a question, context, and a list of entity candidates with "
     "typed relations, select a minimal set of entities that directly support answering the question.\n\nRules:\n"
     "• Use ONLY the provided candidates and relations; no outside knowledge.\n"
     "• Select up to TOP_K entities; NEVER return an empty list.\n"
     "• Prefer entities explicitly mentioned in the question and strongly connected to likely answers.\n"
     "• Deduplicate results; use the exact candidate names.\n"
     "• OUTPUT MUST be JSON ONLY in the form: {\"entities\": [\"...\"]}."},
    {"sid": "cot",           "role": "reasoner",         "top_k": 40, "prompt":
     "You are a multi-hop reasoning expert agent.\nTask: Using the question, entity candidates, and relations, "
     "silently think step-by-step about possible multi-hop chains, then select the needed entities.\n\nRules:\n"
     "• Use ONLY the provided candidates and relations.\n"
     "• Select entities that serve as BRIDGES between question and answer.\n"
     "• Select up to TOP_K entities; NEVER return an empty list.\n"
     "• Deduplicate results; use the exact candidate names.\n"
     "• OUTPUT MUST be JSON ONLY in the form: {\"entities\": [\"...\"]}."},
    {"sid": "sc",            "role": "self_consistency", "top_k": 35, "prompt":
     "You are a self-consistency agent.\nTask: Independently sample multiple plausible entity selections for the given "
     "question and context, then internally perform majority voting to decide the final set.\n\nRules:\n"
     "• Use ONLY the provided candidates and relations.\n"
     "• Generate diverse candidate sets internally, then pick the majority-agreed entities.\n"
     "• Select up to TOP_K entities; NEVER return an empty list.\n"
     "• Deduplicate results; use the exact candidate names.\n"
     "• OUTPUT MUST be JSON ONLY in the form: {\"entities\": [\"...\"]}."},
    {"sid": "mad",           "role": "debate",           "top_k": 30, "prompt":
     "You are a debate-style agent that internally simulates two debaters and one judge.\n"
     "Process (INTERNAL, DO NOT SHOW):\n• Debater A proposes an entity set with evidence.\n"
     "• Debater B critiques or offers alternatives。\n• The Judge merges and trims to the final set.\n\nRules:\n"
     "• Use ONLY the provided candidates and relations。\n• Ensure the final set is well-supported and concise。\n"
     "• Select up to TOP_K entities; NEVER return an empty list。\n• Deduplicate results; use exact candidate names。\n"
     "• OUTPUT MUST be JSON ONLY in the form: {\"entities\": [\"...\"]}."},
    {"sid": "react_reflect", "role": "self_critique",    "top_k": 25, "prompt":
     "You are a reasoning agent with self-critique。\nProcess (INTERNAL, DO NOT SHOW):\n"
     "• Draft an entity selection plan (ReAct)。\n• Then act as a critic to check for errors or omissions。\n"
     "• Revise if needed and finalize the entity set。\n\nRules:\n"
     "• Use ONLY the provided candidates and relations。\n• Ensure coverage and remove redundancies。\n"
     "• Select up to TOP_K entities; NEVER return an empty list。\n• Deduplicate results; use exact candidate names。\n"
     "• OUTPUT MUST be JSON ONLY in the form: {\"entities\": [\"...\"]}."},
    {"sid": "summary",       "role": "summarizer",       "top_k": 20, "prompt":
     "You are a summarizing selector that internally simulates two independent agents (A and B), then merges outputs。\n"
     "Process (INTERNAL, DO NOT SHOW):\n• Agent A selects entities。\n• Agent B selects entities independently。\n"
     "• Summarizer compares A and B and chooses the better set。\n\nRules:\n"
     "• Use ONLY the provided candidates and relations。\n• Ensure concise, well-justified final set。\n"
     "• Select up to TOP_K entities; NEVER return an empty list。\n• Deduplicate results; use exact candidate names。\n"
     "• OUTPUT MUST be JSON ONLY in the form: {\"entities\": [\"...\"]}."},
]

def expand_agents(backbones: List[Dict[str, Any]] = BACKBONES,
                  strategies: List[Dict[str, Any]] = STRATEGY_TEMPLATES) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for bb in backbones:
        for st in strategies:
            out.append({
                "id": f"{bb['bb_id']}::AGENT::{st['sid']}",
                "role": st["role"],
                "top_k": st["top_k"],
                "prompt": st["prompt"],
                "backbone_id": bb["bb_id"],
                "provider": bb["provider"],
                "model": bb["model"],
                "ctx": bb.get("ctx", 8192),
                "strategy": st["sid"],
                "backbone_desc": bb.get("desc", "")
            })
    return out

# Config I/O
def _validate_agents(data: Any) -> List[Dict[str, Any]]:
    if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
        raise ValueError("agents config must be a list of dicts")
    for x in data:
        if "id" not in x or "role" not in x:
            raise ValueError("Each agent must include at least 'id' and 'role'")
        x.setdefault("prompt", ""); x.setdefault("top_k", 20)
    return data

def _safe_load_config(cfg_path: str) -> List[Dict[str, Any]]:
    with open(cfg_path, "r", encoding="utf-8") as f:
        return _validate_agents(yaml.safe_load(f) if cfg_path.endswith((".yaml",".yml")) else json.load(f))

def load_agents(cfg_path: Optional[str] = None) -> List[Dict[str, Any]]:
    if cfg_path and os.path.isfile(cfg_path):
        try:
            agents = _safe_load_config(cfg_path)
            print(f"[OK] Loaded {len(agents)} agents from {cfg_path}")
            return agents
        except Exception as e:
            print(f"[Warn] Failed to load agents from {cfg_path}: {e}. Falling back to expanded defaults.")
    agents = expand_agents(BACKBONES, STRATEGY_TEMPLATES)
    print(f"[OK] Using expanded default agents: {len(agents)}")
    return agents

# Utils
def _truncate(text: str, max_chars: int) -> str:
    if not text or len(text) <= max_chars: return text
    half = max_chars // 2
    return text[:half] + "\n...\n" + text[-half:]

def _try_extract_json_block(text: str) -> Optional[str]:
    if not text:
        return None
    s = text.strip()
    if s.startswith("{") and s.endswith("}"):
        return s
    m = re.search(r"\{(?:[^{}]|(?R))*\}", s)
    return m.group(0) if m else None

def _normalize_llm_output(raw: str, candidates: List[str], k: int) -> List[str]:
    candset = set(candidates)
    try:
        data = json.loads(raw or "{}")
    except Exception:
        raw_json = _try_extract_json_block(raw or "")
        if not raw_json:
            return []
        try:
            data = json.loads(raw_json)
        except Exception:
            return []
    sel = data.get("entities", [])
    if not isinstance(sel, list):
        return []
    out, seen = [], set()
    for name in sel:
        if isinstance(name, str):
            n = name.strip()
            if n in candset and n not in seen:
                out.append(n); seen.add(n)
                if len(out) >= k:
                    break
    return out

# OpenAI LLM Connector (synchronous version)
#  - Synchronous client OpenAI()
#  - Local TPM/RPM token bucket (synchronous)

# ---- Local rate and token estimation (synchronous) ----
_OPENAI_TPM_LIMIT = int(os.environ.get("OPENAI_TPM_LIMIT", "200000"))  # tokens per minute
_OPENAI_RPM_LIMIT = int(os.environ.get("OPENAI_RPM_LIMIT", "3000"))    # requests per minute

_tokens_used_this_minute = 0
_requests_used_this_minute = 0
_window_start_ts = time.time()

def _reset_rate_window_if_needed() -> None:
    global _tokens_used_this_minute, _requests_used_this_minute, _window_start_ts
    now = time.time()
    if now - _window_start_ts >= 60.0:
        _tokens_used_this_minute = 0
        _requests_used_this_minute = 0
        _window_start_ts = now

def _estimate_tokens(messages: List[Dict[str, str]], max_tokens: int) -> int:
    total_chars = 0
    for m in messages:
        c = m.get("content") or ""
        total_chars += len(c)
    prompt_tokens = (total_chars // 4) + 10 * len(messages) + 20
    return prompt_tokens + int(max_tokens)

def _throttle_until_available(messages: List[Dict[str, str]], max_tokens: int) -> None:
    global _tokens_used_this_minute, _requests_used_this_minute
    required = _estimate_tokens(messages, max_tokens)
    while True:
        _reset_rate_window_if_needed()
        tpm_ok = (_OPENAI_TPM_LIMIT <= 0) or (_tokens_used_this_minute + required <= _OPENAI_TPM_LIMIT)
        rpm_ok = (_OPENAI_RPM_LIMIT <= 0) or (_requests_used_this_minute + 1 <= _OPENAI_RPM_LIMIT)
        if tpm_ok and rpm_ok:
            _tokens_used_this_minute += required
            _requests_used_this_minute += 1
            return
        time.sleep(0.05)

# Global singleton client (reduce object and memory overhead)
# Supports Together AI via OPENAI_BASE_URL env var
def _make_client() -> Optional[OpenAI]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    base_url = os.environ.get("OPENAI_BASE_URL")
    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url)
    return OpenAI(api_key=api_key)

_CLIENT_SINGLETON: Optional[OpenAI] = _make_client()

# Default model: override with LLM_MODEL env var (e.g. "meta-llama/Llama-3-8b-chat-hf")
_DEFAULT_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

class AgentLLMConnector:
    def __init__(self, use_llm: bool = True, temperature: float = 0.0, max_tokens: int = 400):
        self.use_llm = bool(use_llm) and bool(os.environ.get("OPENAI_API_KEY"))
        self.model = _DEFAULT_MODEL
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = _CLIENT_SINGLETON if self.use_llm else None

    def choose(
        self,
        agent: Dict[str, Any],
        question: str,
        context: str,
        entity_names: List[str],
        entity_meta: Dict[str, Dict[str, Any]],
        rel_triples: Optional[List[Tuple[str, str, str]]] = None,
        top_k: Optional[int] = None
    ) -> List[str]:
        k = int(top_k or agent.get("top_k", 50))

        ent_block = "\n".join(
            f"- {n} :: type={entity_meta.get(n, {}).get('type','?')}, "
            f"mentions={int(entity_meta.get(n, {}).get('mentions',0))}, "
            f"is_qhit={int(entity_meta.get(n, {}).get('is_qhit',0))}, "
            f"is_support={int(entity_meta.get(n, {}).get('is_support',0))}"
            for n in entity_names
        )[:20000]
        rel_block = "" if not rel_triples else "\n".join(
            f"{s} --{r}--> {t}" for (s, r, t) in rel_triples[:800]
        )

        # ---- LLM path via OpenAI (synchronous) ----
        if self.use_llm and self._client is not None:
            backbone_desc = agent.get("backbone_desc", "")
            sys = (
                "TASK CLARIFICATION:\n"
                "- Read the question and context to identify entities that act as clues and connectors for solving the problem.\n"
                "- Prefer bridge/stepping-stone entities that help link the question to answers, not only final answers.\n"
                "- If answer entities are among candidates, include them as well, alongside the supporting clue entities.\n"
                "You MUST ROLEPLAY the specified Backbone Behavioral Contract exactly to make selections.\n"
                "NO chain-of-thought, NO explanations, NO markdown, NO code fences.\n"
                "Return JSON ONLY.\n"
                "\n"
                "STRICT OUTPUT CONTRACT v2:\n"
                "- Output a single JSON object exactly matching the schema: "
                '{"type":"object","required":["entities"],"properties":{"entities":{"type":"array","items":{"type":"string"},"minItems":1}}}\n'
                "- Key order does not matter. No extra keys. No trailing text.\n"
                "- Each item MUST be one of the provided candidate names (EXACT MATCH).\n"
                "- Length: 1..TOP_K. If more than TOP_K are valid, keep the best TOP_K and drop the rest.\n"
                "- If a chosen name is not in candidates, DROP it (do NOT rename). Ensure at least one item remains.\n"
            )

            usr = (
                f"=== Backbone Behavioral Contract (emulate this behavior) ===\n{backbone_desc}\n\n"
                f"AGENT_ROLE: {agent.get('role')}\nAGENT_STRATEGY: {agent.get('strategy')}\nTOP_K: {k}\n\n"
                f"QUESTION:\n{question}\n\n"
                f"CONTEXT (truncated):\n{_truncate(context, 4000)}\n\n"
                f"ENTITY_CANDIDATES (use EXACT names):\n{ent_block}\n\n"
                f"TYPED_RELATIONS (optional):\n{rel_block}\n\n"
                'Return ONLY:\n{"entities": ["<exact candidate>", "..."]}'
            )

            messages = [{"role": "system", "content": sys},
                        {"role": "user", "content": usr}]

            _throttle_until_available(messages, self.max_tokens)
            create_kwargs = dict(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            # json_object mode: supported by OpenAI & some Together models
            try:
                create_kwargs["response_format"] = {"type": "json_object"}
                resp = self._client.chat.completions.create(**create_kwargs)
            except Exception:
                # Fallback without response_format for models that don't support it
                create_kwargs.pop("response_format", None)
                resp = self._client.chat.completions.create(**create_kwargs)
            raw = (resp.choices[0].message.content or "").strip()
            picked = _normalize_llm_output(raw, entity_names, k)
            if picked:
                return picked

        # ---- Heuristic fallback ----
        sup = {n for n, m in entity_meta.items() if m.get("is_support", 0) == 1}
        qhit = {n for n, m in entity_meta.items() if m.get("is_qhit", 0) == 1}
        base = list(sup) + [n for n in qhit if n not in sup]
        rest = sorted(
            [n for n in entity_names if n not in set(base)],
            key=lambda n: (-int(entity_meta.get(n, {}).get('mentions', 0)), n.lower())
        )
        return (base + rest)[:k]
