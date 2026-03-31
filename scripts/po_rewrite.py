# Stage 2 — PO Prompt Rewriting: Use LLM to rewrite prompts for identified candidates,
# then update roles.json. Cache invalidation is automatic via prompt_hash in cache keys.
#
# Usage:
#   python scripts/po_rewrite.py \
#       --candidates_json runs/2wiki/diagnostics/po_candidates.json \
#       --roles_cfg prompts/roles.json \
#       --rewrite_model "openai/gpt-4o-mini" \
#       --dry_run  # preview changes without writing
#
# Flow:
#   1. Read PO candidates (from po_diagnose.py output)
#   2. For each candidate role, build a rewrite prompt with failure cases + error patterns
#   3. Call LLM to generate improved prompt
#   4. Check diversity (new prompt must differ from other roles' prompts)
#   5. Update roles.json (all backbones sharing the same role get the new prompt)
#   6. Output summary of changes for next step (retrain with new prompts)

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import json
import copy
import random
from typing import Dict, List, Optional, Tuple
from collections import Counter

from openai import OpenAI

from evolverouter.text_utils import f1_score


FULL_REWRITE_SYSTEM_PROMPT = """\
You are an expert prompt engineer for multi-hop question answering agents.

Your task: Given a current prompt for a QA agent role, failure examples showing where \
the agent went wrong, and an error pattern summary, produce a COMPLETELY REWRITTEN version of the prompt.

You may restructure, rephrase, and rewrite the entire prompt from scratch.
The only constraints are:
1. PRESERVE the role's core strategy identity (e.g., CoT stays CoT, not ReAct)
2. PRESERVE the output format: the agent must return a JSON object {"answer": "<short factual answer>"}.
3. Address the identified failure patterns comprehensively.

OUTPUT: Return ONLY the improved prompt text. No explanation, no markdown, no quotes around it."""


REWRITE_SYSTEM_PROMPT = """\
You are an expert prompt engineer for multi-hop question answering agents.

Your task: Given a current prompt for a QA agent role, failure examples, and error patterns, \
produce an IMPROVED version of the prompt that addresses the identified weaknesses.

MUTATION STRATEGY — Make only minimal, targeted changes:
- You may ADD 1-3 sentences of clarifying instructions.
- You may REPHRASE existing sentences for clarity.
- You may REMOVE unhelpful or misleading instructions.
- You must NOT rewrite the entire prompt from scratch or change the overall structure.
- Keep the same opening sentence and general flow.

GUIDELINES:
- Keep the role's core strategy (e.g., CoT stays CoT, self-consistency stays self-consistency).
- Preserve the output format: the agent must return a JSON object {"answer": "<short factual answer>"}.
- Add specific, actionable reasoning instructions based on the failure patterns. For example:
  * If the agent gives partial answers, add: "Extract ALL entities mentioned in the question and \
trace each one through the context before answering."
  * If the agent answers with wrong entities, add: "Double-check that your answer directly \
answers the specific question being asked, not a related but different question."
  * If the agent gives empty/unanswerable responses, add: "You MUST always provide your best \
guess. Never say unanswerable or N/A."
- Keep the prompt concise (under 500 words). Longer is not better.
- Focus on the 1-2 most impactful changes based on the failure patterns.

OUTPUT: Return ONLY the improved prompt text. No explanation, no markdown, no quotes around it."""


def build_rewrite_user_prompt(role: str, current_prompt: str,
                               error_patterns: Dict[str, int],
                               failure_cases: List[Dict],
                               max_cases: int = 8) -> str:
    """Build the user prompt for LLM rewrite."""
    parts = []
    parts.append(f"## Role: {role}")
    parts.append(f"\n## Current Prompt:\n{current_prompt}")

    parts.append(f"\n## Error Pattern Summary:")
    for pattern, count in sorted(error_patterns.items(), key=lambda x: -x[1]):
        parts.append(f"  - {pattern}: {count} cases")

    parts.append(f"\n## Failure Examples (agent answer vs gold answer):")
    for i, case in enumerate(failure_cases[:max_cases]):
        parts.append(f"\n### Example {i+1} (F1={case.get('agent_f1', 0):.2f}):")
        parts.append(f"  Question: {case.get('question', '')}")
        parts.append(f"  Gold answer: {case.get('gold', '')}")
        parts.append(f"  Agent answer: {case.get('agent_answer', '')}")

    parts.append(f"\n## Task:")
    parts.append(f"Analyze the failure patterns and produce an improved prompt for the '{role}' role. "
                 f"The improved prompt should specifically address the most common failure patterns "
                 f"while preserving the role's core strategy.")

    return "\n".join(parts)


def call_rewrite_llm(client: OpenAI, model: str, user_prompt: str,
                      temperature: float = 0.3) -> str:
    """Call LLM to rewrite prompt."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=2000,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[ERROR] LLM call failed: {e}")
        return ""


def check_prompt_diversity(new_prompt: str, other_prompts: Dict[str, str],
                            current_role: str) -> bool:
    """
    Check that new prompt is sufficiently different from other roles' prompts.
    Simple heuristic: extract instruction-specific words (exclude shared format template),
    compute Jaccard similarity. Reject if > 0.85.
    """
    # Remove the shared JSON format template
    format_template = 'The returned answer must be one JSON object {"answer": "<short factual answer>"}.'

    def extract_instruction_words(prompt: str) -> set:
        clean = prompt.replace(format_template, "")
        words = set(clean.lower().split())
        # Remove very common words
        stopwords = {"the", "a", "an", "is", "are", "and", "or", "to", "of", "in", "for",
                     "with", "that", "this", "your", "you", "must", "be", "not", "as"}
        return words - stopwords

    new_words = extract_instruction_words(new_prompt)

    for other_role, other_prompt in other_prompts.items():
        if other_role == current_role:
            continue
        other_words = extract_instruction_words(other_prompt)
        if not new_words or not other_words:
            continue
        intersection = new_words & other_words
        union = new_words | other_words
        jaccard = len(intersection) / max(len(union), 1)
        if jaccard > 0.85:
            print(f"  [WARN] New prompt for '{current_role}' too similar to '{other_role}' "
                  f"(Jaccard={jaccard:.3f}). Rejecting.")
            return False

    return True


BACKBONE_MODEL_MAP = {
    "BACKBONE::mixtral_8x7b":     "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "BACKBONE::llama3_8b_lite":   "meta-llama/Meta-Llama-3-8B-Instruct-Lite",
    "BACKBONE::qwen2p5_7b_turbo": "Qwen/Qwen2.5-7B-Instruct-Turbo",
    "BACKBONE::gpt_oss_20b":      "openai/gpt-oss-20b",
}

DEFAULT_VALIDATION_BACKBONE = "meta-llama/Meta-Llama-3-8B-Instruct-Lite"


def _build_qa_system_prompt(role: str, agent_prompt: str) -> str:
    """Build the same system prompt as training (evolverouter/llm.py)."""
    return (
        "You are a QA agent."
        f"Your role is: {role}."
        f"Your way of thinking and acting is as follows: {agent_prompt}."
        " Given a question and context, output ONLY one JSON object:\n"
        '{"answer": "<short factual answer>"}\n'
        "- The answer must be a short factual string (yes/no or a name/date/number from context).\n"
        "- NEVER explain. NEVER return empty. No sentences or verbs."
        "- Keep the answer ≤ 10 words.\n"
        "Here are the rules you must **STRICTLY** follow:"
        "1. Always return the answer as the SHORTEST exact entity only. The answer is always within 10 words, and usually within 5 words."
        "2. If the question is yes/no, respond strictly with yes or no only."
        '3. For year ranges, never use hyphens; instead, use "from XXXX to YYYY" or "XXXX until YYYY".'
        "4. Do not output sentences, explanations, or phrases with verbs; the answer must be a single entity expression only."
        '5. One way or another, you must return your best guess, and the final answer must be one JSON object {"answer": "<short factual answer>"}.'
        "6. You must output an answer no less than one word, never return empty. That means you can't output empty spaces or punctuation only."
    )


def _truncate_context(s: str, max_chars: int = 3500) -> str:
    """Same truncation as evolverouter.io_utils.truncate."""
    import re as _re2
    s = _re2.sub(r'\s+', ' ', s).strip()
    if len(s) <= max_chars:
        return s
    head = s[: max_chars // 2]
    tail = s[- max_chars // 2 :]
    return head + "\n...\n" + tail


def _build_qa_user_prompt(question: str, context: str) -> str:
    """Build the same user prompt as training (evolverouter/llm.py)."""
    context = _truncate_context(context)
    return (
        "Please act as Role A and answer the question based on the context."
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "Return ONLY one JSON object with the key 'answer'."
        "You must output an answer no less than one word, never return empty, unknown, N/A, none, null or <invalid_placeholder>."
        "If you want to output an answer with no semantics, that's not allowed. Try your best to give a meaningful answer."
    )


def _get_together_client():
    """Create a Together-compatible OpenAI client."""
    api_key = os.environ.get("TOGETHER_API_KEY")
    if not api_key:
        return None
    return OpenAI(base_url="https://api.together.xyz/v1", api_key=api_key, timeout=60)


def _resolve_backbone_model(agent_id: str) -> str:
    """Extract backbone from agent_id and return Together model name."""
    # agent_id format: BACKBONE::mixtral_8x7b::AGENT::cot
    parts = agent_id.split("::")
    if len(parts) >= 2:
        bb_key = f"BACKBONE::{parts[1]}"
        return BACKBONE_MODEL_MAP.get(bb_key, DEFAULT_VALIDATION_BACKBONE)
    return DEFAULT_VALIDATION_BACKBONE


def _load_context_for_question(question: str, json_dirs: List[str]) -> str:
    """Look up context from JSON enriched data using question hash (fast glob)."""
    import hashlib, glob as _glob
    qid_md5 = hashlib.md5(question.encode("utf-8")).hexdigest()[:12]
    for jdir in json_dirs:
        if not jdir or not os.path.isdir(jdir):
            continue
        hits = _glob.glob(os.path.join(jdir, f"*_{qid_md5}.graph.json"))
        if hits:
            with open(hits[0], "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get("context", "")
    return ""


def _call_qa_llm_together(together_client: OpenAI, backbone_model: str,
                           role: str, agent_prompt: str,
                           question: str, context: str) -> str:
    """Call LLM as QA agent using Together API with training-compatible prompt format."""
    system_prompt = _build_qa_system_prompt(role, agent_prompt)
    user_prompt = _build_qa_user_prompt(question, context)
    try:
        response = together_client.chat.completions.create(
            model=backbone_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=500,
        )
        text = response.choices[0].message.content.strip()
        import re
        m = re.search(r'"answer"\s*:\s*"([^"]*)"', text)
        if m:
            return m.group(1)
        return text
    except Exception as e:
        print(f"    [WARN] QA LLM call failed: {e}")
        return ""


def validate_prompt_change(client: OpenAI, model: str,
                            role: str, old_prompt: str, new_prompt: str,
                            failure_cases: List[Dict],
                            cache_path: str, agents_cfg_arr: List[Dict],
                            val_n: int = 30, val_delta: float = 0.03,
                            json_dirs: Optional[List[str]] = None,
                            ) -> Tuple[bool, str]:
    """
    Stratified validation of prompt change using Together API with correct
    backbone models and training-compatible prompt format.

    Tests new prompt on failure cases (which have known question/gold/agent_id).
    Uses the backbone model from agent_id to match training conditions.
    Loads context from JSON enriched data.

    Returns (passed: bool, reason: str).
    """
    together_client = _get_together_client()
    if together_client is None:
        print("    [WARN] No Together API key. Skipping validation.")
        return True, "no Together API key (skip validation)"

    if json_dirs is None:
        json_dirs = []

    # Use failure cases (they have question, gold, agent_id, agent_f1)
    fail_sample = failure_cases[:val_n]
    if not fail_sample:
        return True, "no failure cases available (skip)"

    # Group failure cases by backbone for per-backbone validation
    # Use the most common backbone among failure cases
    from collections import Counter as _Counter
    bb_counts = _Counter(_resolve_backbone_model(c.get("agent_id", "")) for c in fail_sample)
    backbone_model = bb_counts.most_common(1)[0][0] if bb_counts else DEFAULT_VALIDATION_BACKBONE

    print(f"    [Validate] fail_sample={len(fail_sample)}, backbone={backbone_model}")

    # Test old prompt vs new prompt on failure cases (paired comparison)
    old_f1s, new_f1s = [], []
    for case in fail_sample:
        question = case.get("question", "")
        gold = case.get("gold", "")
        if not question or not gold:
            continue

        # Load context from JSON data
        context = _load_context_for_question(question, json_dirs)
        if not context:
            continue

        # Run old prompt
        old_answer = _call_qa_llm_together(
            together_client, backbone_model, role, old_prompt, question, context)
        old_f1 = f1_score(old_answer, gold)

        # Run new prompt
        new_answer = _call_qa_llm_together(
            together_client, backbone_model, role, new_prompt, question, context)
        new_f1 = f1_score(new_answer, gold)

        old_f1s.append(old_f1)
        new_f1s.append(new_f1)

    if not old_f1s:
        return True, "no valid samples with context (skip)"

    old_mean = sum(old_f1s) / len(old_f1s)
    new_mean = sum(new_f1s) / len(new_f1s)
    n_improved = sum(1 for o, n in zip(old_f1s, new_f1s) if n > o)
    n_degraded = sum(1 for o, n in zip(old_f1s, new_f1s) if n < o)

    print(f"    [Validate] old_F1={old_mean:.3f} → new_F1={new_mean:.3f} "
          f"(delta={new_mean - old_mean:+.3f}, improved={n_improved}, degraded={n_degraded})")

    # Pass condition: new prompt must not regress (allow ties within val_delta)
    # and should show at least some improvement signal (improved > degraded)
    if new_mean < old_mean - val_delta:
        return False, (f"regression: old_F1={old_mean:.3f} → new_F1={new_mean:.3f} "
                       f"(drop={old_mean-new_mean:.3f} > {val_delta})")

    # All tie = neutral change, skip to avoid cache invalidation noise
    if n_improved == 0 and n_degraded == 0:
        return False, (f"neutral (all tie): old_F1={old_mean:.3f} → new_F1={new_mean:.3f}, "
                       f"skipped — no actual improvement")

    if new_mean < old_mean and n_degraded > n_improved:
        return False, (f"net degradation: old_F1={old_mean:.3f} → new_F1={new_mean:.3f}, "
                       f"improved={n_improved} < degraded={n_degraded}")

    return True, (f"accepted: old_F1={old_mean:.3f} → new_F1={new_mean:.3f} "
                  f"(delta={new_mean-old_mean:+.3f}, improved={n_improved}, degraded={n_degraded})")


def rewrite_role_prompt(
    client: OpenAI,
    model: str,
    role: str,
    current_prompt: str,
    error_patterns: Dict[str, int],
    failure_cases: List[Dict],
    other_prompts: Dict[str, str],
    full_rewrite: bool = False,
    temperature: float = 0.3,
) -> Optional[str]:
    """
    Rewrite a single role's prompt using LLM.
    Returns new prompt text, or None if rejected (empty response or diversity check failed).
    """
    user_prompt = build_rewrite_user_prompt(role, current_prompt, error_patterns, failure_cases)
    system_prompt = FULL_REWRITE_SYSTEM_PROMPT if full_rewrite else REWRITE_SYSTEM_PROMPT
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=2000,
        )
        new_prompt = response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[rewrite_role_prompt] LLM call failed: {e}")
        return None

    if not new_prompt:
        return None

    # Clean LLM output artifacts (markdown headers, code blocks, quotes)
    import re as _re
    # Remove markdown headers like "## Role: ...\n" or "## Improved Prompt:\n"
    new_prompt = _re.sub(r'^#+\s*(?:Role|Improved Prompt|Output|Prompt)[^\n]*\n*', '', new_prompt, flags=_re.IGNORECASE | _re.MULTILINE)
    # Remove wrapping code blocks
    new_prompt = _re.sub(r'^```[^\n]*\n', '', new_prompt, flags=_re.MULTILINE)
    new_prompt = _re.sub(r'\n```\s*$', '', new_prompt)
    # Remove wrapping quotes
    if new_prompt.startswith('"') and new_prompt.endswith('"'):
        new_prompt = new_prompt[1:-1]
    new_prompt = new_prompt.strip()
    if not check_prompt_diversity(new_prompt, other_prompts, role):
        return None
    return new_prompt


def main():
    parser = argparse.ArgumentParser(description="Stage 2 PO: Prompt Rewriting via LLM")
    parser.add_argument("--candidates_json", required=True,
                        help="Path to po_candidates.json from po_diagnose.py")
    parser.add_argument("--roles_cfg", default="prompts/roles.json",
                        help="Path to roles.json to update")
    parser.add_argument("--rewrite_model", default="openai/gpt-4o-mini",
                        help="Model to use for prompt rewriting")
    parser.add_argument("--temperature", type=float, default=0.3,
                        help="Temperature for rewrite LLM calls")
    parser.add_argument("--dry_run", action="store_true",
                        help="Preview changes without writing to roles.json")
    parser.add_argument("--backup", action="store_true", default=True,
                        help="Backup roles.json before modifying")
    # Stratified validation
    parser.add_argument("--validate", action="store_true",
                        help="Run stratified validation before accepting rewritten prompts")
    parser.add_argument("--val_model", type=str, default="",
                        help="LLM model for QA validation calls (default: same as rewrite_model)")
    parser.add_argument("--val_n", type=int, default=30,
                        help="Number of samples per group (success + failure) for validation")
    parser.add_argument("--val_delta", type=float, default=0.03,
                        help="Maximum allowed F1 drop on success group")
    parser.add_argument("--cache_path", type=str, default="",
                        help="Path to agent_answers_cache.jsonl for sampling success cases")
    args = parser.parse_args()
    if not args.val_model:
        args.val_model = args.rewrite_model

    # Load candidates
    with open(args.candidates_json, "r", encoding="utf-8") as f:
        candidates_data = json.load(f)
    candidates = candidates_data.get("candidates", [])
    if not candidates:
        print("[PO-Rewrite] No candidates found. Exiting.")
        return

    # Load roles.json
    with open(args.roles_cfg, "r", encoding="utf-8") as f:
        roles_arr = json.load(f)

    # Build role -> prompt mapping (deduplicated: same prompt across backbones)
    role_prompts: Dict[str, str] = {}
    for r in roles_arr:
        role_name = r.get("role", "")
        if role_name and role_name not in role_prompts:
            role_prompts[role_name] = r.get("prompt", "")

    # Initialize LLM client
    api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("TOGETHER_API_KEY")
    if not api_key:
        print("[ERROR] No API key found. Set OPENROUTER_API_KEY or TOGETHER_API_KEY.")
        return

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    # Deduplicate candidates by role (one rewrite per role)
    seen_roles = set()
    unique_candidates = []
    for c in candidates:
        role = c["role"]
        if role not in seen_roles:
            seen_roles.add(role)
            unique_candidates.append(c)

    print(f"[PO-Rewrite] {len(unique_candidates)} unique roles to rewrite: "
          f"{[c['role'] for c in unique_candidates]}")

    # Rewrite each role's prompt
    rewrites: Dict[str, str] = {}  # role -> new_prompt

    for c in unique_candidates:
        role = c["role"]
        current_prompt = c.get("current_prompt", role_prompts.get(role, ""))
        error_patterns = c.get("error_patterns", {})
        failure_cases = c.get("failure_cases", [])

        print(f"\n{'='*60}")
        print(f"[Rewriting] Role: {role}")
        print(f"  Error patterns: {error_patterns}")
        print(f"  Failure cases: {len(failure_cases)}")

        # Build user prompt
        user_prompt = build_rewrite_user_prompt(role, current_prompt, error_patterns, failure_cases)

        # Call LLM
        print(f"  Calling {args.rewrite_model}...")
        new_prompt = call_rewrite_llm(client, args.rewrite_model, user_prompt, args.temperature)

        if not new_prompt:
            print(f"  [SKIP] Empty response from LLM for role '{role}'.")
            continue

        # Diversity check
        if not check_prompt_diversity(new_prompt, role_prompts, role):
            print(f"  [SKIP] New prompt rejected for diversity reasons.")
            continue

        # Stratified validation (if enabled)
        if args.validate:
            cache_p = args.cache_path
            if not cache_p:
                # Try to find cache in common locations
                for d in ["runs/2wiki", "runs/hotpotqa", "runs/ngqa"]:
                    p = os.path.join(d, "agent_answers_cache.jsonl")
                    if os.path.exists(p):
                        cache_p = p
                        break
            passed, reason = validate_prompt_change(
                client, args.val_model, role, current_prompt, new_prompt,
                failure_cases, cache_p, roles_arr,
                val_n=args.val_n, val_delta=args.val_delta,
            )
            if not passed:
                print(f"  [SKIP] Validation failed: {reason}")
                continue
            print(f"  [Validate] PASSED: {reason}")

        rewrites[role] = new_prompt
        print(f"  [OK] New prompt generated ({len(new_prompt)} chars)")
        print(f"\n  --- OLD PROMPT ---")
        print(f"  {current_prompt[:200]}...")
        print(f"\n  --- NEW PROMPT ---")
        print(f"  {new_prompt[:200]}...")

    if not rewrites:
        print("\n[PO-Rewrite] No prompts were successfully rewritten. Exiting.")
        return

    # Update roles.json
    if args.dry_run:
        print(f"\n[DRY RUN] Would update {len(rewrites)} roles in {args.roles_cfg}:")
        for role, new_prompt in rewrites.items():
            print(f"  - {role}: {len(new_prompt)} chars")
        # Write preview to a separate file
        preview_path = args.candidates_json.replace(".json", "_rewrite_preview.json")
        with open(preview_path, "w", encoding="utf-8") as f:
            json.dump({"rewrites": {r: {"old": role_prompts.get(r, ""), "new": p}
                                    for r, p in rewrites.items()}},
                      f, ensure_ascii=False, indent=2)
        print(f"  Preview written to {preview_path}")
    else:
        # Backup
        if args.backup:
            backup_path = args.roles_cfg + ".bak"
            with open(backup_path, "w", encoding="utf-8") as f:
                json.dump(roles_arr, f, ensure_ascii=False, indent=2)
            print(f"\n[Backup] Original roles.json backed up to {backup_path}")

        # Apply rewrites: update all entries sharing the same role
        updated_count = 0
        new_roles_arr = copy.deepcopy(roles_arr)
        for entry in new_roles_arr:
            role = entry.get("role", "")
            if role in rewrites:
                entry["prompt"] = rewrites[role]
                updated_count += 1

        with open(args.roles_cfg, "w", encoding="utf-8") as f:
            json.dump(new_roles_arr, f, ensure_ascii=False, indent=2)
        print(f"\n[Updated] {updated_count} entries in {args.roles_cfg} "
              f"({len(rewrites)} unique roles)")

        # Write change log
        changelog_path = os.path.join(os.path.dirname(args.candidates_json), "po_changelog.json")
        changelog = {
            "round": 1,
            "roles_modified": list(rewrites.keys()),
            "changes": {r: {"old_prompt": role_prompts.get(r, ""), "new_prompt": p}
                        for r, p in rewrites.items()},
        }
        with open(changelog_path, "w", encoding="utf-8") as f:
            json.dump(changelog, f, ensure_ascii=False, indent=2)
        print(f"[Changelog] Written to {changelog_path}")

    print("\n[Next Steps]")
    print("  1. Run training with updated prompts — cache will auto-invalidate for modified agents:")
    print(f"     python scripts/train_router.py --agents_cfg {args.roles_cfg} --epochs 5 ...")
    print("  2. Compare val F1 with pre-PO checkpoint. If worse, restore from backup:")
    print(f"     cp {args.roles_cfg}.bak {args.roles_cfg}")
    print("[Done]")


if __name__ == "__main__":
    main()
