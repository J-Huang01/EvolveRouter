# Usage:
#   python scripts/po_diagnose.py \
#       --diag_dir runs/2wiki/diagnostics \
#       --roles_cfg prompts/roles.json \
#       --out_json  runs/2wiki/diagnostics/po_candidates.json
#
# Output: JSON file listing (role, question_type) candidates for prompt optimization,
#         along with sampled failure cases for each candidate.

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import json
import re
from collections import defaultdict
from typing import Dict, List, Any, Tuple


def _parse_agent_id(agent_id: str) -> Tuple[str, str]:
    """Extract (backbone, role) from agent ID like 'BACKBONE::mixtral_8x7b::AGENT::cot'."""
    m = re.match(r"^BACKBONE::(.+?)::AGENT::(.+)$", agent_id)
    if m:
        return m.group(1), m.group(2)
    return "", agent_id


def load_diagnostics(diag_dir: str) -> Tuple[Dict, Dict, List[Dict]]:
    """Load the three diagnostic files produced by Stage 1."""
    summary_path = os.path.join(diag_dir, "diagnostics_summary.json")
    cross_bb_path = os.path.join(diag_dir, "diagnostics_cross_backbone.json")
    failures_path = os.path.join(diag_dir, "diagnostics_failures.jsonl")

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    with open(cross_bb_path, "r", encoding="utf-8") as f:
        cross_bb = json.load(f)

    failures = []
    if os.path.exists(failures_path):
        with open(failures_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    failures.append(json.loads(line))

    return summary, cross_bb, failures


def layer1_cross_backbone(cross_bb: Dict, min_bbs_below: int = 3) -> List[str]:
    """
    Layer 1: Cross-backbone consistency.
    Return roles that are consistently_low (rank below median in >= min_bbs_below backbones).
    """
    candidates = []
    for role, info in cross_bb.items():
        if info.get("consistently_low", False) or info.get("n_bbs_below_median", 0) >= min_bbs_below:
            candidates.append(role)
    return candidates


def layer2_partial_rate(summary: Dict, candidate_roles: List[str],
                        partial_threshold: float = 0.15,
                        zero_cap: float = 0.9, partial_floor: float = 0.05
                        ) -> List[Tuple[str, str]]:
    """
    Layer 2: "Almost correct" filter.
    For each candidate role, check per-question-type stats.
    Keep (role, qtype) where partial_rate > partial_threshold
    and NOT (zero_rate > zero_cap AND partial_rate < partial_floor).

    Returns list of (role, question_type) tuples that pass.
    """
    agent_type_stats = summary.get("agent_type_stats", {})

    # Aggregate stats by (role, qtype) across all backbones
    role_qtype_stats: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(
        lambda: {"partial_sum": 0, "zero_sum": 0, "n_sum": 0, "n_bbs": 0}
    )

    for agent_id, qtype_dict in agent_type_stats.items():
        bb, role = _parse_agent_id(agent_id)
        if role not in candidate_roles:
            continue
        for qtype, stats in qtype_dict.items():
            key = (role, qtype)
            role_qtype_stats[key]["partial_sum"] += stats.get("partial_count", 0)
            role_qtype_stats[key]["zero_sum"] += stats.get("zero_count", 0)
            role_qtype_stats[key]["n_sum"] += stats.get("n", 0)
            role_qtype_stats[key]["n_bbs"] += 1

    passed = []
    for (role, qtype), agg in role_qtype_stats.items():
        n = max(agg["n_sum"], 1)
        partial_rate = agg["partial_sum"] / n
        zero_rate = agg["zero_sum"] / n

        # Skip if almost entirely unable (backbone too weak, not a prompt issue)
        if zero_rate > zero_cap and partial_rate < partial_floor:
            continue

        if partial_rate > partial_threshold:
            passed.append((role, qtype))

    return passed


def layer3_marginal_coverage(summary: Dict, candidates: List[Tuple[str, str]],
                             ) -> List[Tuple[str, str, float]]:
    """
    Layer 3: Marginal coverage contribution.
    For each (role, qtype), check if this role's agents are sometimes the
    only correct source (unique coverage). Compute the fraction of queries
    where this role has F1 > 0 but the average of other roles' F1 is 0.

    Returns list of (role, qtype, unique_coverage_rate) sorted by value descending.
    """
    agent_type_stats = summary.get("agent_type_stats", {})

    # Build per-(qtype) role->mean_f1 mapping
    # We need per-query data, but we only have aggregate stats.
    # Approximate with: if a role has partial_count > 0 while other roles have
    # very high zero_count, that role provides unique coverage.
    role_qtype_perfect = defaultdict(lambda: defaultdict(float))  # role -> qtype -> perfect_rate
    role_qtype_nonzero = defaultdict(lambda: defaultdict(float))  # role -> qtype -> nonzero_rate

    for agent_id, qtype_dict in agent_type_stats.items():
        bb, role = _parse_agent_id(agent_id)
        for qtype, stats in qtype_dict.items():
            n = max(stats.get("n", 1), 1)
            nonzero = n - stats.get("zero_count", 0)
            role_qtype_nonzero[role][qtype] = max(
                role_qtype_nonzero[role][qtype],
                nonzero / n
            )
            role_qtype_perfect[role][qtype] = max(
                role_qtype_perfect[role][qtype],
                stats.get("perfect_count", 0) / n
            )

    all_roles = sorted(set(r for r, _ in candidates))
    all_roles_global = sorted(role_qtype_nonzero.keys())

    results = []
    for role, qtype in candidates:
        # How much does this role uniquely cover?
        # Compare this role's nonzero_rate with average of other roles
        this_nonzero = role_qtype_nonzero[role].get(qtype, 0)
        other_nonzeros = [
            role_qtype_nonzero[r].get(qtype, 0)
            for r in all_roles_global if r != role
        ]
        if other_nonzeros:
            avg_other = sum(other_nonzeros) / len(other_nonzeros)
        else:
            avg_other = 0

        # Unique coverage: this role answers when others don't
        # Higher is better — means this role has unique value worth optimizing
        unique_coverage = max(0, this_nonzero - avg_other)
        results.append((role, qtype, unique_coverage))

    # Sort by unique coverage descending
    results.sort(key=lambda x: -x[2])
    return results


def sample_failure_cases(failures: List[Dict], role: str, qtype: str = None,
                         max_cases: int = 15) -> List[Dict]:
    """
    Sample failure cases for a specific role (optionally filtered by qtype).
    Uses stratified bucket sampling across F1 ranges for diversity:
      - zero bucket (F1=0): agent completely wrong, prompt could redirect reasoning
      - low bucket (0 < F1 < 0.5): agent partially understood but went off-track
      - mid bucket (0.5 <= F1 < 0.95): agent almost correct, format/detail issues
    Excludes F1 >= 0.95 (agent answered correctly, routing issue not prompt issue).
    """
    import random

    matched = []
    for f in failures:
        f_bb, f_role = _parse_agent_id(f.get("agent_id", ""))
        if f_role == role and (qtype is None or f.get("question_type", "") == qtype):
            matched.append(f)

    # Exclude near-perfect cases
    real = [m for m in matched if m.get("agent_f1", 0) < 0.95]

    # Split into buckets
    zero_f1 = [m for m in real if m.get("agent_f1", 0) == 0]
    low_f1  = [m for m in real if 0 < m.get("agent_f1", 0) < 0.5]
    mid_f1  = [m for m in real if 0.5 <= m.get("agent_f1", 0) < 0.95]

    # Shuffle each bucket
    random.shuffle(zero_f1)
    random.shuffle(low_f1)
    random.shuffle(mid_f1)

    # Take proportionally from each bucket (equal share)
    per_bucket = max(max_cases // 3, 1)
    sampled = mid_f1[:per_bucket] + low_f1[:per_bucket] + zero_f1[:per_bucket]

    # Fill remaining slots from all real failures
    remaining = max_cases - len(sampled)
    if remaining > 0:
        sampled_ids = {id(m) for m in sampled}
        rest = [m for m in real if id(m) not in sampled_ids]
        random.shuffle(rest)
        sampled.extend(rest[:remaining])

    # Deduplicate by qid_md5
    seen = set()
    deduped = []
    for m in sampled:
        qid = m.get("qid_md5", "")
        if qid not in seen:
            seen.add(qid)
            deduped.append(m)

    return deduped[:max_cases]


def analyze_error_patterns(cases: List[Dict]) -> Dict[str, int]:
    """
    Rule-based error pattern analysis on failure cases.
    Returns counts of each error pattern.
    """
    patterns = defaultdict(int)
    for c in cases:
        answer = (c.get("agent_answer") or "").strip()
        gold = (c.get("gold") or "").strip()

        if not answer or answer.lower() in ("unanswerable", "n/a", "none", ""):
            patterns["empty_or_unanswerable"] += 1
        elif len(answer.split()) > 3 * len(gold.split()) + 5:
            patterns["answer_too_long"] += 1
        elif c.get("agent_f1", 0) > 0.5:
            patterns["partially_correct_high_f1"] += 1
        elif c.get("agent_f1", 0) > 0:
            patterns["partially_correct_low_f1"] += 1
        else:
            patterns["completely_wrong"] += 1

    return dict(patterns)


def main():
    parser = argparse.ArgumentParser(description="Stage 2 PO Diagnosis: Three-layer filtering")
    parser.add_argument("--diag_dir", required=True, help="Path to diagnostics/ directory from Stage 1")
    parser.add_argument("--roles_cfg", default="prompts/roles.json", help="Path to roles.json")
    parser.add_argument("--out_json", default="", help="Output path for PO candidates JSON")
    parser.add_argument("--partial_threshold", type=float, default=0.15,
                        help="Layer 2: minimum partial_rate to consider")
    parser.add_argument("--min_bbs_below", type=int, default=3,
                        help="Layer 1: minimum backbones where role ranks below median")
    parser.add_argument("--max_candidates", type=int, default=1,
                        help="Maximum number of (role, qtype) candidates to output (default 1 to minimize LLM cost)")
    parser.add_argument("--max_failure_cases", type=int, default=15,
                        help="Maximum failure cases per candidate")
    args = parser.parse_args()

    # Load diagnostics
    print(f"[PO-Diagnose] Loading diagnostics from {args.diag_dir}")
    summary, cross_bb, failures = load_diagnostics(args.diag_dir)
    print(f"[PO-Diagnose] Loaded: {len(summary.get('agent_type_stats', {}))} agents, "
          f"{len(cross_bb)} roles in cross-bb, {len(failures)} failure cases")

    # Layer 1: Cross-backbone consistency
    l1_roles = layer1_cross_backbone(cross_bb, min_bbs_below=args.min_bbs_below)
    print(f"\n[Layer 1] Cross-backbone consistency → {len(l1_roles)} roles: {l1_roles}")
    if not l1_roles:
        print("[Layer 1] No roles consistently rank low across backbones. "
              "Relaxing to min_bbs_below=2...")
        l1_roles = layer1_cross_backbone(cross_bb, min_bbs_below=2)
        print(f"[Layer 1 relaxed] → {len(l1_roles)} roles: {l1_roles}")

    if not l1_roles:
        print("[PO-Diagnose] No candidates found after Layer 1. Exiting.")
        return

    # Layer 2: Partial rate filter
    l2_candidates = layer2_partial_rate(
        summary, l1_roles,
        partial_threshold=args.partial_threshold,
    )
    print(f"\n[Layer 2] Partial rate filter → {len(l2_candidates)} (role, qtype) pairs:")
    for role, qtype in l2_candidates:
        print(f"  - {role} × {qtype}")

    if not l2_candidates:
        print("[PO-Diagnose] No candidates passed Layer 2. Consider lowering --partial_threshold.")
        return

    # Layer 3: Marginal coverage
    l3_results = layer3_marginal_coverage(summary, l2_candidates)
    print(f"\n[Layer 3] Marginal coverage contribution:")
    for role, qtype, cov in l3_results:
        print(f"  - {role} × {qtype}: unique_coverage={cov:.4f}")

    # Select top candidates
    final_candidates = l3_results[:args.max_candidates]
    print(f"\n[Final] Top {len(final_candidates)} candidates for PO:")

    # Load roles.json to get current prompts
    roles_map = {}
    if os.path.exists(args.roles_cfg):
        with open(args.roles_cfg, "r", encoding="utf-8") as f:
            roles_arr = json.load(f)
        for r in roles_arr:
            role_name = r.get("role", "")
            if role_name and role_name not in roles_map:
                roles_map[role_name] = r.get("prompt", "")

    # Build output
    output = {"candidates": [], "metadata": {
        "partial_threshold": args.partial_threshold,
        "min_bbs_below": args.min_bbs_below,
        "layer1_roles": l1_roles,
        "num_failure_cases_total": len(failures),
    }}

    for role, qtype, cov in final_candidates:
        cases = sample_failure_cases(failures, role, qtype, max_cases=args.max_failure_cases)
        error_patterns = analyze_error_patterns(cases)

        candidate_info = {
            "role": role,
            "question_type": qtype,
            "unique_coverage": round(cov, 4),
            "current_prompt": roles_map.get(role, ""),
            "error_patterns": error_patterns,
            "num_failure_cases": len(cases),
            "failure_cases": cases,
            "cross_backbone_info": cross_bb.get(role, {}),
        }
        output["candidates"].append(candidate_info)

        print(f"\n  [{role} × {qtype}]")
        print(f"    Unique coverage: {cov:.4f}")
        print(f"    Error patterns: {error_patterns}")
        print(f"    Failure cases: {len(cases)}")

    # Write output
    out_path = args.out_json or os.path.join(args.diag_dir, "po_candidates.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n[PO-Diagnose] Candidates written to {out_path}")
    print("[Done]")


if __name__ == "__main__":
    main()
