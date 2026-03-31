#!/usr/bin/env python3
"""
Usage:
  python scripts/po_orchestrate.py \
      --dataset 2wiki \
      --base_ckpt runs/2wiki_router/router.ckpt.pt \
      --max_rounds 5 \
      --retrain_epochs 5

Ablation flags:
  --no_rejection_gate          Skip validation, auto-accept rewrites
  --no_cross_backbone_filter   Skip Layer 1 cross-backbone filter
  --single_round               Only 1 PO round
  --full_rewrite               Full rewrite instead of minimal edit
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import json
import copy
import time
import subprocess
from typing import Dict, List, Optional, Tuple, Any

from openai import OpenAI

# Import functions from existing PO scripts
from po_diagnose import (
    load_diagnostics, layer1_cross_backbone, layer2_partial_rate,
    layer3_marginal_coverage, sample_failure_cases, analyze_error_patterns,
)
from po_rewrite import (
    rewrite_role_prompt, validate_prompt_change, check_prompt_diversity,
)

# Dataset configuration — auto-derive paths
DATASET_CONFIGS = {
    "2wiki": {
        "pt_path": "data/2wiki_train_graphs_ordered.pt",
        "json_dir": "data/2wiki_train_json_enriched",
        "val_pt_path": "data/2wiki_val_graphs_ordered.pt",
        "val_json_dir": "data/2wiki_val_json_enriched",
        "test_pt_path": "data/2wiki_test_graphs_ordered.pt",
        "test_json_dir": "data/2wiki_test_json_enriched",
        "base_run_dir": "runs/2wiki_router",
        "base_ckpt": "runs/2wiki_router/router.ckpt.pt",
    },
    "hotpotqa": {
        "pt_path": "data/hotpotqa_train_graphs_ordered.pt",
        "json_dir": "data/hotpotqa_train_json_enriched",
        "val_pt_path": "data/hotpotqa_val_graphs_ordered.pt",
        "val_json_dir": "data/hotpotqa_val_json_enriched",
        "test_pt_path": "data/hotpotqa_test_graphs_ordered.pt",
        "test_json_dir": "data/hotpotqa_test_json_enriched",
        "base_run_dir": "runs/hotpotqa_router",
        "base_ckpt": "runs/hotpotqa_router/router.ckpt.pt",
    },
    "newsqa": {
        "pt_path": "data/newsqa_train_graphs_ordered.pt",
        "json_dir": "data/newsqa_train_json_enriched",
        "val_pt_path": "data/newsqa_val_graphs_ordered.pt",
        "val_json_dir": "data/newsqa_val_json_enriched",
        "test_pt_path": "data/newsqa_test_graphs_ordered.pt",
        "test_json_dir": "data/newsqa_test_json_enriched",
        "base_run_dir": "runs/newsqa_router",
        "base_ckpt": "runs/newsqa_router/router.ckpt.pt",
    },
    "triviaqa": {
        "pt_path": "data/triviaqa_train_graphs_ordered.pt",
        "json_dir": "data/triviaqa_train_json_enriched",
        "val_pt_path": "data/triviaqa_val_graphs_ordered.pt",
        "val_json_dir": "data/triviaqa_val_json_enriched",
        "test_pt_path": "data/triviaqa_test_graphs_ordered.pt",
        "test_json_dir": "data/triviaqa_test_json_enriched",
        "base_run_dir": "runs/triviaqa_router",
        "base_ckpt": "runs/triviaqa_router/router.ckpt.pt",
    },
    "ngqa": {
        "pt_path": "data/ngqa_train_graphs_ordered.pt",
        "json_dir": "data/ngqa_train_json_enriched",
        "val_pt_path": "data/ngqa_val_graphs_ordered.pt",
        "val_json_dir": "data/ngqa_val_json_enriched",
        "test_pt_path": "data/ngqa_test_graphs_ordered.pt",
        "test_json_dir": "data/ngqa_test_json_enriched",
        "base_run_dir": "runs/ngqa_router",
        "base_ckpt": "runs/ngqa_router/router.ckpt.pt",
    },
    "glen": {
        "pt_path": "data/glen_train_graphs_ordered.pt",
        "json_dir": "data/glen_train_json",
        "val_pt_path": "data/glen_val_graphs_ordered.pt",
        "val_json_dir": "data/glen_val_json",
        "test_pt_path": "data/glen_test_graphs_ordered.pt",
        "test_json_dir": "data/glen_test_json",
        "base_run_dir": "runs/glen_router",
        "base_ckpt": "runs/glen_router/router.ckpt.pt",
    },
}


# PromptPoolManager
class PromptPoolManager:
    """Manages per-dataset prompt versions at agent level (backbone::role)."""

    def __init__(self, pool_dir: str, roles_cfg_path: str, dataset: str):
        self.pool_dir = os.path.join(pool_dir, dataset)
        self.dataset = dataset
        self.roles_cfg_path = roles_cfg_path

        # Load original roles.json (24 entries)
        with open(roles_cfg_path, "r", encoding="utf-8") as f:
            self.roles_arr = json.load(f)

        # Per-agent prompt mapping: agent_id -> prompt
        self.agent_prompts: Dict[str, str] = {}
        # Also keep role-level dedup for backwards compat helpers
        self.role_prompts: Dict[str, str] = {}
        for entry in self.roles_arr:
            aid = entry.get("id", "")
            role = entry.get("role", "")
            prompt = entry.get("prompt", "")
            if aid:
                self.agent_prompts[aid] = prompt
            if role and role not in self.role_prompts:
                self.role_prompts[role] = prompt

        # Initialize pool directory and version state (keyed by agent_id)
        self.versions_path = os.path.join(self.pool_dir, "active_versions.json")
        self._init_pool()

    @staticmethod
    def _safe_dir_name(agent_id: str) -> str:
        """Convert agent_id to a safe directory name."""
        return agent_id.replace("::", "__")

    def _init_pool(self):
        """Create prompt pool directory and v0_base files if not exist."""
        os.makedirs(self.pool_dir, exist_ok=True)

        if os.path.exists(self.versions_path):
            with open(self.versions_path, "r", encoding="utf-8") as f:
                self.versions = json.load(f)
        else:
            self.versions = {}

        for aid, prompt in self.agent_prompts.items():
            agent_dir = os.path.join(self.pool_dir, self._safe_dir_name(aid))
            os.makedirs(agent_dir, exist_ok=True)

            base_path = os.path.join(agent_dir, "v0_base.txt")
            if not os.path.exists(base_path):
                with open(base_path, "w", encoding="utf-8") as f:
                    f.write(prompt)

            if aid not in self.versions:
                self.versions[aid] = {
                    "active_version": "v0_base",
                    "state": "active",
                    "consecutive_rejections": 0,
                    "history": [{"version": "v0_base", "action": "init",
                                 "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}],
                }

        self._save_versions()

    def _save_versions(self):
        with open(self.versions_path, "w", encoding="utf-8") as f:
            json.dump(self.versions, f, ensure_ascii=False, indent=2)

    def get_active_prompt(self, agent_id: str) -> str:
        """Get active prompt for a specific agent (backbone::role)."""
        ver = self.versions.get(agent_id, {}).get("active_version", "v0_base")
        path = os.path.join(self.pool_dir, self._safe_dir_name(agent_id), f"{ver}.txt")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        return self.agent_prompts.get(agent_id, "")

    def get_active_prompt_by_role(self, role: str) -> str:
        """Get active prompt for a role (picks first agent with that role)."""
        for aid in self.agent_prompts:
            if f"::AGENT::{role}" in aid:
                return self.get_active_prompt(aid)
        return self.role_prompts.get(role, "")

    def get_version_state(self, agent_id: str) -> str:
        return self.versions.get(agent_id, {}).get("state", "active")

    def is_frozen(self, agent_id: str) -> bool:
        return self.get_version_state(agent_id) == "frozen"

    def get_rejection_count(self, agent_id: str) -> int:
        return self.versions.get(agent_id, {}).get("consecutive_rejections", 0)

    def _next_version_id(self, agent_id: str) -> str:
        agent_dir = os.path.join(self.pool_dir, self._safe_dir_name(agent_id))
        os.makedirs(agent_dir, exist_ok=True)
        existing = [f for f in os.listdir(agent_dir) if f.endswith(".txt")]
        nums = []
        for f in existing:
            name = f.replace(".txt", "")
            if name.startswith("v") and name[1:].isdigit():
                nums.append(int(name[1:]))
        next_num = max(nums, default=0) + 1
        return f"v{next_num}"

    def propose_candidate(self, agent_id: str, new_prompt: str) -> str:
        ver_id = self._next_version_id(agent_id)
        path = os.path.join(self.pool_dir, self._safe_dir_name(agent_id), f"{ver_id}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(new_prompt)
        return ver_id

    def accept_candidate(self, agent_id: str, version: str):
        self.versions[agent_id]["active_version"] = version
        self.versions[agent_id]["state"] = "active"
        self.versions[agent_id]["consecutive_rejections"] = 0
        self.versions[agent_id]["history"].append({
            "version": version, "action": "accepted",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        self._save_versions()

    def reject_candidate(self, agent_id: str, version: str, max_rejections: int = 3):
        self.versions[agent_id]["consecutive_rejections"] += 1
        self.versions[agent_id]["history"].append({
            "version": version, "action": "rejected",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        if self.versions[agent_id]["consecutive_rejections"] >= max_rejections:
            self.freeze_agent(agent_id)
        self._save_versions()

    def freeze_agent(self, agent_id: str):
        self.versions[agent_id]["state"] = "frozen"
        self.versions[agent_id]["history"].append({
            "action": "frozen",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        self._save_versions()

    def rollback_agent(self, agent_id: str):
        """Revert agent to v0_base."""
        self.versions[agent_id]["active_version"] = "v0_base"
        self.versions[agent_id]["state"] = "active"
        self.versions[agent_id]["consecutive_rejections"] = 0
        self.versions[agent_id]["history"].append({
            "action": "rollback",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        self._save_versions()

    def build_roles_json(self) -> list:
        """Build a full 24-entry roles array using per-agent active prompts."""
        result = copy.deepcopy(self.roles_arr)
        for entry in result:
            aid = entry.get("id", "")
            if aid:
                entry["prompt"] = self.get_active_prompt(aid)
        return result

    def get_modified_agents(self) -> List[str]:
        """Return agent_ids whose active version is not v0_base."""
        return [aid for aid, info in self.versions.items()
                if info.get("active_version", "v0_base") != "v0_base"]

    def get_modified_roles(self) -> List[str]:
        """Return unique role names that have at least one modified agent."""
        roles = set()
        for aid in self.get_modified_agents():
            parts = aid.split("::AGENT::")
            if len(parts) == 2:
                roles.add(parts[1])
        return sorted(roles)

    def get_all_role_prompts(self) -> Dict[str, str]:
        """Return current active prompts for all roles (first agent per role)."""
        return {role: self.get_active_prompt_by_role(role) for role in self.role_prompts}


# POOrchestrator
class POOrchestrator:
    """Main PO orchestration loop."""

    def __init__(self, args):
        self.args = args
        self.dataset = args.dataset
        self.ds_cfg = DATASET_CONFIGS[args.dataset]

        # Prompt pool — use out_dir-local pool to avoid inheriting stale rejection state
        pool_dir = args.prompt_pool_dir or os.path.join(args.out_dir, "prompt_pool")
        roles_cfg = args.roles_cfg or "prompts/roles.json"
        self.pool = PromptPoolManager(pool_dir, roles_cfg, args.dataset)

        # LLM client for rewriting
        api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("TOGETHER_API_KEY")
        if api_key:
            self.llm_client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=api_key,
            )
        else:
            self.llm_client = None
            print("[WARN] No API key found. Rewriting will fail.")

        # State
        self.round_history: List[Dict[str, Any]] = []
        self.baseline_metrics: Optional[Dict] = None
        self.base_ckpt = args.base_ckpt or self.ds_cfg["base_ckpt"]

        # Override base_run_dir if base_ckpt is outside the default directory
        ckpt_dir = os.path.dirname(os.path.abspath(self.base_ckpt))
        default_run_dir = os.path.abspath(self.ds_cfg["base_run_dir"])
        if ckpt_dir != default_run_dir:
            print(f"[INFO] base_ckpt is in {ckpt_dir}, overriding base_run_dir from {default_run_dir}")
            self.ds_cfg["base_run_dir"] = ckpt_dir

        # Output directory
        self.out_base = args.out_dir or f"runs/{args.dataset}_po"
        os.makedirs(self.out_base, exist_ok=True)

    def run(self):
        """Execute decoupled PO: Phase A (prompt iterations) → Phase B (retrain)."""
        po_iters = getattr(self.args, "po_iters", 1)

        print(f"\n{'='*70}")
        print(f"  PO Orchestrator — dataset={self.dataset}")
        print(f"  base_ckpt={self.base_ckpt}")
        print(f"  po_iters={po_iters}, retrain_epochs={self.args.retrain_epochs}")
        print(f"  n_candidates={self.args.n_candidates}, agent_topk={getattr(self.args, 'agent_topk', 0)}")
        print(f"  ablation: no_rejection_gate={self.args.no_rejection_gate}, "
              f"no_cross_bb={self.args.no_cross_backbone_filter}, "
              f"single_round={self.args.single_round}, "
              f"full_rewrite={self.args.full_rewrite}")
        print(f"{'='*70}\n")

        # 1. Record baseline metrics
        print("[Step 1] Evaluating baseline checkpoint...")
        base_diag_dir = os.path.join(self.ds_cfg["base_run_dir"], "diagnostics")
        self.baseline_metrics = self._evaluate_checkpoint(
            self.base_ckpt, self.ds_cfg["base_run_dir"]
        )
        print(f"[Baseline] val_EM={self.baseline_metrics.get('val_EM', '?'):.4f}, "
              f"val_F1={self.baseline_metrics.get('val_F1', '?'):.4f}, "
              f"test_EM={self.baseline_metrics.get('test_EM', '?'):.4f}, "
              f"test_F1={self.baseline_metrics.get('test_F1', '?'):.4f}")

        current_diag_dir = base_diag_dir
        current_ckpt = self.base_ckpt
        best_val_f1 = self.baseline_metrics.get("val_F1", 0)
        best_ckpt = self.base_ckpt
        val_delta = self.args.val_delta

        # PO Loop: each round = diagnose → rewrite → retrain → update diag
        for po_round in range(1, po_iters + 1):
            print(f"\n{'='*70}")
            print(f"  PO Round {po_round}/{po_iters}")
            print(f"{'='*70}")

            # --- Step 1: Diagnose ---
            candidates = self._diagnose(current_diag_dir)
            if not candidates:
                print("[PO] No candidates found. PO converged.")
                break

            iter_details = {
                "po_iter": po_round,
                "candidates": [],
                "accepted": [],
                "rejected": [],
            }

            # --- Step 2: Rewrite & validate (per-agent) ---
            for agent_id, role, cov in candidates:
                if self.pool.is_frozen(agent_id):
                    print(f"  [{agent_id}] Frozen, skipping.")
                    continue

                bb_short = agent_id.split("::AGENT::")[0].replace("BACKBONE::", "")
                print(f"\n  --- Rewriting: {role}@{bb_short} (priority={cov:.4f}) ---")
                accepted = self._rewrite_and_validate(agent_id, role, current_diag_dir)
                iter_details["candidates"].append({"agent_id": agent_id, "role": role, "cov": cov})

                if accepted:
                    iter_details["accepted"].append(agent_id)
                    print(f"  [{role}@{bb_short}] ACCEPTED")
                else:
                    iter_details["rejected"].append(agent_id)
                    print(f"  [{role}@{bb_short}] REJECTED (rejections={self.pool.get_rejection_count(agent_id)})")

            self.round_history.append(iter_details)

            if not iter_details["accepted"]:
                print("[PO] All candidates rejected or frozen. PO saturated.")
                break

            # --- Step 3: Retrain with updated prompts ---
            modified_roles = self.pool.get_modified_roles()
            if not modified_roles:
                print("[PO] No prompts modified this round. Skipping retrain.")
                if self.args.single_round:
                    break
                continue

            round_dir = os.path.join(self.out_base, f"round{po_round}")
            os.makedirs(round_dir, exist_ok=True)

            updated_roles = self.pool.build_roles_json()
            roles_path = os.path.join(round_dir, "roles_po.json")
            with open(roles_path, "w", encoding="utf-8") as f:
                json.dump(updated_roles, f, ensure_ascii=False, indent=2)

            modified_agents = self.pool.get_modified_agents()
            changelog = {"round": po_round, "roles_modified": modified_roles,
                         "agents_modified": modified_agents}
            changelog_path = os.path.join(round_dir, "po_changelog.json")
            with open(changelog_path, "w", encoding="utf-8") as f:
                json.dump(changelog, f, ensure_ascii=False, indent=2)

            print(f"\n[Retrain] Round {po_round}, modified roles = {modified_roles}")
            # All rounds: fine-tune from previous checkpoint (including Round 1 from baseline)
            resume_from = current_ckpt
            new_ckpt = self._retrain(current_ckpt, round_dir, roles_path, changelog_path,
                                     resume_ckpt=resume_from)

            if new_ckpt is None:
                print(f"[ERROR] Retrain failed in round {po_round}.")
                break

            # --- Step 4: Evaluate ---
            new_metrics = self._evaluate_checkpoint(new_ckpt, round_dir)
            new_val_f1 = new_metrics.get("val_F1", 0)
            print(f"[Round {po_round}] val_F1={new_val_f1:.4f} "
                  f"test_F1={new_metrics.get('test_F1', 0):.4f} "
                  f"(best={best_val_f1:.4f}, baseline={self.baseline_metrics.get('val_F1', 0):.4f})")

            if new_val_f1 < self.baseline_metrics.get("val_F1", 0) - val_delta:
                print(f"[REGRESSION] val_F1 dropped below baseline by "
                      f"{self.baseline_metrics['val_F1'] - new_val_f1:.4f} > {val_delta}. "
                      f"Rolling back this round's changes.")
                for aid in iter_details["accepted"]:
                    self.pool.rollback_agent(aid)
            else:
                if new_val_f1 > best_val_f1:
                    best_val_f1 = new_val_f1
                    best_ckpt = new_ckpt
                    print(f"[Round {po_round}] New best! val_F1={best_val_f1:.4f}")
                else:
                    print(f"[Round {po_round}] Accepted (no regression).")
                current_ckpt = new_ckpt

                # Update diagnostics dir for next round
                new_diag_dir = os.path.join(round_dir, "diagnostics")
                if os.path.exists(new_diag_dir):
                    current_diag_dir = new_diag_dir
                    print(f"[Round {po_round}] Next round will use diagnostics from: {new_diag_dir}")
                else:
                    print(f"[Round {po_round}] Warning: no diagnostics produced, keeping previous diag dir.")

            if self.args.single_round:
                print("[PO] Single round mode. Stopping.")
                break

            all_frozen = all(self.pool.is_frozen(aid) for aid in self.pool.agent_prompts)
            if all_frozen:
                print("[PO] All agents frozen. PO saturated.")
                break

        # Final report
        self._produce_report(best_ckpt)

    def _compute_active_roles(self, summary: dict) -> Optional[set]:
        """Compute top-K roles by routing weight. Returns None if disabled."""
        agent_topk = getattr(self.args, "agent_topk", 0)
        if agent_topk <= 0:
            return None

        type_avg_weights = summary.get("type_avg_weights", {})
        if not type_avg_weights:
            return None

        from collections import defaultdict
        role_weights = defaultdict(list)
        for _qtype, weights in type_avg_weights.items():
            for agent_key, w in weights.items():
                parts = agent_key.split("::AGENT::")
                if len(parts) == 2:
                    role_weights[parts[1]].append(w)

        avg = {r: sum(ws) / len(ws) for r, ws in role_weights.items() if ws}
        sorted_roles = sorted(avg.items(), key=lambda x: -x[1])

        # Keep top-K roles
        active = set(r for r, _ in sorted_roles[:agent_topk])
        skipped = [f"{r}({w:.4f})" for r, w in sorted_roles[agent_topk:]]
        print(f"  [Agent Skip] Top-{agent_topk} roles: {sorted(active)}")
        if skipped:
            print(f"  [Agent Skip] Clipped: {skipped}")
        return active

    def _diagnose(self, diag_dir: str) -> List[Tuple[str, str, float]]:
        """Run diagnosis and return list of (agent_id, role, priority) candidates.
        Each candidate is a specific backbone::role agent. Max 3 per round."""
        if not os.path.exists(diag_dir):
            print(f"[Diagnose] Diagnostics dir not found: {diag_dir}")
            return []

        try:
            summary, cross_bb, failures = load_diagnostics(diag_dir)
        except Exception as e:
            print(f"[Diagnose] Failed to load diagnostics: {e}")
            return []

        print(f"[Diagnose] {len(cross_bb)} roles, {len(failures)} failure cases")

        # Layer 0: Agent skip — clip low-weight roles
        active_roles = self._compute_active_roles(summary)

        # Layer 1: Cross-backbone filter (role level)
        if self.args.no_cross_backbone_filter:
            l1_roles = list(cross_bb.keys())
            print(f"  [Layer 1] SKIPPED (ablation). All {len(l1_roles)} roles.")
        else:
            l1_roles = layer1_cross_backbone(cross_bb, min_bbs_below=3)
            if not l1_roles:
                l1_roles = layer1_cross_backbone(cross_bb, min_bbs_below=2)
            if not l1_roles:
                l1_roles = layer1_cross_backbone(cross_bb, min_bbs_below=1)
            print(f"  [Layer 1] {len(l1_roles)} roles: {l1_roles}")

        if active_roles is not None:
            before = len(l1_roles)
            l1_roles = [r for r in l1_roles if r in active_roles]
            if before != len(l1_roles):
                print(f"  [Layer 1+Skip] {before} → {len(l1_roles)} roles after agent skip")

        if not l1_roles:
            return []

        # Compute per-agent routing weight from summary
        from collections import defaultdict
        agent_weight_map: Dict[str, float] = {}
        agent_weight_lists = defaultdict(list)
        type_avg_weights = summary.get("type_avg_weights", {})
        for _qtype, weights in type_avg_weights.items():
            for agent_key, w in weights.items():
                agent_weight_lists[agent_key].append(w)
        for agent_key, ws in agent_weight_lists.items():
            agent_weight_map[agent_key] = sum(ws) / len(ws)

        # Expand to agent-level: for each role, score each backbone separately
        alpha = 0.3
        agent_scores = []
        for role in l1_roles:
            info = cross_bb.get(role, {})
            mean_f1_per_bb = info.get("mean_f1_per_bb", {})

            for bb_short, bb_f1 in mean_f1_per_bb.items():
                agent_id = f"BACKBONE::{bb_short}::AGENT::{role}"
                w = agent_weight_map.get(agent_id, 0.0)
                # Lower F1 → higher backbone severity
                bb_severity = 1.0 - bb_f1
                priority = bb_severity * (alpha + w)
                agent_scores.append((agent_id, role, bb_short, priority, bb_severity, w, bb_f1))

        agent_scores.sort(key=lambda x: -x[3])

        # Backbone filter: only consider specified backbones (marginal-gain PO)
        bb_filter = getattr(self.args, "backbone_filter", "")
        if bb_filter:
            allowed_bbs = set(b.strip() for b in bb_filter.split(",") if b.strip())
            before = len(agent_scores)
            agent_scores = [s for s in agent_scores if s[2] in allowed_bbs]
            print(f"  [Backbone filter] {before} → {len(agent_scores)} "
                  f"(allowed: {allowed_bbs})")

        # Limit to max_agents_per_round (default 3)
        max_per_round = getattr(self.args, "max_agents_per_round", 3)
        top_candidates = []
        for agent_id, role, bb, priority, sev, w, f1 in agent_scores:
            if self.pool.is_frozen(agent_id):
                continue
            if len(top_candidates) >= max_per_round:
                break
            top_candidates.append((agent_id, role, bb, priority, sev, w, f1))

        print(f"  [Diagnosis] {len(agent_scores)} agent candidates, top {len(top_candidates)}:")
        for agent_id, role, bb, priority, sev, w, f1 in top_candidates:
            frozen = " [FROZEN]" if self.pool.is_frozen(agent_id) else ""
            print(f"    {role}@{bb}: priority={priority:.4f} (bb_sev={sev:.4f}, weight={w:.4f}, f1={f1:.4f}){frozen}")

        return [(agent_id, role, priority) for agent_id, role, _, priority, _, _, _ in top_candidates]

    def _rewrite_and_validate(self, agent_id: str, role: str, diag_dir: str) -> bool:
        """Rewrite prompt for one agent (backbone::role) with N candidates, validate on that backbone."""
        if self.llm_client is None:
            print("  [ERROR] No LLM client available.")
            return False

        bb_short = agent_id.split("::AGENT::")[0].replace("BACKBONE::", "")

        # Load failure cases — filter to this specific agent_id's backbone
        try:
            _, _, failures = load_diagnostics(diag_dir)
        except Exception:
            failures = []

        # Filter failures to this specific agent (backbone + role)
        agent_failures = [f for f in failures if f.get("agent_id", "") == agent_id]
        if not agent_failures:
            # Fallback: use role-level failures (any backbone)
            agent_failures = failures
        cases = sample_failure_cases(agent_failures, role,
                                     max_cases=self.args.max_failure_cases)
        if not cases:
            print(f"  [{role}@{bb_short}] No failure cases found. Skipping.")
            return False

        error_patterns = analyze_error_patterns(cases)
        print(f"  [{role}@{bb_short}] {len(cases)} failure cases, patterns: {error_patterns}")

        # Current prompt for this specific agent
        current_prompt = self.pool.get_active_prompt(agent_id)
        other_prompts = {r: self.pool.get_active_prompt_by_role(r)
                         for r in self.pool.role_prompts if r != role}

        # Prepare validation resources
        cache_path = os.path.join(self.ds_cfg["base_run_dir"], "agent_answers_cache.jsonl")
        with open(self.args.roles_cfg or "prompts/roles.json", "r", encoding="utf-8") as f:
            agents_cfg_arr = json.load(f)
        json_dirs = [
            self.ds_cfg.get("json_dir", ""),
            self.ds_cfg.get("val_json_dir", ""),
            self.ds_cfg.get("test_json_dir", ""),
        ]

        # Generate N candidates, validate each on the target backbone
        n_candidates = getattr(self.args, "n_candidates", 3)
        best_candidate = None  # (new_prompt, ver_id, val_f1, reason)

        for ci in range(n_candidates):
            temp = self.args.rewrite_temperature + ci * 0.15

            new_prompt = rewrite_role_prompt(
                client=self.llm_client,
                model=self.args.rewrite_model,
                role=role,
                current_prompt=current_prompt,
                error_patterns=error_patterns,
                failure_cases=cases,
                other_prompts=other_prompts,
                full_rewrite=self.args.full_rewrite,
                temperature=temp,
            )

            if new_prompt is None:
                print(f"    [Candidate {ci+1}/{n_candidates}] Rewrite failed.")
                continue

            print(f"    [Candidate {ci+1}/{n_candidates}] {len(new_prompt)} chars (temp={temp:.2f})")
            print(f"      NEW: {new_prompt[:120]}...")

            ver_id = self.pool.propose_candidate(agent_id, new_prompt)

            if self.args.no_rejection_gate:
                print(f"    [Candidate {ci+1}] Validation SKIPPED (ablation). Auto-accepting first.")
                self.pool.accept_candidate(agent_id, ver_id)
                return True

            passed, reason = validate_prompt_change(
                client=self.llm_client,
                model=self.args.rewrite_model,
                role=role,
                old_prompt=current_prompt,
                new_prompt=new_prompt,
                failure_cases=cases,
                cache_path=cache_path,
                agents_cfg_arr=agents_cfg_arr,
                val_n=self.args.val_n,
                val_delta=self.args.val_delta,
                json_dirs=json_dirs,
            )

            val_f1 = 0.0
            import re as _re
            m = _re.search(r'new_F1=([\d.]+)', reason)
            if m:
                val_f1 = float(m.group(1))

            print(f"    [Candidate {ci+1}] {'PASS' if passed else 'FAIL'}: {reason}")

            if passed and (best_candidate is None or val_f1 > best_candidate[2]):
                if best_candidate is not None:
                    self.pool.reject_candidate(agent_id, best_candidate[1],
                                               max_rejections=999)
                best_candidate = (new_prompt, ver_id, val_f1, reason)
            else:
                self.pool.reject_candidate(agent_id, ver_id, max_rejections=999)

        if best_candidate is not None:
            new_prompt, ver_id, val_f1, reason = best_candidate
            print(f"  [{role}@{bb_short}] BEST candidate: val_F1={val_f1:.3f} — {reason}")
            print(f"    OLD: {current_prompt[:150]}...")
            print(f"    NEW: {new_prompt[:150]}...")
            self.pool.accept_candidate(agent_id, ver_id)
            return True
        else:
            print(f"  [{role}@{bb_short}] All {n_candidates} candidates worse. SKIPPING.")
            self.pool.reject_candidate(agent_id, "", max_rejections=self.args.max_rejections)
            return False

    def _retrain(self, base_ckpt: str, round_dir: str,
                 roles_path: str, changelog_path: str,
                 resume_ckpt: str = "") -> Optional[str]:
        """Retrain router via subprocess. Returns new checkpoint path or None."""
        if resume_ckpt and os.path.exists(resume_ckpt):
            print(f"[Retrain] Fine-tuning from {resume_ckpt}, epochs={self.args.retrain_epochs}")
        else:
            print(f"[Retrain] Training from scratch, epochs={self.args.retrain_epochs}")

        # Seed round cache from the largest available cache to maximize reuse.
        # IMPORTANT: baseline cache may lack prompt_hash (old format). We must add
        # the BASELINE prompt_hash so that AgentTrainer can distinguish changed vs
        # unchanged agents (changed agents will have different current_ph → cache miss).
        base_cache_dir = os.path.dirname(base_ckpt)
        base_cache = os.path.join(base_cache_dir, "agent_answers_cache.jsonl")
        # Also check previous PO run caches for maximum reuse
        import glob as _glob
        candidate_caches = _glob.glob(
            os.path.join("runs", f"{self.dataset}_po_*/round*/agent_answers_cache.jsonl"))
        candidate_caches.append(base_cache)
        # Pick the largest cache file
        best_cache = base_cache
        best_size = os.path.getsize(base_cache) if os.path.exists(base_cache) else 0
        for cc in candidate_caches:
            if os.path.exists(cc) and os.path.getsize(cc) > best_size:
                best_size = os.path.getsize(cc)
                best_cache = cc
        base_cache = best_cache
        round_cache = os.path.join(round_dir, "agent_answers_cache.jsonl")
        if os.path.exists(base_cache):
            import hashlib as _hl

            # Build baseline prompt_hash map from original roles.json
            baseline_roles_path = self.args.roles_cfg or "prompts/roles.json"
            baseline_ph_map: Dict[str, str] = {}
            try:
                with open(baseline_roles_path, "r", encoding="utf-8") as f:
                    for agent_cfg in json.load(f):
                        aid = agent_cfg.get("id", agent_cfg.get("agent_id", ""))
                        prompt_text = agent_cfg.get("prompt", "")
                        baseline_ph_map[aid] = _hl.md5(prompt_text.encode("utf-8")).hexdigest()[:8]
            except Exception as e:
                print(f"[Retrain] Warning: could not load baseline roles for hash map: {e}")

            # Read baseline cache, add prompt_hash to old-format records
            seeded_lines = []
            with open(base_cache, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        if not rec.get("prompt_hash"):
                            aid = rec.get("agent_id", "")
                            rec["prompt_hash"] = baseline_ph_map.get(aid, "")
                        seeded_lines.append(json.dumps(rec, ensure_ascii=False))
                    except Exception:
                        seeded_lines.append(line.rstrip("\n"))

            # Write seeded cache + any existing round entries
            round_existing = ""
            if os.path.exists(round_cache):
                with open(round_cache, "r", encoding="utf-8") as f:
                    round_existing = f.read()
            with open(round_cache, "w", encoding="utf-8") as f:
                for line in seeded_lines:
                    f.write(line + "\n")
                if round_existing:
                    f.write(round_existing)
            print(f"[Retrain] Seeded cache from {base_cache} ({len(seeded_lines)} records, prompt_hash added)")

        ds = self.ds_cfg
        cmd = [
            sys.executable, "scripts/train_router.py",
            "--dataset", self.dataset,
            "--pt_path", ds["pt_path"],
            "--json_dir", ds["json_dir"],
            "--val_pt_path", ds["val_pt_path"],
            "--val_json_dir", ds["val_json_dir"],
            "--test_pt_path", ds["test_pt_path"],
            "--test_json_dir", ds["test_json_dir"],
            "--out_dir", round_dir,
            "--epochs", str(self.args.retrain_epochs),
            "--agents_cfg", roles_path,
            "--prompt_versions", "auto",
            "--po_changelog", changelog_path,
            "--hid_dim", "256",
            "--layers", "2",
            "--use_llm", "1",
            "--topk_eval", "0",  # 0 = use all agents (topk=24)
            "--device", "auto",
        ]
        if resume_ckpt and os.path.exists(resume_ckpt):
            cmd.extend(["--resume", resume_ckpt])
        if self.args.max_train_samples > 0:
            cmd.extend(["--max_samples", str(self.args.max_train_samples)])

        print(f"[Retrain] Running: {' '.join(cmd[:10])}...")
        try:
            result = subprocess.run(
                cmd,
                cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
                capture_output=True,
                text=True,
                timeout=14400,  # 4 hour timeout
            )
            if result.returncode != 0:
                print(f"[Retrain] FAILED (exit code {result.returncode})")
                print(f"  stderr: {result.stderr[-500:]}")
                return None

            # Print key lines from stdout
            for line in result.stdout.split("\n"):
                if any(k in line for k in ["[Epoch", "[DONE]", "[FINAL", "[OK]", "best"]):
                    print(f"  {line}")

        except subprocess.TimeoutExpired:
            print("[Retrain] TIMEOUT after 2 hours.")
            return None
        except Exception as e:
            print(f"[Retrain] Exception: {e}")
            return None

        ckpt_path = os.path.join(round_dir, "router.ckpt.pt")
        if os.path.exists(ckpt_path):
            return ckpt_path
        print(f"[Retrain] Checkpoint not found at {ckpt_path}")
        return None

    def _evaluate_checkpoint(self, ckpt_path: str, run_dir: str) -> Dict[str, float]:
        """Evaluate checkpoint, return metrics from best val epoch."""
        # Try to read metrics from the epoch log — pick the epoch with best val_F1
        log_path = os.path.join(run_dir, "epoch_train_log.jsonl")
        if os.path.exists(log_path):
            best_rec = None
            best_val_f1 = -1.0
            with open(log_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            rec = json.loads(line)
                            vf1 = rec.get("val_F1", 0)
                            if vf1 > best_val_f1:
                                best_val_f1 = vf1
                                best_rec = rec
                        except Exception:
                            pass
            if best_rec:
                return {
                    "val_EM": best_rec.get("val_EM", 0),
                    "val_F1": best_rec.get("val_F1", 0),
                    "test_EM": best_rec.get("test_EM", 0),
                    "test_F1": best_rec.get("test_F1", 0),
                }

        # Fallback: read from checkpoint metrics
        if os.path.exists(ckpt_path):
            import torch
            ckpt = torch.load(ckpt_path, map_location="cpu")
            metrics = ckpt.get("metrics", {})
            return {
                "val_EM": metrics.get("val_EM", 0),
                "val_F1": metrics.get("val_F1", 0),
                "test_EM": metrics.get("test_EM", 0),
                "test_F1": metrics.get("test_F1", 0),
            }

        return {"val_EM": 0, "val_F1": 0, "test_EM": 0, "test_F1": 0}

    def _produce_report(self, final_ckpt: str):
        """Write comprehensive PO report."""
        report = {
            "dataset": self.dataset,
            "baseline": self.baseline_metrics,
            "final_ckpt": final_ckpt,
            "rounds": self.round_history,
            "prompt_pool_versions": self.pool.versions,
            "modified_roles": self.pool.get_modified_roles(),
            "ablation_flags": {
                "no_rejection_gate": self.args.no_rejection_gate,
                "no_cross_backbone_filter": self.args.no_cross_backbone_filter,
                "single_round": self.args.single_round,
                "full_rewrite": self.args.full_rewrite,
            },
        }

        # Final metrics
        final_metrics = None
        if self.round_history:
            last_round = self.round_history[-1]
            final_metrics = last_round.get("metrics")
        report["final_metrics"] = final_metrics

        # Compute improvement
        if final_metrics and self.baseline_metrics:
            report["improvement"] = {
                "val_F1_delta": final_metrics.get("val_F1", 0) - self.baseline_metrics.get("val_F1", 0),
                "test_F1_delta": final_metrics.get("test_F1", 0) - self.baseline_metrics.get("test_F1", 0),
                "val_EM_delta": final_metrics.get("val_EM", 0) - self.baseline_metrics.get("val_EM", 0),
                "test_EM_delta": final_metrics.get("test_EM", 0) - self.baseline_metrics.get("test_EM", 0),
            }

        report_path = os.path.join(self.out_base, "po_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        # Markdown report
        md_path = os.path.join(self.out_base, "po_report.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(f"# PO Report — {self.dataset}\n\n")
            f.write(f"**Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Rounds**: {len(self.round_history)}\n")
            f.write(f"**Modified roles**: {self.pool.get_modified_roles()}\n\n")

            f.write("## Baseline vs PO (topk=24)\n\n")
            f.write("| Metric | Baseline | PO | Delta |\n")
            f.write("|--------|----------|-----|-------|\n")
            if final_metrics and self.baseline_metrics:
                for metric in ["val_EM", "val_F1", "test_EM", "test_F1"]:
                    bv = self.baseline_metrics.get(metric, 0)
                    pv = final_metrics.get(metric, 0)
                    delta = pv - bv
                    sign = "+" if delta >= 0 else ""
                    f.write(f"| {metric} | {bv:.4f} | {pv:.4f} | {sign}{delta:.4f} |\n")
            else:
                f.write("| — | — | — | — |\n")

            f.write("\n## Round History\n\n")
            for rh in self.round_history:
                f.write(f"### Round {rh.get('round', rh.get('po_iter', '?'))}\n")
                f.write(f"- Candidates: {[c['role'] for c in rh.get('candidates', [])]}\n")
                f.write(f"- Accepted: {rh.get('accepted', [])}\n")
                f.write(f"- Rejected: {rh.get('rejected', [])}\n")
                m = rh.get("metrics")
                if m:
                    f.write(f"- val_F1={m.get('val_F1', 0):.4f}, test_F1={m.get('test_F1', 0):.4f}\n")
                f.write("\n")

            f.write("## Prompt Pool Versions\n\n")
            for role, info in self.pool.versions.items():
                f.write(f"- **{role}**: {info['active_version']} ({info['state']})\n")

        print(f"\n[Report] JSON: {report_path}")
        print(f"[Report] Markdown: {md_path}")

        # Summary
        print(f"\n{'='*70}")
        print(f"  PO COMPLETE — {self.dataset}")
        print(f"{'='*70}")
        if final_metrics and self.baseline_metrics:
            for metric in ["test_F1", "test_EM"]:
                bv = self.baseline_metrics.get(metric, 0)
                pv = final_metrics.get(metric, 0)
                delta = pv - bv
                sign = "+" if delta >= 0 else ""
                print(f"  {metric}: {bv:.4f} → {pv:.4f} ({sign}{delta:.4f})")
        print(f"  Modified roles: {self.pool.get_modified_roles()}")
        print(f"  Rounds: {len(self.round_history)}")
        print(f"{'='*70}\n")


# CLI
def parse_args():
    parser = argparse.ArgumentParser(description="PO Orchestrator: Closed-loop Prompt Optimization")

    # Required
    parser.add_argument("--dataset", required=True,
                        choices=["2wiki", "hotpotqa", "newsqa", "triviaqa", "ngqa", "glen"])
    parser.add_argument("--base_ckpt", type=str, default="",
                        help="Path to Stage 1 trained checkpoint (default: auto from dataset)")

    # PO loop control
    parser.add_argument("--max_rounds", type=int, default=5)
    parser.add_argument("--max_candidates", type=int, default=3,
                        help="Max prompt candidates per agent rewrite (N candidates)")
    parser.add_argument("--max_agents_per_round", type=int, default=3,
                        help="Max agents (backbone::role) to rewrite per PO round")
    parser.add_argument("--max_rejections", type=int, default=3,
                        help="Consecutive rejections before freezing")
    parser.add_argument("--retrain_epochs", type=int, default=15)
    parser.add_argument("--topk_eval", type=int, default=0,
                        help="topk for eval during retrain (0=all agents)")
    parser.add_argument("--n_candidates", type=int, default=3,
                        help="Number of candidate prompts to generate per role")
    parser.add_argument("--agent_topk", type=int, default=0,
                        help="Keep only top-K roles by routing weight (0=disabled)")
    parser.add_argument("--po_iters", type=int, default=1,
                        help="Number of PO iterations before retrain (Phase A)")
    parser.add_argument("--val_delta", type=float, default=0.03,
                        help="Max allowed F1 drop on val before rollback")
    parser.add_argument("--partial_threshold", type=float, default=0.15,
                        help="Layer 2 partial_rate threshold")

    # Ablation flags
    parser.add_argument("--no_rejection_gate", action="store_true",
                        help="Skip validation, auto-accept rewrites (ablation)")
    parser.add_argument("--no_cross_backbone_filter", action="store_true",
                        help="Skip Layer 1 cross-backbone filter (ablation)")
    parser.add_argument("--single_round", action="store_true",
                        help="Only 1 PO round (ablation)")
    parser.add_argument("--full_rewrite", action="store_true",
                        help="Full rewrite instead of minimal edit (ablation)")

    # LLM
    parser.add_argument("--rewrite_model", default="openai/gpt-4o-mini")
    parser.add_argument("--rewrite_temperature", type=float, default=0.3)
    parser.add_argument("--val_n", type=int, default=30,
                        help="Validation sample size per group")
    parser.add_argument("--max_failure_cases", type=int, default=15)

    # Training cost control
    parser.add_argument("--max_train_samples", type=int, default=500,
                        help="Limit training set to first N samples during retrain (0 = all)")

    # Marginal-gain PO: restrict to specific backbones
    parser.add_argument("--backbone_filter", type=str, default="",
                        help="Comma-separated backbone names to restrict PO to "
                             "(e.g. 'gpt_oss_20b,llama3_8b_lite'). Empty = all.")

    # Paths
    parser.add_argument("--out_dir", type=str, default="",
                        help="Output directory (default: runs/{dataset}_po)")
    parser.add_argument("--prompt_pool_dir", type=str, default="")
    parser.add_argument("--roles_cfg", type=str, default="prompts/roles.json")

    return parser.parse_args()


def main():
    args = parse_args()
    orchestrator = POOrchestrator(args)
    orchestrator.run()


if __name__ == "__main__":
    main()
