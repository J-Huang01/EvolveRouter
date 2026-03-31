import sys, os, yaml
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import os, re, json, time, glob, argparse, math, random, asyncio
from typing import Dict, Any, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm

from collections import defaultdict, Counter

import threading

from torch_geometric.data import HeteroData

# Presence check only (no runtime dependency on this symbol)

from evolverouter import OpenAILLM
from evolverouter import RouterGNN
from evolverouter import load_pyg, find_json_by_question, read_json, truncate, subgraph_blocks
from evolverouter import canon_for_match, exact_match, f1_score

from AgentTrainer import Trainer  



# CLI
def parse_args():
    parser = argparse.ArgumentParser()

    # config
    parser.add_argument("--config", type=str, default="", help="YAML config file")

    # dataset paths
    parser.add_argument("--pt_path", type=str, default="data/2wiki_train_graphs_ordered.pt")
    parser.add_argument("--json_dir", type=str, default="data/2wiki_train_json_enriched")
    parser.add_argument("--out_dir", type=str, default="runs/2wiki")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5,
                        help="Early stopping patience: stop if val_F1 does not improve for this many epochs (0=disabled)")

    # optional val/test
    parser.add_argument("--val_pt_path", type=str, default="data/2wiki_val_graphs_ordered.pt")
    parser.add_argument("--val_json_dir", type=str, default="data/2wiki_val_json_enriched")
    parser.add_argument("--test_pt_path", type=str, default="data/2wiki_test_graphs_ordered.pt")
    parser.add_argument("--test_json_dir", type=str, default="data/2wiki_test_json_enriched")

    # training hparams
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hid_dim", type=int, default=128)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda", "mps"], default="cpu")

    # LLM
    parser.add_argument("--use_llm", type=int, default=1)
    parser.add_argument("--llm_model", type=str, default="meta-llama/llama-3.1-8b-instruct")
    parser.add_argument("--llm_temp", type=float, default=0.6)
    parser.add_argument("--llm_max_tokens", type=int, default=3000)
    parser.add_argument("--llm_delay", type=float, default=0.3)
    parser.add_argument("--agents_cfg", type=str, default="prompts/roles.json")

    # concurrency
    parser.add_argument("--llm_workers_train", type=int, default=8)

    # target distribution
    parser.add_argument("--target_tau", type=float, default=0.25)
    parser.add_argument("--label_smooth", type=float, default=1e-3)

    # entropy regs
    parser.add_argument("--entropy_reg", type=float, default=0.001)
    parser.add_argument("--backbone_entropy", type=float, default=0.02,
                        help="Encourage high entropy over backbone masses to avoid routing collapse to a single backbone")
    parser.add_argument("--bb_role_entropy", type=float, default=0.1,
                        help="(reserved) Encourage high entropy among roles within the same backbone")

    # answer aggregation
    parser.add_argument("--cluster_threshold", type=float, default=0,
                        help="Token-F1 threshold for answer clustering (lower = more merging)")

    # eval top-k
    parser.add_argument("--topk_eval", type=int, default=3,
                        help="Use top-k agents (by prob) to aggregate answers during validation/test")

    parser.add_argument(
                        "--dataset",
                        type=str,
                        choices=["hotpotqa", "2wiki", "newsqa", "triviaqa", "ngqa", "glen"],
                        default=None,
                        help="Select dataset to load type vocab from prompts/{dataset}.json; if None, use DEFAULT_TYPE_VOCAB.")
    # checkpoint
    parser.add_argument("--resume", type=str, default="",
                        help="Path to checkpoint to resume or evaluate")

    # eval control
    parser.add_argument("--eval_allow_llm", type=int, default=1)
    parser.add_argument("--eval_only", action="store_true",
                        help="Only load checkpoint and run evaluation (skip training)")
    parser.add_argument("--eval_split", type=str, choices=["val", "test", "both"], default="test",
                        help="Which split(s) to evaluate when --eval_only is set")

    # ===== type supervision / specialization / instance norm =====
    parser.add_argument("--lambda_type_ce", type=float, default=0.3,
                        help="weight for supervised CE on question type")
    parser.add_argument("--lambda_skill_l1", type=float, default=2e-4,
                        help="L1 sparsity on agent/backbone type-skill matrices")
    parser.add_argument("--lambda_skill_orth", type=float, default=1e-4,
                        help="row-orthogonality regularizer on type-skill matrices")
    parser.add_argument("--type_label_smoothing", type=float, default=0.05,
                        help="label smoothing for question-type CE")
    parser.add_argument("--use_instance_norm", type=int, default=1,
                        help="z-score logits per-example before softmax in RouterGNN")

    # ===== PO concept-drift mitigation =====
    parser.add_argument("--prompt_versions", type=str, default="",
                        help='Role version map, e.g. "cot:1,react_reflect:1" or "auto" to read po_changelog.json')
    parser.add_argument("--po_warmup_epochs", type=int, default=2,
                        help="LR warmup epochs when prompt versions > 0 (ramp from 0.2x to 1x)")
    parser.add_argument("--reset_bias_on_resume", type=int, default=0,
                        help="Reset role_bias/agent_bias to zeros on resume (default: keep learned bias)")
    parser.add_argument("--po_changelog", type=str, default="",
                        help="Path to po_changelog.json for auto prompt version detection")

    # ===== sample limit =====
    parser.add_argument("--max_samples", type=int, default=0,
                        help="Limit training set to first N samples (0 = use all)")

    # ===== seed =====
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")

    # ===== verbosity & debug =====
    parser.add_argument("--verbose", type=int, default=1,
                        help="1=print rich debug periodically; 0=silent")
    parser.add_argument("--debug_every", type=int, default=50,
                        help="print debug info every N training steps")
    parser.add_argument("--debug_every_eval", type=int, default=100,
                        help="print debug info every N eval samples")
    parser.add_argument("--log_p_task_topk", type=int, default=5,
                        help="top-k type probs to print from p_task")
    parser.add_argument("--log_agents_topk", type=int, default=5,
                        help="top-k agents to print by prob")

    args = parser.parse_args()

    # YAML config override (cmdline has priority)
    if args.config and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            yaml_cfg = yaml.safe_load(f)
        for k, v in yaml_cfg.items():
            if hasattr(args, k) and getattr(args, k) == parser.get_default(k):
                setattr(args, k, v)

    return args


def _load_ckpt_into_trainer(trainer: Trainer, ckpt_path: str):
    if not (ckpt_path and os.path.exists(ckpt_path)):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    print(f"[eval_only] loading checkpoint from: {ckpt_path}")

    if "metadata" in ckpt:
        trainer.metadata = ckpt["metadata"]
        in_dim = int(trainer.graphs[0]["question"].x.size(-1))
        trainer.model = RouterGNN(
            in_dim=in_dim,
            hid_dim=trainer.args.hid_dim,
            num_layers=trainer.args.layers,
            metadata=trainer.metadata,
            bb_vocab=trainer.bb_vocab,
            role_vocab=trainer.role_vocab,
            type_label_smoothing=trainer.args.type_label_smoothing,
            use_instance_norm=bool(trainer.args.use_instance_norm),
            dataset_name=trainer.args.dataset,
        ).to(trainer.device)
        print("[eval_only] model rebuilt with ckpt metadata")
        if hasattr(trainer.model, "_type_vocab_list"):
            print(f"[TypeVocab] {len(trainer.model._type_vocab_list)} classes: {trainer.model._type_vocab_list}")

    state = ckpt["model"]
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = trainer.model.load_state_dict(state, strict=False)
    print("[eval_only] load_state_dict -> missing:", missing, "unexpected:", unexpected)


def _dump_diagnostics(trainer: Trainer, all_epoch_diags: list, args, best_val_epoch: int = 0):
    """
    Dump diagnostic data for Stage 2 PO diagnosis.
    Produces:
      1. diagnostics_summary.json — per-(agent, qtype) F1 stats from last epoch
      2. diagnostics_failures.jsonl — failure cases (partial F1, almost correct)
      3. diagnostics_cross_backbone.json — cross-backbone role consistency analysis
    """
    diag_dir = os.path.join(args.out_dir, "diagnostics")
    os.makedirs(diag_dir, exist_ok=True)

    if not all_epoch_diags:
        print("[Diagnostics] No epoch diagnostics to dump.")
        return

    # Use best epoch's diagnostic (if available), fallback to last epoch
    best_diag = None
    if best_val_epoch > 0:
        for d in all_epoch_diags:
            if d.get("epoch") == best_val_epoch:
                best_diag = d
                break
    last_diag = best_diag or all_epoch_diags[-1]
    used_ep = last_diag.get("epoch", "?")
    print(f"[Diagnostics] Using epoch {used_ep} diagnostics (best_val_epoch={best_val_epoch})")
    summary_path = os.path.join(diag_dir, "diagnostics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(last_diag, f, ensure_ascii=False, indent=2)
    print(f"[Diagnostics] Summary written to {summary_path}")

    # Dump failure cases
    failures_path = os.path.join(diag_dir, "diagnostics_failures.jsonl")
    with open(failures_path, "w", encoding="utf-8") as f:
        for rec in trainer.diag_failures:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[Diagnostics] {len(trainer.diag_failures)} failure cases written to {failures_path}")

    # Cross-backbone role consistency analysis
    # For each role, compute mean F1 within each backbone.
    # A role that consistently ranks low across >=3 backbones → prompt issue (fixable).
    agent_type_stats = last_diag.get("agent_type_stats", {})
    role_bb_f1: Dict[str, Dict[str, float]] = defaultdict(dict)  # role -> backbone -> mean_f1

    for ag, qtype_stats in agent_type_stats.items():
        m = re.match(r"^BACKBONE::(.+?)::AGENT::(.+)$", ag)
        if not m:
            continue
        bb, role = m.group(1), m.group(2)
        # Average F1 across all question types for this (backbone, role)
        all_f1_vals = [s["mean_f1"] for s in qtype_stats.values() if s["n"] > 0]
        if all_f1_vals:
            role_bb_f1[role][bb] = sum(all_f1_vals) / len(all_f1_vals)

    # For each role, rank it within each backbone
    cross_bb_analysis = {}
    all_bbs = sorted(set(bb for role_data in role_bb_f1.values() for bb in role_data))
    all_roles = sorted(role_bb_f1.keys())

    for role in all_roles:
        ranks = {}
        for bb in all_bbs:
            if bb not in role_bb_f1[role]:
                continue
            # Rank this role among all roles for this backbone
            bb_scores = [(r, role_bb_f1[r].get(bb, 0)) for r in all_roles if bb in role_bb_f1[r]]
            bb_scores.sort(key=lambda x: -x[1])
            for rank_idx, (r, _) in enumerate(bb_scores):
                if r == role:
                    ranks[bb] = rank_idx + 1
                    break
        n_bbs_below_median = sum(1 for r in ranks.values() if r > len(all_roles) / 2)
        cross_bb_analysis[role] = {
            "ranks_per_bb": ranks,
            "mean_f1_per_bb": {bb: role_bb_f1[role].get(bb, 0) for bb in all_bbs},
            "n_bbs_below_median": n_bbs_below_median,
            "consistently_low": n_bbs_below_median >= 3,  # prompt issue flag
        }

    cross_bb_path = os.path.join(diag_dir, "diagnostics_cross_backbone.json")
    with open(cross_bb_path, "w", encoding="utf-8") as f:
        json.dump(cross_bb_analysis, f, ensure_ascii=False, indent=2)
    print(f"[Diagnostics] Cross-backbone analysis written to {cross_bb_path}")

    # Print summary table
    print("\n" + "=" * 70)
    print("Diagnostic Summary: Role Performance Cross-Backbone")
    print("=" * 70)
    header = f"{'Role':<20}"
    for bb in all_bbs:
        header += f" {bb:>15}"
    header += f" {'Consistently Low':>18}"
    print(header)
    print("-" * len(header))
    for role in all_roles:
        row = f"{role:<20}"
        for bb in all_bbs:
            f1_val = cross_bb_analysis[role]["mean_f1_per_bb"].get(bb, 0)
            rank = cross_bb_analysis[role]["ranks_per_bb"].get(bb, "?")
            row += f" {f1_val:>10.3f}(#{rank})"
        flag = "YES" if cross_bb_analysis[role]["consistently_low"] else "no"
        row += f" {flag:>18}"
        print(row)
    print("=" * 70)


def main():
    args = parse_args()

    # Set random seed
    import numpy as np
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print(f"[seed] {args.seed}")

    os.makedirs(args.out_dir, exist_ok=True)

    # Build Trainer (loads train graphs)
    trainer = Trainer(args)

    # Directly read val/test datasets
    if not (args.val_pt_path and os.path.exists(args.val_pt_path)):
        raise FileNotFoundError(f"val_pt_path not found: {args.val_pt_path}")
    if not (args.test_pt_path and os.path.exists(args.test_pt_path)):
        raise FileNotFoundError(f"test_pt_path not found: {args.test_pt_path}")
    if not (args.val_json_dir and os.path.exists(args.val_json_dir)):
        raise FileNotFoundError(f"val_json_dir not found: {args.val_json_dir}")
    if not (args.test_json_dir and os.path.exists(args.test_json_dir)):
        raise FileNotFoundError(f"test_json_dir not found: {args.test_json_dir}")

    val_graphs  = load_pyg(args.val_pt_path)
    test_graphs = load_pyg(args.test_pt_path)

    print(f"[Datasets] train={len(trainer.graphs)} ({args.pt_path})")
    print(f"[Datasets]  val ={len(val_graphs)}  ({args.val_pt_path})")
    print(f"[Datasets]  test={len(test_graphs)} ({args.test_pt_path})")
    print(f"[JSON dirs] train={args.json_dir} | val={args.val_json_dir} | test={args.test_json_dir}")

    # ====================== EVAL ONLY ======================
    # -------- Eval-only: run top-1..top-24 sweeps and write results --------
    if args.eval_only:
        if not (args.resume and os.path.exists(args.resume)):
            raise FileNotFoundError(f"[eval_only] checkpoint not found: {args.resume}")
        _load_ckpt_into_trainer(trainer, args.resume)

        topk_results_path = os.path.join(args.out_dir, "eval_only_topk1_24_results.jsonl")
        if os.path.exists(topk_results_path):
            os.remove(topk_results_path)

        print(f"[eval_only] Running top-k sweep (1..24) for split={args.eval_split}")
        original_topk = args.topk_eval

        def _collect_selected_agents(split: str, k: int):
            # Read the evaluation logs to aggregate selected agent names (frequency based)
            if split == "val":
                paths = [trainer.val_correct_log, trainer.val_incorrect_log]
            else:
                paths = [trainer.test_correct_log, trainer.test_incorrect_log]
            freq = Counter()
            for p in paths:
                if not os.path.exists(p):
                    continue
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                            for ag in rec.get("selected_agents", []):
                                freq[ag] += 1
                        except Exception:
                            continue
            if not freq:
                return []
            # Sort by count desc then name for stability
            ordered = sorted(freq.items(), key=lambda x: (-x[1], x[0]))
            return [a for a, _ in ordered[:k]]

        def _compute_test_agent_metrics() -> List[Dict[str, Any]]:
            sums_em = Counter()
            sums_f1 = Counter()
            n_eval = 0
            agent_order: List[str] = []

            pbar_agents = tqdm(range(len(test_graphs)), desc="Per-agent metrics[test]")
            for idx in pbar_agents:
                data = test_graphs[idx].to(trainer.device)
                agent_names = trainer._agent_list(data)
                if not agent_order:
                    agent_order = list(agent_names)

                q_text = getattr(data, "question_text", None)
                gold = getattr(data, "answer_text", None)
                if not isinstance(q_text, str) or not isinstance(gold, str):
                    continue
                q_md5 = trainer._qid_md5(q_text)
                gjson = trainer._get_graph_json(args.test_json_dir, q_text)
                if gjson is None:
                    continue

                all_answers = trainer._answers_for_agents_parallel(
                    gjson, agent_names, q_text, q_md5, allow_new_llm=True
                )

                for ag in agent_names:
                    ans = all_answers.get(ag, "")
                    sums_em[ag] += exact_match(ans, gold)
                    sums_f1[ag] += f1_score(ans, gold)
                n_eval += 1

            def pct(x: float) -> float:
                return round(x * 100.0 + 1e-12, 2)

            metrics: List[Dict[str, Any]] = []
            denom = max(n_eval, 1)
            for ag in (agent_order or list(sums_em.keys())):
                em = pct(sums_em[ag] / denom)
                f1 = pct(sums_f1[ag] / denom)
                metrics.append({"agent_id": ag, "EM": em, "F1": f1})
            return metrics

        with open(topk_results_path, "a", encoding="utf-8") as f:
            for k in range(1, 25):
                args.topk_eval = k
                # Val
                if args.eval_split in ("val", "both"):
                    val_em, val_f1 = trainer.evaluate(
                        val_graphs, args.val_json_dir, split_name="val",
                        allow_new_llm=True
                    )
                    val_agents = _collect_selected_agents("val", k)
                    rec = {"split": "val", "topk": k, "EM": val_em, "F1": val_f1, "agents": val_agents}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(f"[eval_only][val] topk={k} EM={val_em:.4f} F1={val_f1:.4f} agents={val_agents}")
                # Test
                if args.eval_split in ("test", "both"):
                    test_em, test_f1 = trainer.evaluate(
                        test_graphs, args.test_json_dir, split_name="test",
                        allow_new_llm=True
                    )
                    test_agents = _collect_selected_agents("test", k)
                    rec = {"split": "test", "topk": k, "EM": test_em, "F1": test_f1, "agents": test_agents}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(f"[eval_only][test] topk={k} EM={test_em:.4f} F1={test_f1:.4f} agents={test_agents}")

            if args.eval_split in ("test", "both"):
                per_agent_metrics = _compute_test_agent_metrics()
                rec_agents = {
                    "split": "test",
                    "topk": "per_agent",
                    "per_agent_metrics": per_agent_metrics
                }
                f.write(json.dumps(rec_agents, ensure_ascii=False) + "\n")
                print(f"[eval_only][test] per-agent metrics written ({len(per_agent_metrics)} agents).")

        args.topk_eval = original_topk
        print(f"[eval_only] Sweep results written to: {topk_results_path}")
        return

    # ====================== Train + Eval ======================
    ckpt_path = os.path.join(args.out_dir, "router.ckpt.pt")
    ckpt = None
    start_ep = 1
    best_val_f1 = -1.0
    best_val_epoch = 0
    best_val_em = -1.0

    if getattr(args, "resume", "") and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu")
        print(f"[resume] loading checkpoint from: {args.resume}")

        if "metadata" in ckpt:
            trainer.metadata = ckpt["metadata"]
            in_dim = int(trainer.graphs[0]["question"].x.size(-1))
            trainer.model = RouterGNN(
                in_dim=in_dim,
                hid_dim=args.hid_dim,
                num_layers=args.layers,
                metadata=trainer.metadata,
                bb_vocab=trainer.bb_vocab,
                role_vocab=trainer.role_vocab,
                type_label_smoothing=args.type_label_smoothing,
                use_instance_norm=bool(args.use_instance_norm),
                dataset_name=args.dataset,
            ).to(trainer.device)
            print("[resume] model rebuilt with ckpt metadata")
            if hasattr(trainer.model, "_type_vocab_list"):
                print(f"[TypeVocab] {len(trainer.model._type_vocab_list)} classes: {trainer.model._type_vocab_list}")

        state = ckpt["model"]
        if any(k.startswith("module.") for k in state.keys()):
            state = {k.replace("module.", ""): v for k, v in state.items()}
        # Filter out keys with shape mismatch (e.g. num_tasks changed between ckpt and current model)
        model_state = trainer.model.state_dict()
        filtered_state = {}
        skipped = []
        for k, v in state.items():
            if k in model_state and model_state[k].shape != v.shape:
                skipped.append(f"{k}: ckpt={list(v.shape)} vs model={list(model_state[k].shape)}")
            else:
                filtered_state[k] = v
        if skipped:
            print(f"[resume] Skipping {len(skipped)} keys with shape mismatch:")
            for s in skipped:
                print(f"  {s}")
        missing, unexpected = trainer.model.load_state_dict(filtered_state, strict=False)
        print("[resume] load_state_dict -> missing:", missing, "unexpected:", unexpected)

        # Optionally reset role_bias and agent_bias on resume
        # Default: keep learned bias (important for symmetric graphs like legacy data)
        if getattr(args, "reset_bias_on_resume", False):
            if hasattr(trainer.model, "role_bias"):
                nn.init.zeros_(trainer.model.role_bias.weight)
                print("[resume] Reset role_bias to zeros")
            if hasattr(trainer.model, "agent_bias"):
                nn.init.zeros_(trainer.model.agent_bias.weight)
                print("[resume] Reset agent_bias to zeros")
        else:
            print("[resume] Keeping learned role_bias and agent_bias")

        if "opt" in ckpt:
            try:
                trainer.opt.load_state_dict(ckpt["opt"])
                print("[resume] optimizer state restored")
            except Exception as e:
                print("[resume] optimizer restore failed:", repr(e))

        start_ep = int(ckpt.get("epoch", 0)) + 1
        best_val_f1 = float(ckpt.get("metrics", {}).get("val_F1", -1.0))
        best_val_em = float(ckpt.get("metrics", {}).get("val_EM", -1.0))
        best_val_epoch = int(ckpt.get("epoch", 0)) if best_val_f1 >= 0 else 0
        print(f"[resume] start_ep={start_ep}, best_val_f1={best_val_f1:.3f} (epoch {best_val_epoch})")

    # ---- Parse prompt versions for PO concept-drift mitigation ----
    prompt_version_map: Dict[str, int] = {}
    if args.prompt_versions == "auto":
        # Auto-detect from po_changelog.json
        changelog_path = args.po_changelog or os.path.join(args.out_dir, "diagnostics", "po_changelog.json")
        if os.path.exists(changelog_path):
            with open(changelog_path, "r", encoding="utf-8") as f:
                changelog = json.load(f)
            round_num = int(changelog.get("round", 1))
            for role in changelog.get("roles_modified", []):
                prompt_version_map[role.strip().lower().replace("-", "_").replace(" ", "_")] = round_num
            print(f"[PO-Version] Auto-detected from {changelog_path}: {prompt_version_map}")
        else:
            print(f"[PO-Version] auto mode but {changelog_path} not found, all versions = 0")
    elif args.prompt_versions:
        for pair in args.prompt_versions.split(","):
            if ":" in pair:
                role, ver = pair.strip().split(":", 1)
                prompt_version_map[role.strip().lower().replace("-", "_").replace(" ", "_")] = int(ver)
        print(f"[PO-Version] Manual: {prompt_version_map}")

    trainer.set_prompt_versions(prompt_version_map)
    has_po_versions = any(v > 0 for v in prompt_version_map.values())

    # Reset best_val_f1 when PO prompts changed — old best was measured on old
    # prompts and is unreachable under the new prompt distribution.
    if has_po_versions and best_val_f1 > 0:
        print(f"[PO-Reset] Resetting best_val_f1 from {best_val_f1:.3f} to -1.0 (prompt changed)")
        best_val_f1 = -1.0
        best_val_em = -1.0

    # Diagnostic accumulation across all epochs for final PO dump
    all_epoch_diags = []

    # Early stopping counter
    patience_counter = 0

    # Train loop
    for ep in range(start_ep, args.epochs + 1):
        # LR warmup when prompt versions changed (concept-drift mitigation)
        if has_po_versions and args.po_warmup_epochs > 0:
            warmup_progress = min(1.0, ep / max(args.po_warmup_epochs, 1))
            lr_scale = 0.2 + 0.8 * warmup_progress  # ramp from 0.2x to 1.0x
            for pg in trainer.opt.param_groups:
                pg["lr"] = args.lr * lr_scale
            if warmup_progress < 1.0:
                print(f"[PO-Warmup] epoch {ep}: lr_scale={lr_scale:.2f}, lr={args.lr * lr_scale:.6f}")

        print(f"\n========== Epoch {ep} ==========")
        trainer.reset_diagnostics()
        avg_loss, avg_em, avg_f1 = trainer.train(trainer.graphs, args.json_dir)
        print(f"[Epoch {ep}] Train: loss={avg_loss:.4f} EM={avg_em:.3f} F1={avg_f1:.3f}")

        # Collect epoch diagnostic summary
        epoch_diag = trainer.diagnostic_summary()
        epoch_diag["epoch"] = ep
        all_epoch_diags.append(epoch_diag)

        val_em, val_f1 = trainer.evaluate(
            val_graphs, args.val_json_dir, split_name="val",
            allow_new_llm=bool(args.eval_allow_llm)
        )
        print(f"[Epoch {ep}] Val:   EM={val_em:.3f} F1={val_f1:.3f}")

        test_em, test_f1 = trainer.evaluate(
            test_graphs, args.test_json_dir, split_name="test",
            allow_new_llm=bool(args.eval_allow_llm)
        )
        print(f"[Epoch {ep}] Test:  EM={test_em:.3f} F1={test_f1:.3f}")

        if val_f1 > best_val_f1 + 1e-12:
            torch.save({
                "model": trainer.model.state_dict(),
                "opt": trainer.opt.state_dict(),
                "args": vars(args),
                "epoch": ep,
                "metadata": trainer.metadata,
                "metrics": {
                    "train_loss": avg_loss,
                    "train_EM": avg_em,
                    "train_F1": avg_f1,
                    "val_EM": val_em,
                    "val_F1": val_f1,
                    "test_EM": test_em,
                    "test_F1": test_f1
                }
            }, ckpt_path)
            best_val_f1 = val_f1
            best_val_em = val_em
            best_val_epoch = ep
            patience_counter = 0
            print(f"[OK] new best on val -> F1={best_val_f1:.3f} (epoch {best_val_epoch}); saved {ckpt_path}")
        elif abs(val_f1 - best_val_f1) <= 1e-12:
            patience_counter += 1
            print(f"[TIE] val F1 ties best ({best_val_f1:.3f}); keep earlier ckpt from epoch {best_val_epoch}.")
        else:
            patience_counter += 1
            print(f"[SKIP] no val improvement over best F1={best_val_f1:.3f} (epoch {best_val_epoch}).")

        # Early stopping
        if args.patience > 0 and patience_counter >= args.patience:
            print(f"[EARLY STOP] No val improvement for {args.patience} epochs. "
                  f"Best F1={best_val_f1:.4f} @ epoch {best_val_epoch}. Stopping.")
            break

        # epoch log
        metrics_path = os.path.join(args.out_dir, "epoch_train_log.jsonl")
        rec = {
            "epoch": ep,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "train_loss": avg_loss,
            "train_EM": avg_em,
            "train_F1": avg_f1,
            "val_EM": val_em,
            "val_F1": val_f1,
            "test_EM": test_em,
            "test_F1": test_f1,
            "topk_eval": args.topk_eval
        }
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Fallback: if no checkpoint was saved (no val improvement), save last-epoch state
    if not os.path.exists(ckpt_path):
        torch.save({
            "model": trainer.model.state_dict(),
            "opt": trainer.opt.state_dict(),
            "args": vars(args),
            "epoch": args.epochs,
            "metadata": trainer.metadata,
            "metrics": {
                "val_EM": best_val_em if best_val_em >= 0 else 0.0,
                "val_F1": best_val_f1 if best_val_f1 >= 0 else 0.0,
            }
        }, ckpt_path)
        print(f"[FALLBACK] No val improvement; saved last-epoch ckpt to {ckpt_path}")

    print(f"[DONE] Training finished. Best VAL F1={best_val_f1:.4f} (EM={best_val_em:.4f}) @ epoch {best_val_epoch}.")
    final_test_em, final_test_f1 = trainer.evaluate(
        test_graphs, args.test_json_dir, split_name="test",
        allow_new_llm=bool(args.eval_allow_llm)
    )
    print(f"[FINAL TEST] EM={final_test_em:.4f} F1={final_test_f1:.4f}")

    # ---- Dump final diagnostic data for Stage 2 PO ----
    _dump_diagnostics(trainer, all_epoch_diags, args, best_val_epoch=best_val_epoch)



if __name__ == "__main__":
    main()
