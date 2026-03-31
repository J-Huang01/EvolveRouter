#!/usr/bin/env python3
"""
Adaptive K via Answer-Agreement Early Stopping.

Sorts agents by router probability, incrementally adds agents, and stops
when the weighted vote share of the majority answer exceeds a threshold.

Usage:
  python scripts/adaptive_k.py \
    --ckpt runs/hotpotqa/router.ckpt.pt \
    --test_pt data/hotpotqa_test_graphs_ordered.pt \
    --cache runs/hotpotqa/agent_answers_cache.jsonl
"""
import sys, os, json, argparse, hashlib
import torch
import torch.nn.functional as F
import numpy as np
from collections import defaultdict, Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from evolverouter import RouterGNN, load_pyg, canon_for_match, exact_match, f1_score


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Router checkpoint path")
    ap.add_argument("--test_pt", required=True, help="Test graphs .pt file")
    ap.add_argument("--cache", required=True, help="Agent answers cache .jsonl")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--k_max", type=int, default=9)
    ap.add_argument("--k_min", type=int, default=1)
    ap.add_argument("--threshold", type=float, default=0.0,
                    help="Agreement threshold (0 = sweep all)")
    ap.add_argument("--dataset", default="")
    return ap.parse_args()


def load_cache(path):
    cache = defaultdict(dict)
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            cache[rec["qid_md5"]][rec["agent_id"]] = rec.get("answer", "")
    return dict(cache)


def qid_md5(q_text, idx=-1):
    key = f"{q_text}||idx={idx}" if idx >= 0 else q_text
    return hashlib.md5(key.encode()).hexdigest()[:12]


def aggregate_answers(agent_answers, probs):
    """Weighted voting. Returns (prediction, majority_share)."""
    buckets = defaultdict(float)
    raw_map = defaultdict(list)
    total_w = 0.0
    for ag, ans in agent_answers.items():
        if not isinstance(ans, str) or not ans.strip():
            continue
        key = canon_for_match(ans)
        w = probs.get(ag, 0.0)
        buckets[key] += w
        raw_map[key].append(ans)
        total_w += w
    if not buckets:
        return "", 0.0
    best_key = max(buckets, key=buckets.get)
    pred = Counter(raw_map[best_key]).most_common(1)[0][0]
    return pred, buckets[best_key] / (total_w + 1e-9)


def load_model(ckpt_path, metadata, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt.get("args", {})
    if hasattr(args, '__dict__'):
        args = vars(args)
    model = RouterGNN(
        in_dim=768, hid_dim=args.get("hid_dim", 256),
        num_layers=args.get("layers", 2),
        metadata=ckpt.get("metadata", metadata),
        use_instance_norm=bool(args.get("use_instance_norm", 1)),
        dataset_name=args.get("dataset", ""),
    )
    model.load_state_dict(ckpt["model"], strict=False)
    model.to(device).eval()
    return model


def run_inference(model, graphs, cache, device, dataset=""):
    results = []
    with torch.no_grad():
        for idx, g in enumerate(graphs):
            out = model(g.to(device))
            probs = F.softmax(out["logits"].cpu(), dim=-1)
            q_text = getattr(g, "question_text", "")
            gold = getattr(g, "answer_text", "")
            use_idx = idx if dataset.lower() in ("ngqa", "glen") else -1
            qid = qid_md5(q_text, use_idx)
            if qid not in cache:
                continue
            agent_names = [str(x) for x in (getattr(g, "agent_names", []) or [])]
            if not agent_names or len(agent_names) != len(probs):
                continue
            agent_probs = {a: float(probs[i]) for i, a in enumerate(agent_names)}
            results.append((q_text, agent_names, agent_probs, cache[qid], gold))
    return results


def eval_fixed_k(results, K):
    ems, f1s = [], []
    for _, names, probs, answers, gold in results:
        selected = sorted(names, key=lambda a: probs[a], reverse=True)[:K]
        total_p = sum(probs[a] for a in selected)
        norm = {a: probs[a] / (total_p + 1e-9) for a in selected}
        pred, _ = aggregate_answers({a: answers.get(a, "") for a in selected}, norm)
        ems.append(exact_match(pred, gold))
        f1s.append(f1_score(pred, gold))
    return np.mean(ems), np.mean(f1s)


def eval_adaptive_k(results, threshold, k_max, k_min=1):
    ems, f1s, ks = [], [], []
    for _, names, probs, answers, gold in results:
        candidates = sorted(names, key=lambda a: probs[a], reverse=True)[:k_max]
        stopped_k, stopped_pred = k_max, ""

        for k in range(k_min, len(candidates) + 1):
            selected = candidates[:k]
            total_p = sum(probs[a] for a in selected)
            norm = {a: probs[a] / (total_p + 1e-9) for a in selected}
            pred, share = aggregate_answers(
                {a: answers.get(a, "") for a in selected}, norm)
            if share >= threshold and k >= k_min:
                stopped_k, stopped_pred = k, pred
                break
        else:
            selected = candidates
            total_p = sum(probs[a] for a in selected)
            norm = {a: probs[a] / (total_p + 1e-9) for a in selected}
            stopped_pred, _ = aggregate_answers(
                {a: answers.get(a, "") for a in selected}, norm)

        ems.append(exact_match(stopped_pred, gold))
        f1s.append(f1_score(stopped_pred, gold))
        ks.append(stopped_k)

    return np.mean(ems), np.mean(f1s), np.array(ks)


def main():
    args = parse_args()

    graphs = load_pyg(args.test_pt)
    model = load_model(args.ckpt, graphs[0].metadata(), args.device)
    cache = load_cache(args.cache)
    results = run_inference(model, graphs, cache, args.device, args.dataset)
    print(f"{len(results)} questions loaded")

    print(f"\nFixed K baselines:")
    for K in [1, 3, 5, 10, 24]:
        em, f1 = eval_fixed_k(results, K)
        print(f"  K={K:>2}: EM={em:.4f}  F1={f1:.4f}")

    if args.threshold > 0:
        thresholds = [args.threshold]
    else:
        thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80]

    print(f"\nAdaptive K (k_min={args.k_min}, k_max={args.k_max}):")
    best_f1, best_t = 0, 0
    for t in thresholds:
        em, f1, ks = eval_adaptive_k(results, t, args.k_max, args.k_min)
        marker = " <-- best" if f1 > best_f1 else ""
        if f1 > best_f1:
            best_f1, best_t = f1, t
        print(f"  t={t:.2f}: EM={em:.4f}  F1={f1:.4f}  "
              f"K_avg={ks.mean():.1f}  K_med={np.median(ks):.0f}{marker}")

    _, f1_full = eval_fixed_k(results, 24)
    _, _, ks_best = eval_adaptive_k(results, best_t, args.k_max, args.k_min)
    savings = (1 - ks_best.mean() / 24) * 100
    print(f"\nSummary:")
    print(f"  Fixed K=24:     F1={f1_full:.4f}")
    print(f"  Adaptive (t={best_t:.2f}): F1={best_f1:.4f}  "
          f"avg K={ks_best.mean():.1f} ({savings:.0f}% savings)")


if __name__ == "__main__":
    main()
