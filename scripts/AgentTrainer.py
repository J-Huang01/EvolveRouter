import os, re, json, time, glob, argparse, math, random, asyncio, hashlib
from typing import Dict, Any, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm

from collections import defaultdict, Counter

import threading

from torch_geometric.data import HeteroData

# Presence check only (no runtime dependency on this symbol)
# from together import Together as _Check  # noqa: F401

from evolverouter import OpenAILLM
from evolverouter import RouterGNN
from evolverouter import load_pyg, find_json_by_question, read_json, truncate, subgraph_blocks
from evolverouter import canon_for_match, exact_match, f1_score



# Trainer
class Trainer:
    def __init__(self, args):
        self.args = args
        # device
        if args.device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        elif args.device == "cuda" and torch.cuda.is_available():
            self.device = "cuda"
        elif args.device == "mps" and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        print(f"[Router] Using device: {self.device}")

        # Agent overrides (role/prompt/backbone/model)
        self.agents_override: Dict[str, Dict[str, str]] = {}
        if getattr(args, "agents_cfg", ""):
            with open(args.agents_cfg, "r", encoding="utf-8") as f:
                arr = json.load(f)
            for a in arr if isinstance(arr, list) else []:
                aid = a.get("id")
                if isinstance(aid, str) and aid.strip():
                    self.agents_override[aid] = {
                        "role":        a.get("role", aid),
                        "prompt":      a.get("prompt", ""),
                        "backbone_id": a.get("backbone_id", ""),
                        "model":       a.get("model", ""),  # optional: explicit Together/OpenAI model
                    }
            print(f"[Trainer] Loaded agents override from {args.agents_cfg}: {len(self.agents_override)} entries")

        # ==== fixed vocab discovery (4 backbones, 6 roles) ====
        def _norm(s: str) -> str:
            s = (s or "").strip().lower()
            s = re.sub(r"[\s\-]+", "_", s)
            return s

        roles, bbs = set(), set()
        for aid, cfg in self.agents_override.items():
            m = re.match(r"^BACKBONE::(.+?)::AGENT::(.+)$", str(aid))
            if m:
                bbs.add(_norm(m.group(1)))
                roles.add(_norm(m.group(2)))

        self.bb_vocab = sorted(list(bbs))
        self.role_vocab = sorted(list(roles))

        if len(self.bb_vocab) != 4 or len(self.role_vocab) != 6:
            raise ValueError(
                f"[Vocab] Expect 4 backbones & 6 roles, but got "
                f"{len(self.bb_vocab)} backbones={self.bb_vocab}, "
                f"{len(self.role_vocab)} roles={self.role_vocab}. "
                f"Please fix prompts/roles.json so the unique normalized values are exactly 4 & 6."
            )
        print(f"[Vocab] backbones={self.bb_vocab} (#4), roles={self.role_vocab} (#6)")

        if self.device == "mps":
            torch.set_default_dtype(torch.float32)

        # Load dataset
        self.graphs: List[HeteroData] = load_pyg(args.pt_path)
        if not self.graphs:
            raise RuntimeError(f"No graphs loaded from {args.pt_path}")
        if getattr(args, "max_samples", 0) > 0:
            self.graphs = self.graphs[:args.max_samples]
            print(f"[Trainer] Limited training set to first {args.max_samples} samples ({len(self.graphs)} loaded)")

        # metadata from all graphs
        self.metadata = self._infer_metadata(self.graphs)

        # Model
        in_dim = int(self.graphs[0]["question"].x.size(-1))
        self.model = RouterGNN(
            in_dim=in_dim,
            hid_dim=args.hid_dim,
            num_layers=args.layers,
            metadata=self.metadata,
            dropout=0.2,
            num_backbones=4,
            num_roles=6,
            bb_vocab=self.bb_vocab,
            role_vocab=self.role_vocab,
            type_label_smoothing=args.type_label_smoothing,
            use_instance_norm=bool(args.use_instance_norm),
            dataset_name=args.dataset,
        ).to(self.device)


        # Print type vocab info if available
        if hasattr(self.model, "_type_vocab_list"):
            print(f"[TypeVocab] {len(self.model._type_vocab_list)} classes: {self.model._type_vocab_list}")

        self.opt = torch.optim.AdamW(self.model.parameters(), lr=args.lr, weight_decay=1e-4)

        # LLM client (Together-backed wrapper; class name kept for compatibility)
        self.llm = OpenAILLM(
            model=args.llm_model,  # default/backup Together model
            temperature=args.llm_temp,
            max_tokens=args.llm_max_tokens,
            log_dir=os.path.join(args.out_dir, "llm_logs"),
            stream=False,
            max_workers=int(getattr(args, "llm_workers_train", 8)),  # pass concurrency
        )
        self.use_llm = bool(args.use_llm) and self.llm.available()

        # Register per-agent prompts/backbones/models to LLM for routing
        self.llm.set_agents(self.agents_override)

        # Build prompt hash map: agent_id -> hash of its current prompt text.
        # Cache keys include this hash so that PO prompt changes auto-invalidate
        # stale cached answers while keeping unmodified agents' cache intact.
        self.prompt_hash_map: Dict[str, str] = {}
        for aid, cfg in self.agents_override.items():
            prompt_text = cfg.get("prompt", "")
            self.prompt_hash_map[aid] = hashlib.md5(prompt_text.encode("utf-8")).hexdigest()[:8]

        # Cache / logs
        os.makedirs(args.out_dir, exist_ok=True)
        self.cache_path = os.path.join(args.out_dir, "agent_answers_cache.jsonl")
        self.correct_log = os.path.join(args.out_dir, "correct_train.jsonl")
        self.incorrect_log = os.path.join(args.out_dir, "incorrect_train.jsonl")
        self.val_correct_log = os.path.join(args.out_dir, "correct_val.jsonl")
        self.val_incorrect_log = os.path.join(args.out_dir, "incorrect_val.jsonl")
        self.test_correct_log = os.path.join(args.out_dir, "correct_test.jsonl")
        self.test_incorrect_log = os.path.join(args.out_dir, "incorrect_test.jsonl")
        self.debug_log = os.path.join(args.out_dir, "debug_train.logl")

        # load cache into memory map
        # Supports both old format (qid_md5::agent_id) and new format (qid_md5::agent_id::prompt_hash).
        # Old-format entries are migrated: if the stored prompt_hash matches the current one, re-key
        # them under the new format; otherwise they are stale and skipped.
        self.cache: Dict[str, Dict[str, Any]] = {}
        if os.path.exists(self.cache_path):
            with open(self.cache_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        qid = rec["qid_md5"]
                        aid = rec["agent_id"]
                        stored_ph = rec.get("prompt_hash", "")
                        current_ph = self.prompt_hash_map.get(aid, "")

                        if stored_ph:
                            # New-format record: only load if prompt hash still matches
                            if stored_ph == current_ph:
                                key = f"{qid}::{aid}::{stored_ph}"
                                self.cache[key] = rec
                        else:
                            # Old-format record (no prompt_hash): assume it matches current prompt
                            key = f"{qid}::{aid}::{current_ph}"
                            rec["prompt_hash"] = current_ph
                            self.cache[key] = rec
                    except Exception:
                        continue

        print("[Router] args.use_llm=", bool(self.args.use_llm))
        import os as _os
        print("[Router] TOGETHER_API_KEY set:", bool(_os.environ.get("TOGETHER_API_KEY")))
        print("[Router] llm.available() ->", self.llm.available())
        print("[Router] FINAL self.use_llm =", self.use_llm)
        print("[Router] Cache file:", self.cache_path, "exists=", os.path.exists(self.cache_path))

        self.cache_lock = threading.Lock()  # protect cache writes & file appends

        # Prompt version map: role_name -> version int (for concept-drift mitigation)
        # Default all to 0.  Updated externally via set_prompt_versions().
        self.prompt_version_map: Dict[str, int] = {}

        # ---- Diagnostic data collector for Stage 2 PO diagnosis ----
        # Accumulated across epochs; reset_diagnostics() clears per-epoch data.
        # Per-(agent, question_type) F1 values collected during training.
        self.diag_agent_type_f1: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        # Failure cases: agent was "almost correct" (0 < F1 < 1, i.e. partial match)
        self.diag_failures: List[Dict[str, Any]] = []
        # Per-(question_type) weight vector accumulation (agent_name -> cumulative weight)
        self.diag_type_weights: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.diag_type_weight_counts: Dict[str, int] = defaultdict(int)

    def _infer_metadata(self, graphs: List[HeteroData]):
        node_types, edge_types = set(), set()
        for g in graphs:
            node_types.update(g.node_types)
            edge_types.update(g.edge_types)
        return list(node_types), list(edge_types)

    @staticmethod
    def _qid_md5(question_text: str, graph_idx: int = -1) -> str:
        import hashlib
        if graph_idx >= 0:
            key = f"{question_text}||idx={graph_idx}"
        else:
            key = question_text
        return hashlib.md5(key.encode("utf-8")).hexdigest()[:12]

    def _get_graph_json(self, json_dir: str, q_text: str,
                        graph_idx: int = -1) -> Optional[Dict[str, Any]]:
        if graph_idx >= 0:
            pats = sorted(__import__("glob").glob(
                os.path.join(json_dir, f"{graph_idx:06d}_*.graph.json")))
            if pats:
                return read_json(pats[0])
        path = find_json_by_question(json_dir, q_text)
        return read_json(path) if path else None

    def _write_jsonl(self, path: str, obj: Dict[str, Any]):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def _agent_list(self, data: HeteroData) -> List[str]:
        return [str(x) for x in (getattr(data, "agent_names", []) or [])]

    # -------- prompt version injection --------
    def set_prompt_versions(self, version_map: Dict[str, int]):
        """Set prompt version map: role_name -> version int."""
        self.prompt_version_map = version_map

    def _inject_prompt_version(self, data: HeteroData):
        """Inject prompt_version attribute into graph's agent nodes."""
        agents = self._agent_list(data)
        n = len(agents)
        versions = torch.zeros(n, dtype=torch.long)
        if self.prompt_version_map:
            for idx, aid in enumerate(agents):
                m = re.match(r"^BACKBONE::.+?::AGENT::(.+)$", aid)
                if m:
                    role = m.group(1).strip().lower().replace("-", "_").replace(" ", "_")
                    versions[idx] = self.prompt_version_map.get(role, 0)
        data["agent"].prompt_version = versions

    # -------- diagnostics --------
    def reset_diagnostics(self):
        """Clear all diagnostic accumulators (call at start of each epoch)."""
        self.diag_agent_type_f1 = defaultdict(list)
        self.diag_failures = []
        self.diag_type_weights = defaultdict(lambda: defaultdict(float))
        self.diag_type_weight_counts = defaultdict(int)

    def diagnostic_summary(self) -> Dict[str, Any]:
        """
        Compute diagnostic summary for PO Stage 2.
        Returns per-(agent, qtype) statistics: mean F1, variance, partial_rate,
        plus per-type average weight vectors.
        """
        import numpy as np

        # Per-(agent, qtype) stats
        agent_type_stats: Dict[str, Dict[str, Dict[str, float]]] = {}
        for (ag, qt), f1_list in self.diag_agent_type_f1.items():
            if ag not in agent_type_stats:
                agent_type_stats[ag] = {}
            arr = np.array(f1_list)
            n = len(arr)
            partial = int(np.sum(arr < 1.0 - 1e-6))
            agent_type_stats[ag][qt] = {
                "mean_f1": float(np.mean(arr)),
                "var_f1": float(np.var(arr)),
                "n": n,
                "partial_count": partial,
                "partial_rate": partial / max(n, 1),
                "zero_count": int(np.sum(arr == 0)),
                "perfect_count": int(np.sum(arr >= 1.0 - 1e-6)),
            }

        # Per-type average weight vectors
        type_avg_weights: Dict[str, Dict[str, float]] = {}
        for qt, wdict in self.diag_type_weights.items():
            cnt = max(self.diag_type_weight_counts[qt], 1)
            type_avg_weights[qt] = {ag: w / cnt for ag, w in wdict.items()}

        return {
            "agent_type_stats": agent_type_stats,
            "type_avg_weights": type_avg_weights,
            "num_failures": len(self.diag_failures),
        }

    # -------- aggregation & targets --------
    def _aggregate_answers(self, agent_answers: Dict[str, str], probs: Dict[str, float]) -> str:
        """
        Weighted voting by agent probability over canonicalized answers.
        Returns the most frequent raw answer of the winning bucket.
        """
        buckets = defaultdict(float)
        raw_map = defaultdict(list)
        for ag, ans in agent_answers.items():
            if not isinstance(ans, str) or not ans.strip():
                continue
            key = canon_for_match(ans)
            buckets[key] += float(probs.get(ag, 0.0))
            raw_map[key].append(ans)

        if not buckets:
            return ""

        best_key = max(buckets.items(), key=lambda x: x[1])[0]
        counter = Counter(raw_map[best_key])
        return counter.most_common(1)[0][0]

    def _soft_targets_from_f1(self, per_agent_f1: Dict[str, float], tau: float = 0.7, eps: float = 1e-3):
        names = list(per_agent_f1.keys())
        vals = torch.tensor([per_agent_f1[n] for n in names], dtype=torch.float)
        if torch.all(vals <= 0):
            p = torch.ones_like(vals) / max(len(vals), 1)
        else:
            p = torch.softmax(vals / max(tau, 1e-6), dim=0)
        p = (1 - eps) * p + eps / max(len(vals), 1)
        return names, p

    def _prepare_agent_job(self, graph_json: Dict[str, Any], agent_id: str,
                           question: str) -> Optional[Dict[str, Any]]:
        """
        Build a job for self.llm.answer_async; return None if required info is missing.
        """
        ctx = truncate(graph_json.get("context", ""))

        # role/prompt
        if agent_id in self.agents_override:
            ov = self.agents_override[agent_id]
            role   = ov.get("role", agent_id)
            prompt = ov.get("prompt", "")
        else:
            role, prompt = agent_id, ""
            for a in graph_json.get("agents", []):
                if a.get("id") == agent_id:
                    role   = a.get("role", agent_id)
                    prompt = a.get("prompt", "")
                    break

        ent_block, rel_block = subgraph_blocks(graph_json, agent_id)

        include_graph = getattr(self.args, "dataset", "").lower() in ("ngqa", "glen")

        return {
            "agent_id": agent_id,
            "agent_role": role,
            "agent_prompt": prompt,
            "question": question,
            "context": ctx,
            "entity_block": ent_block,
            "relation_block": rel_block,
            "max_answer_words": 20,
            "include_graph_info": include_graph,
        }

    async def _answers_for_agents_async(self,
                                        graph_json: Dict[str, Any],
                                        agent_names: List[str],
                                        question: str,
                                        q_md5: str,
                                        allow_new_llm: bool = True) -> Dict[str, str]:
        """
        Asynchronously get answers from agents in batch:
        - use cache first
        - for cache misses, build jobs and call llm.answer_batch_async
        - write results back to cache after completion
        """
        out: Dict[str, str] = {}

        # 1) cache hits (key includes prompt_hash for PO-aware invalidation)
        to_query: List[str] = []
        for ag in agent_names:
            ph = self.prompt_hash_map.get(ag, "")
            ck = f"{q_md5}::{ag}::{ph}"
            if ck in self.cache:
                out[ag] = self.cache[ck].get("answer", "")
            else:
                to_query.append(ag)

        # 2) if new LLM calls are not allowed or LLM is disabled, mark remaining as unanswerable and return
        if (not allow_new_llm) or (not self.use_llm) or (len(to_query) == 0):
            for ag in to_query:
                out[ag] = "unanswerable"
            return out

        # 3) build jobs
        jobs: List[Dict[str, Any]] = []
        job_agents: List[str] = []
        for ag in to_query:
            job = self._prepare_agent_job(graph_json, ag, question)
            if job is not None:
                jobs.append(job)
                job_agents.append(ag)

        # 4) concurrent call
        if jobs:
            answers = await self.llm.answer_batch_async(
                jobs,
                concurrency=int(getattr(self.args, "llm_workers_train", 8))
            )
            # 5) fill results and write to cache (with prompt_hash)
            for ag, ans in zip(job_agents, answers):
                out[ag] = ans
                ph = self.prompt_hash_map.get(ag, "")
                rec = {"qid_md5": q_md5, "agent_id": ag, "prompt_hash": ph, "answer": ans}
                with self.cache_lock:
                    self.cache[f"{q_md5}::{ag}::{ph}"] = rec
                    with open(self.cache_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            # optional: global throttling (as needed)
            delay = float(getattr(self.args, "llm_delay", 0.0))
            if delay > 0:
                await asyncio.sleep(delay)

        return out

    def _answers_for_agents_parallel(self, *args, **kwargs) -> Dict[str, str]:
        """
        Adapter for the old name: internally uses the asyncio version.
        """
        return asyncio.run(self._answers_for_agents_async(*args, **kwargs))

   # -------- Train one pass (KL: main + type) --------
    def train(self, graphs: List[HeteroData], json_dir: str):
        """
        Training uses the sum of two KL divergences:
        loss = KL( softmax(logits)      || target )
            + KL( softmax(task_logits) || target )   # task_logits is p(agent | question_type)
        No other regularizers/auxiliary losses are used.
        """
        self.model.train()
        total_loss = 0.0
        total_em, total_f1, n_eval = 0.0, 0.0, 0

        order = list(range(len(graphs)))
        if getattr(self.args, "shuffle", False):
            random.shuffle(order)

        pbar = tqdm(order, desc="Train")
        for idx in pbar:
            data = graphs[idx].to(self.device)
            self._inject_prompt_version(data)

            # forward
            out = self.model(data)
            if isinstance(out, dict):
                logits = out["logits"]                     # [A]
                task_logits = out.get("task_logits", None) # [A] or None
            else:
                logits = out
                task_logits = None

            probs_main = F.softmax(logits, dim=-1)         # [A]

            agent_names = self._agent_list(data)
            assert len(agent_names) == int(logits.numel()), "Agent names mismatch with logits size."

            q_text = getattr(data, "question_text", None)
            gold   = getattr(data, "answer_text", None)
            if not isinstance(q_text, str) or not isinstance(gold, str):
                continue
            _gidx = idx if getattr(self.args, "dataset", "").lower() in ("ngqa", "glen") else -1
            q_md5  = self._qid_md5(q_text, graph_idx=_gidx)

            gjson = self._get_graph_json(json_dir, q_text, graph_idx=_gidx)
            if gjson is None:
                continue

            # get all agents' answers -> build soft targets
            agent_answers = self._answers_for_agents_parallel(
                gjson, agent_names, q_text, q_md5, allow_new_llm=True
            )

            per_agent_f1 = {ag: f1_score(agent_answers.get(ag, ""), gold) for ag in agent_names}
            names, target = self._soft_targets_from_f1(
                per_agent_f1,
                tau=getattr(self.args, "target_tau", 0.25),
                eps=getattr(self.args, "label_smooth", 1e-3),
            )

            # align target to current
            name2i = {n: i for i, n in enumerate(names)}
            tgt = torch.zeros_like(probs_main)
            for i, ag in enumerate(agent_names):
                if ag in name2i:
                    tgt[i] = target[name2i[ag]]
                else:
                    tgt[i] = 0.0
            tgt = tgt / (tgt.sum() + 1e-9)

            # KL(main)
            loss_main = F.kl_div(torch.log(probs_main + 1e-9), tgt, reduction="batchmean")

            if isinstance(task_logits, torch.Tensor) and task_logits.shape == logits.shape:
                probs_type = F.softmax(task_logits, dim=-1)
                loss_type = F.kl_div(torch.log(probs_type + 1e-9), tgt, reduction="batchmean")
            else:
                loss_type = torch.tensor(0.0, device=logits.device)

            loss = loss_main + loss_type

            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()

            total_loss += float(loss.detach().cpu())

            probs_map = {ag: float(probs_main[i].detach().cpu()) for i, ag in enumerate(agent_names)}
            final_pred = self._aggregate_answers(agent_answers, probs_map)
            em = exact_match(final_pred, gold)
            f1 = f1_score(final_pred, gold)
            total_em += em
            total_f1 += f1
            n_eval += 1

            pbar.set_postfix(
                loss=f"{total_loss/max(n_eval,1):.4f}",
                EM=f"{total_em/max(n_eval,1):.3f}",
                F1=f"{total_f1/max(n_eval,1):.3f}",
            )

            # ---- Diagnostic data collection ----
            q_type = getattr(data, "question_type", None)
            if not isinstance(q_type, str) or not q_type.strip():
                q_type = "unknown"

            for ag in agent_names:
                ag_f1 = per_agent_f1.get(ag, 0.0)
                self.diag_agent_type_f1[(ag, q_type)].append(ag_f1)

            # Accumulate weight vector per question type
            self.diag_type_weight_counts[q_type] += 1
            for ag, w in probs_map.items():
                self.diag_type_weights[q_type][ag] += w

            # Collect failure cases: any agent with partial F1 (almost correct)
            for ag in agent_names:
                ag_f1 = per_agent_f1.get(ag, 0.0)
                if ag_f1 < 1.0 - 1e-6 and em == 0:
                    self.diag_failures.append({
                        "qid_md5": q_md5,
                        "question": q_text,
                        "gold": gold,
                        "agent_id": ag,
                        "agent_answer": agent_answers.get(ag, ""),
                        "agent_f1": ag_f1,
                        "question_type": q_type,
                    })

            record = {
                "qid_md5": q_md5,
                "question": q_text,
                "gold": gold,
                "final_pred": final_pred,
                "EM": em,
                "F1": f1,
                "agent_probs": probs_map,
                "per_agent_answers": agent_answers,
                "per_agent_f1": per_agent_f1,
                "question_type": q_type,
            }
            if em == 1:
                self._write_jsonl(self.correct_log, record)
            else:
                self._write_jsonl(self.incorrect_log, record)

        avg_loss = total_loss / max(n_eval, 1)
        avg_em   = total_em / max(n_eval, 1)
        avg_f1   = total_f1 / max(n_eval, 1)
        print(f"[Train/Epoch Summary] loss={avg_loss:.4f} EM={avg_em:.3f} F1={avg_f1:.3f}")
        return avg_loss, avg_em, avg_f1



    # -------- Evaluation (val/test) — stable top-k + get-all-then-subset --------
    @torch.no_grad()
    def evaluate(self, graphs: List[HeteroData], json_dir: str,
                 split_name: str = "val", allow_new_llm: bool = True):
        """
        Evaluation phase:
          1) Collect all agent answers (from cache; no new LLM calls if allow_new_llm=False)
          2) Stable top-k selection (sorted by (-prob, index) for deterministic tie-breaking)
          3) Aggregate top-k answers with probabilities to produce final prediction
        """
        self.model.eval()
        total_em, total_f1, n_eval = 0.0, 0.0, 0

        if split_name == "val":
            ok_log, bad_log = self.val_correct_log, self.val_incorrect_log
        elif split_name == "test":
            ok_log, bad_log = self.test_correct_log, self.test_incorrect_log
        else:
            ok_log = os.path.join(self.args.out_dir, f"correct_{split_name}.jsonl")
            bad_log = os.path.join(self.args.out_dir, f"incorrect_{split_name}.jsonl")

        for p in [ok_log, bad_log]:
            if os.path.exists(p):
                os.remove(p)

        pbar = tqdm(range(len(graphs)), desc=f"Evaluate[{split_name}]")
        for idx in pbar:
            data = graphs[idx].to(self.device)
            self._inject_prompt_version(data)

            out = self.model(data)
            logits = out["logits"] if isinstance(out, dict) else out  # [A]
            probs  = F.softmax(logits, dim=-1)
            agent_names = self._agent_list(data)
            assert len(agent_names) == int(logits.numel()), "Agent names mismatch with logits size."

            q_text = getattr(data, "question_text", None)
            gold   = getattr(data, "answer_text", None)
            if not isinstance(q_text, str) or not isinstance(gold, str):
                continue
            _gidx = idx if getattr(self.args, "dataset", "").lower() in ("ngqa", "glen") else -1
            q_md5  = self._qid_md5(q_text, graph_idx=_gidx)

            gjson = self._get_graph_json(json_dir, q_text, graph_idx=_gidx)
            if gjson is None:
                continue

            all_agent_answers = self._answers_for_agents_parallel(
                gjson, agent_names, q_text, q_md5, allow_new_llm=allow_new_llm
            )

            A = len(agent_names)
            k_cfg = getattr(self.args, "topk_eval", None)
            k = A if (k_cfg is None or int(k_cfg) <= 0 or int(k_cfg) > A) else int(k_cfg)
            order_idx = sorted(range(A), key=lambda i: (-float(probs[i]), i))
            sel_idx = order_idx[:k]
            sel_agents = [agent_names[i] for i in sel_idx]

            probs_all  = {ag: float(probs[i].detach().cpu()) for i, ag in enumerate(agent_names)}
            probs_topk = {ag: probs_all[ag] for ag in sel_agents}
            agent_answers_topk = {ag: all_agent_answers.get(ag, "") for ag in sel_agents}

            final_pred = self._aggregate_answers(agent_answers_topk, probs_topk)

            em = exact_match(final_pred, gold)
            f1 = f1_score(final_pred, gold)
            total_em += em
            total_f1 += f1
            n_eval += 1

            pbar.set_postfix(
                EM=f"{total_em/max(n_eval,1):.3f}",
                F1=f"{total_f1/max(n_eval,1):.3f}",
                topk=k,
            )

            record = {
                "qid_md5": q_md5,
                "question": q_text,
                "gold": gold,
                "final_pred": final_pred,
                "EM": em,
                "F1": f1,
                "topk": k,
                "selected_agents": sel_agents,
                "agent_probs_topk": probs_topk,
                "per_agent_answers_topk": agent_answers_topk
            }
            if em == 1:
                self._write_jsonl(ok_log, record)
            else:
                self._write_jsonl(bad_log, record)

        avg_em = total_em / max(n_eval, 1)
        avg_f1 = total_f1 / max(n_eval, 1)
        print(f"[Eval/{split_name}] EM={avg_em:.3f} F1={avg_f1:.3f} topk={getattr(self.args, 'topk_eval', 0)}")
        return avg_em, avg_f1