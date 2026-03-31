# -*- coding: utf-8 -*-
"""
RouterGNN (dataset-aware type vocab)

- Loads type vocab by priority:
  1) explicit `type_vocab`
  2) from JSON: prompts/{dataset_name}.json (or `type_vocab_path`)
  3) fallback DEFAULT_TYPE_VOCAB
- JSON can be:
  * list[str]
  * dict with one of keys: {"type_vocab","types","labels"} -> list[str]
- Keeps original return keys: {"logits","task_logits","p_task","gate_bb","gate_role","type_id"}
"""

import os
import json
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HGTConv, Linear
from torch_geometric.data import HeteroData


class RouterGNN(nn.Module):
    """
    Minimal, compatible router:
      - Main logits: question ⊙ agent → MLP → score
      - Task logits: question_type ⊙ agent → MLP → score
        * If `question_type` in vocab: use learnable type embedding
        * Else: fallback from question via `type_proj`
      - p_task = softmax(task_logits) over agent dim (p(agent|question_type))
    """

    # Fixed vocabularies (can be overridden)
    DEFAULT_BB_VOCAB   = ['gpt_oss_20b', 'llama3_8b_lite', 'mixtral_8x7b', 'qwen2p5_7b_turbo']  # 4
    DEFAULT_ROLE_VOCAB = ['cot', 'mad', 'raw', 'react_reflect', 'sc', 'summary']                 # 6

    # Fallback type vocab (used only if dataset loading not provided)
    DEFAULT_TYPE_VOCAB = [
        "comparison::Location", "comparison::Time", "comparison::Boolean", "comparison::Person", "comparison::Relation",
        "inference::Location", "inference::Time", "inference::Boolean", "inference::Person", "inference::Relation",
        "compositional::Location", "compositional::Time", "compositional::Boolean", "compositional::Person", "compositional::Relation",
        "bridge_comparison::Location", "bridge_comparison::Time", "bridge_comparison::Boolean", "bridge_comparison::Person", "bridge_comparison::Relation",
    ]

    def __init__(
        self,
        in_dim: int,
        hid_dim: int,
        num_layers: int,
        metadata,
        dropout: float = 0.2,
        # vocab sizes
        num_backbones: int = 4,
        num_roles: int = 6,
        # identity residual (placeholder)
        id_residual_weight: float = 0.5,
        # fixed vocabs
        bb_vocab: list | None = None,
        role_vocab: list | None = None,
        # exploration noise
        logit_noise_std: float = 0.0,
        # task/type modeling
        type_vocab: list | None = None,
        use_instance_norm: bool = False,
        type_label_smoothing: float = 0.05,
        # dataset-aware type vocab
        dataset_name: str | None = None,     # "hotpotqa", "2wiki", "newsqa", "triviaqa"
        type_vocab_path: str | None = None,  # override path like "/abs/prompts/hotpotqa.json"
        # prompt version embedding (for PO concept-drift mitigation)
        max_prompt_versions: int = 8,
    ):
        super().__init__()

        # Basic attrs
        self.num_backbones = int(num_backbones)
        self.num_roles = int(num_roles)
        self.num_agents = self.num_backbones * self.num_roles
        self.logit_noise_std = float(logit_noise_std)
        self.use_instance_norm = bool(use_instance_norm)
        self.type_label_smoothing = float(type_label_smoothing)

        # Backbones/roles
        bb_vocab   = list(bb_vocab)   if bb_vocab   is not None else list(self.DEFAULT_BB_VOCAB)
        role_vocab = list(role_vocab) if role_vocab is not None else list(self.DEFAULT_ROLE_VOCAB)
        if len(bb_vocab) != self.num_backbones or len(role_vocab) != self.num_roles:
            raise ValueError(
                f"bb_vocab/role_vocab sizes must be {self.num_backbones}/{self.num_roles}, "
                f"got {len(bb_vocab)}/{len(role_vocab)}."
            )
        self._bb_vocab_list   = bb_vocab
        self._role_vocab_list = role_vocab

        # Decide type vocab by priority
        if type_vocab is not None:
            _type_vocab_list = list(type_vocab)
        elif dataset_name is not None:
            _type_vocab_list = self._load_type_vocab_from_dataset(dataset_name, type_vocab_path)
        else:
            _type_vocab_list = list(self.DEFAULT_TYPE_VOCAB)

        # Normalize + dedup
        _type_vocab_list = self._dedup_preserve_order([self._norm_type_name(t) for t in _type_vocab_list])
        if len(_type_vocab_list) == 0:
            print("[RouterGNN][WARN] Empty type vocab; fallback to DEFAULT_TYPE_VOCAB.")
            _type_vocab_list = list(self.DEFAULT_TYPE_VOCAB)

        self._type_vocab_list = _type_vocab_list
        self._type_vocab_norm = [self._norm_type_name(t) for t in self._type_vocab_list]
        self._type_index = {t: i for i, t in enumerate(self._type_vocab_norm)}
        self.num_tasks = len(self._type_vocab_list)

        # Projections
        self.lin_q = Linear(in_dim, hid_dim)
        self.lin_e = Linear(in_dim, hid_dim)
        self.lin_a = Linear(in_dim, hid_dim)

        # HGT blocks
        self.convs = nn.ModuleList([
            HGTConv(in_channels=hid_dim, out_channels=hid_dim, metadata=metadata, heads=2)
            for _ in range(num_layers)
        ])

        # Placeholders for ckpt compat (not used in forward)
        self.bb_emb   = nn.Embedding(self.num_backbones, hid_dim)
        self.role_emb = nn.Embedding(self.num_roles,    hid_dim)
        self.agent_fuse = nn.Sequential(nn.Linear(hid_dim * 3, hid_dim), nn.ReLU(), nn.Linear(hid_dim, hid_dim))
        self.film_gamma = nn.Linear(hid_dim, hid_dim)
        self.film_beta  = nn.Linear(hid_dim, hid_dim)
        self.role_bias  = nn.Embedding(self.num_roles, 1)
        self.agent_bias = nn.Embedding(self.num_agents, 1)
        nn.init.zeros_(self.agent_bias.weight)
        self.id_residual_weight = nn.Parameter(torch.tensor(float(id_residual_weight)))
        self.bb_center_alpha   = nn.Parameter(torch.tensor(0.30))
        self.role_center_alpha = nn.Parameter(torch.tensor(0.30))
        self.bb_gate_head = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, self.num_backbones))
        self.role_gate_head = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, self.num_roles))
        self.ln_agent = nn.LayerNorm(hid_dim)

        # Prompt version embedding: v0 = zero → backward-compatible with old checkpoints
        self.prompt_version_emb = nn.Embedding(max_prompt_versions, hid_dim)
        nn.init.zeros_(self.prompt_version_emb.weight)


        # Dynamic K prediction head: query_emb → optimal K class
        # K_CHOICES = [1, 2, 3, 5, 10, 24]
        self.k_choices = [1, 2, 3, 5, 10, 24]
        self.k_head = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, len(self.k_choices)),
        )

        # Main routing head: MLP(h_q || h_a)  — concatenation-based scoring
        self.dropout  = nn.Dropout(p=dropout)
        self.head_q   = nn.Linear(hid_dim, hid_dim)
        self.head_a   = nn.Linear(hid_dim, hid_dim)
        self.scorer   = nn.Linear(hid_dim, 1)  # legacy, kept for compat
        self.scorer_concat = nn.Sequential(
            nn.Linear(hid_dim * 2, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, 1),
        )

        # Task routing head (t ⊙ a)
        self.type_emb  = nn.Embedding(self.num_tasks, hid_dim)  # used if type id known
        self.type_proj = nn.Linear(hid_dim, hid_dim)            # fallback from question
        self.head_t    = nn.Linear(hid_dim, hid_dim)
        self.scorer_t  = nn.Linear(hid_dim, 1)

        self.task_head = nn.Sequential(nn.Linear(hid_dim, hid_dim), nn.GELU(), nn.Linear(hid_dim, self.num_tasks))
        self._agent_task_skill_raw = nn.Parameter(torch.zeros(self.num_agents, self.num_tasks))
        self._bb_task_skill_raw    = nn.Parameter(torch.zeros(self.num_backbones, self.num_tasks))
        nn.init.normal_(self._agent_task_skill_raw, mean=0.0, std=0.02)
        nn.init.normal_(self._bb_task_skill_raw,    mean=0.0, std=0.02)
        self.softplus = nn.Softplus()

        self._convs_on_cpu = False

    # ---------------- utils ----------------
    @staticmethod
    def _norm(s: str) -> str:
        """Lowercase + collapse spaces/hyphens."""
        s = (s or "").strip().lower()
        s = re.sub(r"[\s\-]+", "_", s)
        return s

    @staticmethod
    def _norm_type_name(s: str) -> str:
        """Lowercase only."""
        return (s or "").strip().lower()

    @staticmethod
    def _dedup_preserve_order(items):
        """Dedup while preserving order."""
        seen = set()
        out = []
        for x in items:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    def _load_type_vocab_from_dataset(self, dataset_name: str, path_override: str | None = None) -> list[str]:
        """
        Load types from prompts/{dataset_name}.json or `path_override`.
        Accepted JSON:
          - list[str]
          - dict with one of {"type_vocab","types","labels"} -> list[str]
        On any error, fallback to DEFAULT_TYPE_VOCAB.
        """
        ds = (dataset_name or "").strip()
        if not ds:
            print("[RouterGNN][WARN] Empty dataset_name; using DEFAULT_TYPE_VOCAB.")
            return list(self.DEFAULT_TYPE_VOCAB)

        path = path_override or os.path.join("prompts", f"{ds}.json")
        try:
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except FileNotFoundError:
            print(f"[RouterGNN][WARN] Type file not found: {path}; using DEFAULT_TYPE_VOCAB.")
            return list(self.DEFAULT_TYPE_VOCAB)
        except Exception as e:
            print(f"[RouterGNN][WARN] Failed to load {path}: {e}; using DEFAULT_TYPE_VOCAB.")
            return list(self.DEFAULT_TYPE_VOCAB)

        if isinstance(obj, list) and all(isinstance(x, str) for x in obj):
            types = obj
        elif isinstance(obj, dict):
            types = None
            for key in ("type_vocab", "types", "labels"):
                val = obj.get(key, None)
                if isinstance(val, list) and all(isinstance(x, str) for x in val):
                    types = val
                    break
            if types is None:
                print(f"[RouterGNN][WARN] No valid ['type_vocab'|'types'|'labels'] in {path}; using DEFAULT_TYPE_VOCAB.")
                return list(self.DEFAULT_TYPE_VOCAB)
        else:
            print(f"[RouterGNN][WARN] Unsupported JSON in {path}; using DEFAULT_TYPE_VOCAB.")
            return list(self.DEFAULT_TYPE_VOCAB)

        return types

    def _parse_bb_role_id(self, name: str, bb2id: dict, role2id: dict) -> tuple[int, int]:
        """
        Parse "backbone::<bb>::agent::<role>" to ids.
        Raises if not in fixed vocabs.
        """
        m = re.match(r"^backbone::(.+?)::agent::(.+)$", self._norm(name))
        if not m:
            raise ValueError(f"Agent name format error: {name}")
        bb   = self._norm(m.group(1))
        role = self._norm(m.group(2))
        if bb not in bb2id:
            raise KeyError(f"Backbone '{bb}' not in vocab {list(bb2id.keys())}")
        if role not in role2id:
            raise KeyError(f"Role '{role}' not in vocab {list(role2id.keys())}")
        return bb2id[bb], role2id[role]

    def _apply_dropout_dict(self, x_dict):
        """Apply dropout to each tensor in a dict."""
        return {k: self.dropout(v) for k, v in x_dict.items()}

    def _run_convs(self, x_dict, edge_index_dict, device_str: str):
        """
        Run HGTConv stack. Fallback to CPU on unsupported MPS ops.
        """
        try:
            out = x_dict
            for conv in self.convs:
                out = conv(out, edge_index_dict)
                out = self._apply_dropout_dict(out)
            return out
        except NotImplementedError:
            if device_str == "mps":
                if not self._convs_on_cpu:
                    self.convs.to("cpu")
                    self._convs_on_cpu = True
                    print("[RouterGNN] HGTConv fallback to CPU for MPS.")
                x_cpu = {k: v.cpu() for k, v in x_dict.items()}
                ei_cpu = {k: v.cpu() for k, v in edge_index_dict.items()}
                out_cpu = x_cpu
                for conv in self.convs:
                    out_cpu = conv(out_cpu, ei_cpu)
                    out_cpu = self._apply_dropout_dict(out_cpu)
                return {k: v.to(device_str) for k, v in out_cpu.items()}
            else:
                raise

    # ---------------- forward ----------------
    def forward(self, data: HeteroData):
        """
        Inputs:
          data["question"].x: [1, Din]
          data["entity"].x:   [E, Din]
          data["agent"].x:    [A, Din]
          getattr(data, "question_type", None): Optional[str]
        Returns:
          {
            "logits": [A],          # main routing logits
            "task_logits": [A],     # type-based logits
            "p_task": [A],          # softmax over agents
            "gate_bb": [B],         # placeholder
            "gate_role": [R],       # placeholder
            "type_id": Optional[int],
            "query_emb": [H],
          }
        """
        dev = data["question"].x.device
        device_str = dev.type  # "mps"/"cuda"/"cpu"

        # Linear proj + HGT
        x_dict = {
            "question": self.lin_q(data["question"].x),
            "entity":   self.lin_e(data["entity"].x),
            "agent":    self.lin_a(data["agent"].x),
        }
        # Inject prompt version embedding (PO concept-drift signal)
        if hasattr(data["agent"], "prompt_version"):
            ver_ids = data["agent"].prompt_version.to(dev)  # [A] LongTensor
            x_dict["agent"] = x_dict["agent"] + self.prompt_version_emb(ver_ids)

        x_dict = self._run_convs(x_dict, data.edge_index_dict, device_str=device_str)

        # Scoring
        q  = x_dict["question"]              # [1,H]
        a  = x_dict["agent"]                 # [A,H]

        # Main routing: q ⊙ a  (original scoring)
        qh = self.head_q(q).expand_as(a)     # [A,H]
        ah = self.head_a(a)                  # [A,H]
        h  = torch.tanh(qh * ah)             # [A,H]
        h  = self.dropout(h)
        logits = self.scorer(h).squeeze(-1)  # [A]

        # Task routing: t ⊙ a
        raw_type = getattr(data, "question_type", None)
        type_id = None
        if isinstance(raw_type, str) and raw_type.strip():
            key = self._norm_type_name(raw_type)
            type_id = self._type_index.get(key, None)

        if type_id is not None:
            t_vec = self.type_emb(torch.tensor([type_id], device=dev)).squeeze(0)  # [H]
        else:
            t_vec = self.type_proj(q.squeeze(0))  # [H]

        th = self.head_t(t_vec).unsqueeze(0).expand_as(ah)  # [A,H]
        ht = torch.tanh(th * ah)                            # [A,H]
        ht = self.dropout(ht)
        task_logits = self.scorer_t(ht).squeeze(-1)         # [A]
        p_task = torch.softmax(task_logits, dim=-1)         # [A]

        # Optional instance-norm + noise (main logits only)
        if self.use_instance_norm:
            mu = logits.mean()
            sigma = logits.std(unbiased=False) + 1e-6
            logits = (logits - mu) / sigma

        if self.training and self.logit_noise_std > 0.0:
            logits = logits + torch.randn_like(logits) * self.logit_noise_std

        # Add per-agent bias AFTER instance-norm to prevent normalization
        # from erasing bias effects (critical for symmetric graphs)
        agent_names = getattr(data, "agent_names", None)
        if agent_names is not None and len(agent_names) == logits.numel():
            bb2id   = {self._norm(b): i for i, b in enumerate(self._bb_vocab_list)}
            role2id = {self._norm(r): i for i, r in enumerate(self._role_vocab_list)}
            role_ids = []
            agent_ids = []
            for idx_a, name in enumerate(agent_names):
                try:
                    bb_i, role_i = self._parse_bb_role_id(name, bb2id, role2id)
                    role_ids.append(role_i)
                    agent_ids.append(bb_i * self.num_roles + role_i)
                except (ValueError, KeyError):
                    role_ids.append(0)
                    agent_ids.append(idx_a % self.num_agents)
            role_ids_t  = torch.tensor(role_ids, device=dev)
            agent_ids_t = torch.tensor(agent_ids, device=dev)
            logits = logits + self.role_bias(role_ids_t).squeeze(-1) + self.agent_bias(agent_ids_t).squeeze(-1)

        # Dynamic K prediction
        k_logits = self.k_head(q.squeeze(0))  # [num_k_choices]

        # Placeholders for compatibility
        g_bb = torch.zeros(self.num_backbones, device=dev)
        g_ro = torch.zeros(self.num_roles,    device=dev)

        return {
            "logits": logits,
            "task_logits": task_logits,
            "p_task": p_task,
            "k_logits": k_logits,
            "gate_bb": g_bb,
            "gate_role": g_ro,
            "type_id": int(type_id) if type_id is not None else None,
            "query_emb": q.squeeze(0).detach(),   # [H]
            "agent_embs": a,                       # [A,H] post-HGT agent embeddings
        }
