# EvolveRouter

**Co-Evolving Routing and Prompt for Multi-Agent Question Answering**

## Overview

EvolveRouter is a framework that jointly improves multi-agent routing and agent prompt quality through a closed-loop co-evolution process. It addresses two key limitations of existing routing methods: (1) treating agent behavior as fixed, and (2) relying on rigid collaboration schemes.

The framework consists of three stages:

1. **Router Training** — A heterogeneous GNN (RouterGNN) learns query-dependent routing distributions over a pool of 24 agents (4 backbone LLMs x 6 prompting roles) by encoding queries, entities, and agents into a knowledge graph.

2. **Closed-Loop Prompt Refinement** — Router diagnostics identify underperforming agents, a rewriter LLM generates targeted prompt revisions, and a validation gate filters harmful rewrites. The router is then fine-tuned on the updated agent pool. This loop repeats for multiple rounds.

3. **Adaptive Inference** — An answer-agreement stopping rule dynamically determines how many agents to consult per query, reducing inference cost by 69-88% while maintaining or improving F1.

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_trf
```

Set environment variables for LLM access:
```bash
export TOGETHER_API_KEY="your-key"
```

## Quick Start

### Build Knowledge Graphs
```bash
python scripts/build_graph_all.py \
  --task hotpotqa --split train --limit 500 \
  --out_json data/hotpotqa_train_json \
  --out_pyg data/hotpotqa_train.pt \
  --embed 1 --use_llm 1
```

### Enrich Question Types
```bash
# Rule-based (for datasets with known type labels like 2Wiki/HotpotQA)
python scripts/enrich_question_type.py \
  --dataset hotpotqa \
  --in_dir data/hotpotqa_train_json \
  --out_dir data/hotpotqa_train_json_enriched

# LLM-based (for datasets without type labels)
python scripts/enrich_question_type_llm.py \
  --in_dir data/newsqa_train_json \
  --out_dir data/newsqa_train_json_enriched
```

### Re-embed and Reorder Graphs
```bash
python scripts/reembed_json_to_pt.py \
  --json_dir data/hotpotqa_train_json_enriched \
  --out_pt data/hotpotqa_train_graphs_ordered.pt \
  --embed 1
```

### Train Router (Stage 1)
```bash
python scripts/train_router.py \
  --dataset hotpotqa \
  --pt_path data/hotpotqa_train.pt \
  --json_dir data/hotpotqa_train_json \
  --val_pt_path data/hotpotqa_val.pt \
  --val_json_dir data/hotpotqa_val_json \
  --test_pt_path data/hotpotqa_test.pt \
  --test_json_dir data/hotpotqa_test_json \
  --out_dir runs/hotpotqa \
  --hid_dim 256 --layers 2 --use_llm 1
```

### Prompt Optimization (Stage 2)
```bash
python scripts/po_orchestrate.py \
  --dataset hotpotqa \
  --base_ckpt runs/hotpotqa/router.ckpt.pt \
  --out_dir runs/hotpotqa_po \
  --max_rounds 3
```

### Adaptive K Inference (Stage 3)
```bash
python scripts/adaptive_k.py \
  --ckpt runs/hotpotqa_po/round2/router.ckpt.pt \
  --test_pt data/hotpotqa_test.pt \
  --cache runs/hotpotqa_po/round2/agent_answers_cache.jsonl
```

## Project Structure

```
EvolveRouter/
├── evolverouter/          # Core model and utilities
│   ├── model.py           # RouterGNN (heterogeneous GNN)
│   ├── llm.py             # LLM wrapper
│   └── text_utils.py      # F1, EM, text normalization
├── graph_build/           # Knowledge graph construction
├── scripts/
│   ├── train_router.py    # Stage 1: Router training
│   ├── po_orchestrate.py  # Stage 2: Prompt optimization loop
│   ├── po_diagnose.py     # Diagnostic analysis for PO
│   ├── po_rewrite.py      # LLM-based prompt rewriting
│   └── adaptive_k.py      # Stage 3: Adaptive K inference
└── prompts/               # Agent role prompts and type vocabs
```
