import sys, os, argparse, asyncio, torch, spacy
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from graph_build import load_agents, process_dataset, load_data_samples
from graph_build.embedders import HFBertEmbedder
from graph_build.process import process_dataset_parallel
from sentence_transformers import SentenceTransformer  
import transformers
from concurrent.futures import ThreadPoolExecutor




def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=str, choices=["newsqa", "hotpotqa", "2wiki", "triviaqa", "ngqa", "glen"], default="hotpotqa")
    ap.add_argument("--split", type=str, default="validation")
    ap.add_argument("--limit", type=int, default=-1)

    ap.add_argument("--out_json", type=str, default="data/graphs_json")
    ap.add_argument("--out_pyg", type=str, default="data/graphs_pyg.pt")

    ap.add_argument("--embed_backend", type=str, choices=["bert","sbert","hash"], default="bert")
    ap.add_argument("--embed_model", type=str, default="bert-base-uncased")
    ap.add_argument("--embed_pooling", type=str, choices=["mean","cls","first_last_avg"], default="mean")
    ap.add_argument("--embed_max_length", type=int, default=256)
    ap.add_argument("--embed_batch_size", type=int, default=64)
    ap.add_argument("--embed", type=int, default=1)

    ap.add_argument("--hash_dim", type=int, default=256)

    ap.add_argument("--agents_cfg", type=str, default="")
    ap.add_argument("--use_llm", type=int, default=1)
    ap.add_argument("--llm_model", type=str, default="gpt-4o-mini")
    ap.add_argument("--llm_temp", type=float, default=0.0)
    ap.add_argument("--llm_max_tokens", type=int, default=400)

    ap.add_argument("--window_size", type=int, default=0)
    ap.add_argument("--top_k_sem", type=int, default=6)
    ap.add_argument("--min_sim", type=float, default=0.35)
    
    ap.add_argument("--start", type=int, default=None, help="Start row index (0-based)")
    ap.add_argument("--end", type=int, default=None, help="End row index (exclusive)")
    ap.add_argument("--csv_path", type=str, default="")
    ap.add_argument("--csv_encoding", type=str, default="utf-8")
    ap.add_argument("--keep_difficulty", type=str, default="all")
    return ap.parse_args()




def main():
    args = parse_args()
    print(f"Task: {args.task} | Split: {args.split}")


    nlp = spacy.load("en_core_web_trf")
    # Embedder
    embedder = None
    if args.embed:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
       
        embedder = HFBertEmbedder(
            model_name=args.embed_model,
            pooling=args.embed_pooling,
            max_length=args.embed_max_length,
            batch_size=args.embed_batch_size,
            device=dev,
        )
        print(f"[Info] Using HF BERT: {args.embed_model} (pooling={args.embed_pooling}) on {dev}")

    # Agents
    agents = load_agents(getattr(args, "agents_cfg", None) or None)

    # Data loading (normalized to list[dict]: id/question/context/answer)
    ds_list = load_data_samples(
        task=args.task,
        split=args.split,
        start=args.start,
        end=args.end,
        max_samples=(args.limit if args.limit and args.limit > 0 else 10**9),
        csv_path=getattr(args, "csv_path", None),
        csv_encoding=getattr(args, "csv_encoding", "utf-8"),
        keep_difficulty=getattr(args, "keep_difficulty", "medium"),
    )


    # Pass limit to asynchronous processing
    if args.limit is None or args.limit <= 0:
        args.limit = len(ds_list)

    # Asynchronous concurrent processing
    # asyncio.run(process_dataset(ds_list, args, nlp, embedder, agents))
    process_dataset_parallel(ds_list, args, nlp, embedder, agents, max_workers=4)
    # process_dataset(ds_list, args, nlp, embedder, agents)


if __name__ == "__main__":
    main()
