"""Run experiments from the command line (e.g. on a GPU cluster), no notebook needed.

Results go to results/<method>__<model>__<split>.jsonl, the same files the notebooks read,
and an interrupted run resumes where it stopped. LLM answers are cached in
cache/llm_cache.sqlite (or $CROSSWORD_CACHE), so re-running costs nothing.

Examples (from the repo root):
  # quick check with the fake model (no GPU, instant)
  python scripts/run.py --backend fake --split dev --n 5 --methods astar ablations

  # our method + ablations on 10 dev puzzles with a local Qwen3-8B
  python scripts/run.py --model ../models/Qwen3-8B --split dev --n 10 --methods astar ablations

  # final numbers: our method, ablations and ToT on the 20 test puzzles
  python scripts/run.py --model ../models/Qwen3-8B --split test --methods astar ablations tot
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crossword import get_split                                     # noqa: E402
from crossword.astar import ABLATIONS, AStarConfig, AStarSolver     # noqa: E402
from crossword.experiment import results_path, run, summarize       # noqa: E402
from crossword.llm import make_llm                                  # noqa: E402
from crossword.tot import ToTConfig, ToTSolver                      # noqa: E402


def build_llm(args):
    if args.backend == "fake":
        from crossword.fake import fake_crossword_llm
        return fake_crossword_llm(miss_rate=0.2)
    if args.backend == "hf":
        import torch
        if not torch.cuda.is_available():
            print("WARNING: no CUDA GPU visible; an 8B model on CPU will be very slow.", flush=True)
        else:
            print("GPU:", torch.cuda.get_device_name(0), flush=True)
        kw = {"load_in_4bit": args.load_in_4bit}
        if args.name:
            kw["name"] = args.name
        if args.thinking:
            kw["chat_template_kwargs"] = {"enable_thinking": True}
        return make_llm("hf", args.model, **kw)
    return make_llm(args.backend, args.model)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", default="hf", choices=["hf", "gemini", "openai", "fake"])
    p.add_argument("--model", help="hub id or local folder (hf), or API model name")
    p.add_argument("--name", help="model name for results files (default: folder name)")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--n", type=int, help="only the first N puzzles of the split")
    p.add_argument("--methods", nargs="+", default=["astar"], choices=["astar", "ablations", "tot"],
                   help="astar = our method; ablations = the 5 variants; tot = ToT DFS baseline")
    p.add_argument("--k", type=int, default=AStarConfig.k, help="candidates per clue (first call)")
    p.add_argument("--dictionary", action="store_true",
                   help="+ dictionary variant: re-prompts list word-list words matching the pattern")
    p.add_argument("--max-reprompts", type=int, default=AStarConfig.max_reprompts,
                   help="re-prompt budget per puzzle")
    p.add_argument("--tot-time-limit", type=int, default=ToTConfig.time_limit,
                   help="ToT states per puzzle (ToT paper: 100)")
    p.add_argument("--load-in-4bit", action="store_true", help="hf: 4-bit weights (needs bitsandbytes)")
    p.add_argument("--thinking", action="store_true", help="hf: leave Qwen3 thinking mode ON")
    args = p.parse_args()
    if args.backend != "fake" and not args.model:
        p.error("--model is required unless --backend fake")

    puzzles = get_split(args.split)[: args.n] if args.n else get_split(args.split)
    llm = build_llm(args)
    print(f"model: {llm.model} | split: {args.split} ({len(puzzles)} puzzles)\n", flush=True)

    jobs = []  # (label, solver)
    base = AStarConfig(k=args.k, max_reprompts=args.max_reprompts, dictionary=args.dictionary)
    if "astar" in args.methods:
        jobs.append(("A* (ours)", AStarSolver(llm, base)))
    if "ablations" in args.methods:
        for label, override in ABLATIONS.items():
            if override:  # the full method is "astar" above
                jobs.append((label, AStarSolver(llm, AStarConfig(**{**asdict(base), **override}))))
    if "tot" in args.methods:
        jobs.append(("ToT DFS", ToTSolver(llm, ToTConfig(time_limit=args.tot_time_limit))))

    rows = []
    for label, solver in jobs:
        print(f"=== {label} ({solver.name})", flush=True)
        t = time.time()
        recs = run(solver, puzzles, results_path(solver.name, llm.model, args.split))
        print(f"    {time.time() - t:.0f}s\n", flush=True)
        rows.append((label, summarize(recs)))

    cols = ["n", "letter_%", "word_%", "game_%", "llm_calls/puzzle", "input_tokens/puzzle",
            "output_tokens/puzzle", "nodes/puzzle"]
    print(f"{'method':22s}" + "".join(f"{c:>21s}" for c in cols))
    for label, s in rows:
        print(f"{label:22s}" + "".join(f"{s.get(c, ''):>21}" for c in cols))


if __name__ == "__main__":
    main()
