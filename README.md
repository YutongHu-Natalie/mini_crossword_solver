# Mini-Crossword Solver

CS 557 final project (Avery Mattoon, Yutong Hu).

The LLM proposes candidate answers for each clue, and classical **A\* search** fills the 5×5 grid. The baseline is Tree of Thoughts (ToT; Yao et al., NeurIPS 2023), where the LLM drives every search step.

## Method
1. **Propose.** One LLM call returns k answers per clue (default 5), each with a confidence from 0 to 100.
2. **Search.** A\* over partial grids.
   - Step cost: −log(confidence).
   - Heuristic: the sum of each unfilled slot's cheapest candidate that still fits the placed letters. It ignores conflicts between unfilled slots, so it is admissible.
   - Forward checking, and the most-constrained slot is filled first.
   - A slot with no fitting candidate may be left unresolved at a fixed cost.
3. **Re-prompt.** For each unresolved slot, ask the LLM again with the clue plus the letter pattern from its crossing words (e.g. `A _ E N _`). The prompt lists the words already tried, and the model may answer nothing. If the pattern gives nothing new, ask with the clue alone. Then search again with the new candidates. The budget is 20 re-prompts per puzzle.
4. **+ dictionary (optional variant).** If at most 50 words in `data/words5.txt` match the pattern, the re-prompt lists them. The LLM then only picks the word that fits the clue.
   The search also rejects grids where an unresolved slot's letters, all fixed by crossing words, are not a real word. If an unresolved slot is stuck, its crossing words are re-asked, and the slot is re-asked without each crossing letter in turn. Re-prompt answers not in the word list are dropped (small models fill patterns with invented letters), and first-call answers not in the list keep 0.1 × their confidence.

Code: [`src/crossword/astar.py`](src/crossword/astar.py).

## Ablations
Each ablation changes one thing (`ABLATIONS` in `astar.py`):

| Variant | Change |
|---|---|
| greedy best-first | Order the search by h only |
| uniform-cost | Order the search by g only (no heuristic) |
| DFS (ToT-style) | Take the most confident fitting word; return the first full grid |
| no pruning | No forward checking; fixed slot order |
| no re-prompting | First LLM call only |

## Data
- `data/mini0505.json`: the ToT mini-crossword set, 156 puzzles (MIT, see `data/TOT_LICENSE`).
- Fixed splits ([`data.py`](src/crossword/data.py)):
  - **test:** the same 20 puzzles ToT reports on.
  - **fewshot:** 5 puzzles used in ToT's prompts; never used.
  - **dev:** the other 131, for tuning.
- `data/tot_logs/`: ToT's released GPT-4 runs, used to reproduce the paper's numbers.
- `data/words5.txt`: 16,989 five-letter words from [GCIDE](https://www.gnu.org/software/gcide/) (Webster's 1913, GPL), [ENABLE](https://github.com/dolph/dictionary) (public domain) and [dwyl/english-words](https://github.com/dwyl/english-words) (Unlicense).
  - Covers ~93% of the answers.
  - Rebuild it with `python scripts/build_wordlist.py`.
  - General vocabulary only: never add the puzzle answers to it.

## Metrics
- Letter-, word- and game-level accuracy, as in ToT.
- LLM calls and input/output tokens per puzzle.
- Nodes expanded per puzzle.

## Layout
```
src/crossword/
  astar.py            our solver and its variants
  tot.py, tot_prompts.py, env.py   ToT DFS baseline (port of the official code)
  llm.py              model backends (openai / gemini / hf / scripted) and the response cache
  experiment.py       running, saving and summarizing results
  data.py, metrics.py, wordlist.py
  fake.py             fake LLM for dry runs (its scores mean nothing)
notebooks/
  01_data_and_tot_baseline.ipynb   data, splits, ToT reproduction and re-run
  02_astar_method.ipynb            our method, ablations, comparison with ToT
scripts/
  run.py              command-line runner
  run.sbatch          SLURM job (CPU)
  build_wordlist.py   builds data/words5.txt
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                                 # core: openai, python-dotenv, pandas
pip install tiktoken jupyter                     # exact token counts, notebooks
pip install "transformers>=4.51" accelerate torch    # local models (Qwen3 needs >=4.51)
```
API keys go in `.env`, which git ignores: `GEMINI_API_KEY=...` and/or `OPENAI_API_KEY=...`. Local models and the fake model need no key.

## Running
Run from the repo root. **Notebooks** work locally or on Colab: set `MODEL_CHOICE` and run top to bottom.

**Command line:**
```bash
python scripts/run.py --backend fake --n 3                          # dry run
python scripts/run.py --model ../models/Qwen3-8B --split dev --n 20 --methods astar ablations
python scripts/run.py --model ../models/Qwen3-8B --split dev --n 20 --dictionary
python scripts/run.py --model ../models/Qwen3-8B --split test --methods astar ablations tot
```
Tests: `python tests/test_astar.py` (or `pytest`).

Options: `--k`, `--max-reprompts`, `--dictionary`, `--tot-time-limit`, `--load-in-4bit`. `--model` takes a Hugging Face id or a local folder. See `--help`.

**SLURM** (CPU job; pass the same options):
```bash
mkdir -p logs
sbatch scripts/run.sbatch --split dev --n 20 --methods astar
MODEL=../models/Gemma4-E4B sbatch scripts/run.sbatch --split dev --n 20
```

## Results and cache
- Results: `results/<method>__<model>__<split>.jsonl`, one record per puzzle.
  - An interrupted run resumes where it stopped. Change the folder with `CROSSWORD_RESULTS` (notebook 02 uses Google Drive).
  - Non-default settings get their own file, e.g. `astar-dict`, `astar-k10`.
  - Commit these files to share results.
  - To rerun with a changed method, delete the old file first.
- LLM responses are cached in `cache/llm_cache.sqlite` (git ignores it; change the path with `CROSSWORD_CACHE`). Repeated calls are free, and variants share the first call.
- **Tune on dev only.** Run the test split once, at the end.

## Approximate cost per puzzle
| Method | LLM calls | Tokens |
|---|---|---|
| ToT + GPT-4 (paper logs) | 166 | ~125k |
| Ours (Qwen3-8B, early dev run) | ~10 | ~1.4k |

On CPU, Qwen3-8B with our method takes about 3–5 minutes per puzzle. ToT is practical only on a GPU.
