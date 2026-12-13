# Mini-Crossword Solver

CS 557 final project (Avery Mattoon, Yutong Hu).

The LLM proposes candidate answers for each clue, and classical **A\* search** fills the 5×5 grid. The baseline is Tree of Thoughts (ToT; Yao et al., NeurIPS 2023), where the LLM drives every search step.

**Headline (20 test puzzles):** with Gemini 3.5 Flash-Lite, our method gets 74.5% of words right against ToT + GPT-4's 60.0%, using 17.6 LLM calls per puzzle instead of 166. See [Results](#results).

## Method
1. **Propose.** One LLM call returns k answers per clue (default 5), each with a confidence from 0 to 100.
2. **Search.** A\* over partial grids.
   - Step cost: −log(confidence).
   - Heuristic: the sum of each unfilled slot's cheapest candidate that still fits the placed letters. It ignores conflicts between unfilled slots, so it is admissible.
   - Forward checking, and the most-constrained slot is filled first.
   - A slot with no fitting candidate may be left unresolved at a fixed cost.
3. **Re-prompt.** For each unresolved slot, ask the LLM again with the clue plus the letter pattern from its crossing words (e.g. `A _ E N _`). The prompt lists the words already tried, and the model may answer nothing. If the pattern gives nothing new, ask with the clue alone. Then search again with the new candidates. The budget is 20 re-prompts per puzzle.
4. **+ dictionary** (`AStarConfig(dictionary=True)`; the variant we report as our main method, fixed before the test run). It uses the word list `data/words5.txt` in four ways:
   - **Re-prompts list the matching words** when at most 50 match the pattern. The LLM then only judges which one fits the clue.
   - **Nonsense rows are rejected.** The search drops grids where an unresolved slot's letters, all fixed by crossing words, are not a real word.
   - **Stuck slots trigger conflict re-prompts.** A slot is stuck when there is nothing left to ask it. Its crossing words are then re-asked, and the slot itself is re-asked without each crossing letter in turn.
   - **Non-words are filtered.** Re-prompt answers not in the list are dropped, because small models fill patterns with invented letters. First-call answers not in the list keep 0.1 × their confidence.

   **Plain A\*** (`AStarConfig()`) uses no word list.

Code: [`src/crossword/astar.py`](src/crossword/astar.py).

## Ablations
Each ablation changes one thing from the main method (`ABLATIONS` in `astar.py`). They run on the test puzzles with the same settings as the main run, and share its cached first LLM call:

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
  02_astar_method.ipynb            our method, ablations, comparison with ToT (Colab-ready)
tests/test_astar.py   solver tests (scripted LLM)
results/              one .jsonl file per method × model × split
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
Run from the repo root. **Notebooks** work locally or on Colab. Notebook 02 has a "How to run" cell. Its defaults are Qwen3-14B and + dictionary, the dev step is skipped, and results and the cache are saved to Google Drive.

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

## Results
Test split: the 20 puzzles ToT reports on. The numbers come from `results/*__test.jsonl`, and notebook 02 (sections 4–5) rebuilds the tables. Calls and tokens are per puzzle. ToT's numbers come from its released logs, and its output tokens are a lower bound. Each game is 5 percentage points of game accuracy.

### Comparison with ToT
| Method | LLM | Letter % | Word % | Game % (solved) | LLM calls | Input tokens | Output tokens |
|---|---|---|---|---|---|---|---|
| ToT (paper) | GPT-4 | 78.0 | 60.0 | 20 (4) | 166.4 | 108,193 | ≥17,051 |
| **Ours: A\* + dictionary** | Gemini 3.5 Flash-Lite | **89.0** | **74.5** | **30 (6)** | 17.6 | 2,930 | 538 |
| Ours: A\* + dictionary | Qwen3-14B (4-bit) | 57.8 | 32.5 | 5 (1) | 20.4 | 3,315 | 1,412 |
| Ours: A\* plain | Qwen3-14B (4-bit) | 65.8 | 40.0 | 10 (2) | 9.2 | 1,327 | 1,040 |

### Ablations (Qwen3-14B, + dictionary)
| Variant | Letter % | Word % | Game % | LLM calls | Nodes expanded |
|---|---|---|---|---|---|
| A\* (ours) | 57.8 | 32.5 | 5 | 20.4 | 478 |
| uniform-cost (no h) | 57.8 | 32.5 | 5 | 20.4 | 813 |
| no pruning | 58.4 | 32.5 | 5 | 20.1 | 78,950 |
| no re-prompting | 53.4 | 25.0 | 0 | 1.0 | 44 |
| greedy best-first | 34.8 | 17.5 | 5 | 20.4 | 66 |
| DFS (ToT-style) | 40.0 | 20.5 | 5 | 20.4 | 64 |

### Findings
- **With Gemini, our method beats ToT + GPT-4 on all three metrics,** using about 9× fewer LLM calls and about 37× fewer input tokens. On word accuracy it does better on 12 puzzles, ties on 6 and does worse on 2.
- **Comparing whole grids by total cost matters most.** On the same candidates, A\* beats DFS by 12.0 word points (10 puzzles better, 6 tied, 4 worse) and greedy by 15.0. DFS commits to the most confident word first, as ToT does.
- **The heuristic and forward checking save search, not accuracy.** Uniform-cost finds the same grids as A\* but expands 70% more nodes. Without pruning, the search expands about 165× more nodes and hits the 50,000-node budget.
- **Re-prompting adds 7.5 word points,** at the cost of about 20 calls instead of 1.
- **The dictionary did not help Qwen3-14B.** Plain A\* scored 7.5 word points higher (8 puzzles better, 7 tied, 5 worse) with fewer than half the calls. The word list did make the right answer available more often (51.5% of slots against 45.5%). But the model gave wrong listed words high confidence (e.g. ETERN 1.00 for "To put into action"), and the search then picked those.
- **For Qwen3-14B the limits are knowledge and calibration.** The right answer was among the first-call candidates for 32.5% of slots, and among all candidates after re-prompting for 51.5%. Gemini's figures are 45.0% and 80.5%.

### Caveats
- **Different models.** Gemini 3.5 Flash-Lite is much newer than GPT-4, and ToT was not re-run with it. So the comparison shows what our method achieves at far lower cost, not a same-model comparison. The puzzles have been public since 2023 and may be in newer models' training data.
- **Small sample.** 20 test puzzles is few: one puzzle moves game accuracy by 5 points.
- **Missing runs.** Gemini was run only with the main method (no plain run, no ablations). Qwen ran in 4-bit.
- **How the settings were fixed.** The + dictionary variant was fixed as the main method before the test run; the plain run was planned as an extra row and is reported as it came out. No settings were changed after seeing test results. The dictionary changes were developed on a few dev puzzles.

Speed: Qwen3-14B in 4-bit with + dictionary takes about 2 minutes per puzzle on a Colab GPU.
