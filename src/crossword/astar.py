"""Our method: the LLM proposes candidates, A* search fills the grid.

1. Candidates. ONE LLM call per puzzle asks for up to k answers per clue, each with a
   confidence 0-100. (ToT asks the LLM at every search step; we ask once.)
2. A* search over partial grids.
     state  : a set of placed words (slot -> word), all letters consistent
     action : place a candidate in the unfilled slot with the FEWEST consistent candidates
              (most-constrained-slot ordering)
     cost   : -log(confidence) of the placed word, so the cheapest full grid is the one
              the LLM finds most likely overall
     h      : for every unfilled slot, the cheapest candidate still consistent with the
              letters already placed, summed. It ignores conflicts between unfilled slots,
              so it never overestimates (admissible).
   Forward checking: candidates that no longer fit the placed letters are dropped
   automatically when a slot's options are computed.
   A slot whose candidates are all ruled out may be left UNRESOLVED at a fixed penalty
   cost (-log 0.05 ~ 3). Its cells are then filled by the crossing words. So A* always
   returns the cheapest full grid, possibly with a few unresolved slots.
   With the "+ dictionary" variant, an unresolved slot whose letters are all fixed by the
   crossing words must spell a word-list word; otherwise that grid is a dead end. Without
   this, confident but wrong crossing words can turn a row into nonsense (seen with
   Qwen3-14B: GIZMO, ERODE, DROWN made rows AZOVO, RMDEW, EOERN).
3. Re-prompting. For each unresolved slot we ask the LLM again, now giving the letter
   pattern its crossing words fixed (e.g. "S _ A _ E"). New candidates are added and the
   search restarts, so h is recomputed with the new candidates and stays admissible.
   Conflicts: when an unresolved slot is stuck (both its pattern and the clue alone were
   already asked, or the crossings fix every letter), its crossing words are probably
   wrong, so we re-ask those instead, least confident first, giving the letters of the
   other placed words.
   This repeats until no slot is unresolved, nothing new comes back, or the budget is used.
4. Ablations (AStarConfig.strategy / prune / reprompt; see ABLATIONS): greedy best-first,
   uniform-cost (no heuristic), ToT-style uninformed DFS, no forward checking, and no
   re-prompting. All use the same first LLM call, so with the cache on, the first call is
   paid once and the variants differ only in search (and in which re-prompts they make).
"""
from __future__ import annotations

import heapq
import itertools
import math
import re
from dataclasses import dataclass, asdict

from .data import SLOTS, Puzzle
from .llm import LLM
from .metrics import score_board

# cells (0-24, row-major) covered by each slot
CELLS = {**{f"h{i+1}": [i * 5 + j for j in range(5)] for i in range(5)},
         **{f"v{j+1}": [i * 5 + j for i in range(5)] for j in range(5)}}
# the slots crossing each slot (every row crosses every column)
CROSSING = {s: [t for t in CELLS if t[0] != s[0]] for s in CELLS}

# Asks for EXACTLY k answers per clue. "Up to k" made Qwen3-8B give ~1 answer for under
# half the clues (5-8 candidates instead of 50), which starves the search.
CANDIDATE_PROMPT = """You are solving a 5x5 mini crossword. Every answer is exactly 5 letters.
For EACH of the 10 clues below, give {k} different possible 5-letter answers, best first, each with your confidence (0-100) that it is correct.
Always give {k} answers for every clue, even when unsure: low-confidence guesses are useful.
Put one answer per line, in exactly this format (example: three answers for clue h1):
h1. APPLE 80
h1. AMPLE 15
h1. MAPLE 5
Cover all clues h1, h2, h3, h4, h5, v1, v2, v3, v4, v5: {k} lines each, {n_lines} lines in total. Output only these lines.

Clues:
{clues}
"""

# Re-prompt. It lists the words already tried for this slot: without that, the model
# mostly repeats them and the re-prompt adds nothing. It may also answer nothing: an empty
# answer means no real word fits, which suggests the crossing letters are wrong, and that
# is more useful than an invented word that happens to fit (seen with Qwen3-8B).
#
# With the "+ dictionary" variant (AStarConfig.dictionary) the prompt also lists the
# dictionary words that match the pattern, when there are few enough: the dictionary does
# the letter matching (which LLMs are bad at) and the LLM only judges the clue. The LLM may
# still answer a word that is not listed (~6% of answers are not in the word list).
PATTERN_PROMPT = """Crossword clue: {clue}
The answer has exactly 5 letters and must match this pattern, where _ is an unknown letter: {pattern}
{tried}{dictionary}List up to {k} possible answers, each with your confidence (0-100) that it is correct.
Only real words or names that fit the clue. If no real word fits, output nothing.
Use one line per answer, in exactly this format:
APPLE 80
Output only the lines.
"""

_WORD_LINE = re.compile(r"^\W*([A-Za-z]{5})\b\D*?(\d{1,3}(?:\.\d+)?)", re.M)


_SLOT_LABEL = re.compile(r"^\W*(?:\d+[.)]\W*)?([hv][1-5])\b\W*", re.I)   # "1. h2." too
_WORD_CONF = re.compile(r"(?<![A-Za-z])([A-Za-z]{5})(?![A-Za-z])[^A-Za-z0-9\n]*(\d{1,3}(?:\.\d+)?)")


def parse_candidates(text: str) -> dict[str, dict[str, float]]:
    """Candidate lines -> {slot: {WORD: confidence in (0, 1]}}; keeps the max per word.

    Accepts the requested "h1. APPLE 80" and the variants models drift into:
    several answers on one line ("h1. APPLE 80, AMPLE 15"), answers on unlabelled lines
    under a slot label ("h1:" then "- APPLE (80%)"), markdown bold, lower case. A word
    only counts with a confidence number after it, so prose is not read as answers."""
    out: dict[str, dict[str, float]] = {}
    slot = None
    for line in text.splitlines():
        m = _SLOT_LABEL.match(line)
        if m:
            slot, line = m.group(1).lower(), line[m.end():]
        if slot is None:
            continue
        for word, conf in _WORD_CONF.findall(line):
            c = min(max(float(conf) / 100, 0.01), 1.0)
            d = out.setdefault(slot, {})
            d[word.upper()] = max(d.get(word.upper(), 0), c)
    return out


def parse_pattern_candidates(text: str, pattern: str) -> dict[str, float]:
    """"APPLE 80" lines -> {WORD: conf}, keeping only words that match the pattern."""
    out: dict[str, float] = {}
    for word, conf in _WORD_LINE.findall(text):
        w = word.upper()
        if all(p in ("_", ch) for p, ch in zip(pattern, w)):
            out[w] = max(out.get(w, 0), min(max(float(conf) / 100, 0.01), 1.0))
    return out


STRATEGIES = ("astar", "greedy", "ucs", "dfs")


@dataclass
class AStarConfig:
    # --- ablations (the defaults are our full method) ---
    # strategy: "astar"  f = g + h (ours)
    #           "greedy" greedy best-first, f = h only (ignores the cost paid so far)
    #           "ucs"    uniform-cost search, f = g only (no heuristic): shows what h buys
    #           "dfs"    uninformed depth-first search, as in ToT: tries the most confident
    #                    fitting word first and returns the FIRST full grid it reaches
    #           Greedy and DFS leave a slot unresolved only when no candidate fits it.
    strategy: str = "astar"
    # prune: forward checking. On: h and slot ordering only count candidates that fit the
    # letters already placed (most-constrained slot first). Off: h uses all candidates
    # regardless of the board and slots are filled in fixed order h1..h5, v1..v5. Placed
    # words always agree with each other either way; that is the puzzle, not pruning.
    prune: bool = True
    k: int = 5                    # candidates per clue in the first call
    k_reprompt: int = 10          # candidates per re-prompt (short calls, so cheap)
    reprompt: bool = True         # pattern-conditioned re-prompting on/off
    max_reprompts: int = 20       # re-prompt calls per puzzle (Qwen3-8B used all 10 of
                                  # the old budget on 2 of 3 dev puzzles)
    reprompts_per_round: int = 3  # re-prompts between search restarts
    unresolved_penalty: float = 0.05  # a slot may stay unresolved at cost -log(0.05) ~ 3.0
    max_expansions: int = 50_000  # per search round (no LLM calls, so this is cheap)
    temperature: float = 0.0
    max_tokens: int = 2000
    # "+ dictionary" variant: re-prompts show the word-list words matching the pattern
    # (data/words5.txt, built by scripts/build_wordlist.py) when at most dict_max_matches
    # words match, and the search rejects grids where an unresolved slot's letters are all
    # fixed but spell no word-list word. Off by default: it adds a resource the LLM-only
    # method does not have.
    dictionary: bool = False
    dict_max_matches: int = 50
    # + dictionary: words not in the word list. Re-prompt answers that are not listed are
    # dropped: given a letter pattern, Qwen3-14B filled in letters (A Z _ V O -> AZEVO,
    # AZOVO, AZUVO...; G I Z _ _ -> GIZET, GIZEN) and four such non-words ended up in the
    # grid. First-call candidates not listed keep nonword_factor x their confidence, so a
    # confident out-of-list answer (~6% of gold) can still win but truncations like DISCH
    # or REMOV rarely do. Cost: answers missing from the list (~6%) are dropped or
    # discounted too (fake model, which never invents words: 100% -> 91% word accuracy).
    nonword_factor: float = 0.1


UNRESOLVED = "?"   # a slot left without a word; its cells come from the crossing words

# The ablations from the proposal: each changes ONE thing from the full method.
# Usage: AStarConfig(**{**base_settings, **ABLATIONS[name]})
ABLATIONS = {
    "A* (ours)":              {},
    "greedy best-first":      {"strategy": "greedy"},
    "uniform-cost (no h)":    {"strategy": "ucs"},
    "DFS (ToT-style)":        {"strategy": "dfs"},
    "A*, no pruning":         {"prune": False},
    "A*, no re-prompting":    {"reprompt": False},
}


def _board(assign: dict[str, str]) -> list:
    b = [None] * 25
    for s, w in assign.items():
        if w == UNRESOLVED:
            continue
        for c, ch in zip(CELLS[s], w):
            b[c] = ch
    return b


def _pattern(board, slot) -> str:
    return "".join(board[c] or "_" for c in CELLS[slot])


def _fits(word, board, slot) -> bool:
    return all(board[c] in (None, ch) for c, ch in zip(CELLS[slot], word))


def _deeper(a, b):
    """Of two (assignment, g) pairs, the one with more real words placed, then lower cost."""
    key = lambda x: (-sum(w != UNRESOLVED for w in x[0].values()), x[1])
    return a if key(a) <= key(b) else b


def _fill_unresolved(assign: dict[str, str]) -> dict[str, str]:
    return {s: assign.get(s, UNRESOLVED) for s in SLOTS}


class AStarSolver:
    def __init__(self, llm: LLM, config: AStarConfig | None = None, verbose: bool = False):
        self.llm = llm
        self.cfg = config or AStarConfig()
        self.verbose = verbose
        if self.cfg.strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, got {self.cfg.strategy!r}")

    @property
    def name(self) -> str:
        """Method name for results files: "astar" for the full method, else e.g.
        "dfs", "astar-noprune", "greedy-noreprompt"."""
        parts = [self.cfg.strategy]
        if not self.cfg.prune:
            parts.append("noprune")
        if not self.cfg.reprompt:
            parts.append("noreprompt")
        if self.cfg.dictionary:
            parts.append("dict")
        # non-default budgets get their own results file, so runs never mix settings
        d = AStarConfig()
        if self.cfg.k != d.k:
            parts.append(f"k{self.cfg.k}")
        if self.cfg.reprompt and self.cfg.max_reprompts != d.max_reprompts:
            parts.append(f"r{self.cfg.max_reprompts}")
        return "-".join(parts)

    # --- LLM ------------------------------------------------------------------
    def propose(self, puzzle: Puzzle) -> dict[str, dict[str, float]]:
        clues = "\n".join(f"{s}. {c}" for s, c in zip(SLOTS, puzzle.clues))
        prompt = CANDIDATE_PROMPT.format(k=self.cfg.k, n_lines=10 * self.cfg.k, clues=clues)
        text = self.llm.generate(prompt, n=1,
                                 temperature=self.cfg.temperature, max_tokens=self.cfg.max_tokens)[0]
        cands = parse_candidates(text)
        cands = {s: cands.get(s, {}) for s in SLOTS}
        if self.cfg.dictionary:
            from .wordlist import is_word
            cands = {s: {w: (q if is_word(w) else q * self.cfg.nonword_factor) for w, q in d.items()}
                     for s, d in cands.items()}
        return cands

    def dictionary_words(self, pattern: str, tried=()) -> list[str]:
        """Word-list words matching the pattern, minus those already tried; [] when the
        variant is off, the pattern has no known letter, or too many words match."""
        if not self.cfg.dictionary or "_" not in pattern or pattern == "_____":
            return []
        from .wordlist import match
        words = match(pattern)
        if len(words) > self.cfg.dict_max_matches:
            return []
        return [w for w in words if w not in set(tried)]

    def propose_pattern(self, puzzle: Puzzle, slot: str, pattern: str,
                        tried: list[str] = (), dict_words: list[str] = ()) -> dict[str, float]:
        tried_line = (f"Already tried, do not repeat: {', '.join(tried)}\n" if tried else "")
        # Neutral wording on purpose: "the answer is probably one of them" made Qwen3-8B
        # pick listed words that fit the letters but not the clue (ETERN for "To put into
        # action", GIANT for "A gadget") whenever the crossing letters were wrong.
        dict_line = (f"Dictionary words matching the pattern: {', '.join(dict_words)}\n"
                     "These only show which real words fit the letters. Choose one only if its "
                     "meaning fits the clue; it is fine if none does. You may also give a word "
                     "not listed.\n"
                     if dict_words else "")
        prompt = PATTERN_PROMPT.format(clue=puzzle.clue(slot), pattern=" ".join(pattern),
                                       k=self.cfg.k_reprompt, tried=tried_line,
                                       dictionary=dict_line)
        text = self.llm.generate(prompt, n=1, temperature=self.cfg.temperature,
                                 max_tokens=self.cfg.max_tokens)[0]
        return parse_pattern_candidates(text, pattern)

    # --- search ---------------------------------------------------------------
    @property
    def wild_cost(self) -> float:
        return -math.log(self.cfg.unresolved_penalty)

    def _options(self, board, slot, cands):
        return [(w, -math.log(p)) for w, p in cands[slot].items() if _fits(w, board, slot)]

    def _h(self, board, assign, cands) -> float:
        """Admissible: each unfilled slot's cheapest option (or leaving it unresolved),
        ignoring conflicts between unfilled slots. With pruning, only options that still fit
        the placed letters count (a tighter bound); without, every candidate counts."""
        total = 0.0
        for s in SLOTS:
            if s in assign:
                continue
            costs = ([c for _, c in self._options(board, s, cands)] if self.cfg.prune
                     else [-math.log(p) for p in cands[s].values()])
            total += min(costs + [self.wild_cost])
        return total

    def _pick_slot(self, board, assign, cands):
        """The slot to fill next and its fitting options, cheapest first.

        With pruning: the most constrained slot (fewest fitting candidates). Without: the
        first unfilled slot in fixed order."""
        open_slots = [s for s in SLOTS if s not in assign]
        if self.cfg.prune:
            options = {s: self._options(board, s, cands) for s in open_slots}
            slot = min(options, key=lambda s: (len(options[s]), SLOTS.index(s)))
            opts = options[slot]
        else:
            slot = open_slots[0]
            opts = self._options(board, slot, cands)
        return slot, sorted(opts, key=lambda wc: wc[1])

    def _dead_end(self, assign, slot) -> bool:
        """+ dictionary only: True if placing assign[slot] leaves an unresolved slot whose
        letters are all fixed by crossing words but spell no word-list word. Only the slots
        the move can affect are checked: the slot itself if it was left unresolved, else
        the unresolved slots crossing it."""
        if not self.cfg.dictionary:
            return False
        from .wordlist import is_word
        board = _board(assign)
        check = ([slot] if assign[slot] == UNRESOLVED
                 else [s for s in CROSSING[slot] if assign.get(s) == UNRESOLVED])
        for s in check:
            p = _pattern(board, s)
            if "_" not in p and not is_word(p):
                return True
        return False

    def _children(self, assign, slot, opts):
        """The moves for this slot, minus dead ends (see _dead_end).

        A* and UCS weigh leaving a slot unresolved against its cost, so it is always an
        option. Greedy and DFS do not weigh costs that way (greedy would always prefer it,
        since it places no letters and so never raises h), so for them it is only the
        fallback when no candidate fits. Leaving every slot unresolved places no letters
        and is never a dead end, so A* and UCS always reach a full grid."""
        ok = lambda w: not self._dead_end({**assign, slot: w}, slot)
        kids = [(w, c) for w, c in opts if ok(w)]
        if (self.cfg.strategy in ("astar", "ucs") or not kids) and ok(UNRESOLVED):
            kids.append((UNRESOLVED, self.wild_cost))
        return kids

    def _priority(self, g: float, child, cands) -> float:
        s = self.cfg.strategy
        if s == "ucs":
            return g
        h = self._h(_board(child), child, cands)
        return h if s == "greedy" else g + h

    def search(self, cands):
        """One search run. Returns (full assignment, nodes expanded).

        Every slot gets either a candidate word or UNRESOLVED. An unresolved slot places no
        letters; its cells are filled by the crossing words. If the expansion budget runs out
        (or DFS exhausts the tree), the deepest partial grid seen is returned with the rest
        UNRESOLVED, so re-prompting can still help."""
        if self.cfg.strategy == "dfs":
            return self._dfs(cands)
        tie = itertools.count()
        frontier = [(self._priority(0.0, {}, cands), next(tie), 0.0, {})]
        expanded, best = 0, ({}, 0.0)
        while frontier:
            _, _, g, assign = heapq.heappop(frontier)
            if len(assign) == 10:
                return assign, expanded
            best = _deeper(best, (assign, g))
            if expanded >= self.cfg.max_expansions:
                break
            expanded += 1
            slot, opts = self._pick_slot(_board(assign), assign, cands)
            for w, c in self._children(assign, slot, opts):
                child = {**assign, slot: w}
                gc = g + c
                heapq.heappush(frontier, (self._priority(gc, child, cands), next(tie), gc, child))
        return _fill_unresolved(best[0]), expanded

    def _dfs(self, cands):
        """Uninformed DFS (ToT-style) on the same tree: tries each slot's most confident
        fitting word first and returns the FIRST full grid it reaches, so it commits to
        early choices instead of comparing whole grids by total cost. (With a slot's
        unresolved fallback always available it never needs to backtrack; it is still a
        DFS, it just finds a leaf at the first try.)"""
        stack = [(0.0, {})]
        expanded, best = 0, ({}, 0.0)
        while stack and expanded < self.cfg.max_expansions:
            g, assign = stack.pop()
            if len(assign) == 10:
                return assign, expanded
            best = _deeper(best, (assign, g))
            expanded += 1
            slot, opts = self._pick_slot(_board(assign), assign, cands)
            for w, c in reversed(self._children(assign, slot, opts)):   # push worst first: best is tried first
                stack.append((g + c, {**assign, slot: w}))
        return _fill_unresolved(best[0]), expanded

    # --- conflicts --------------------------------------------------------------
    def _conflict_jobs(self, goal, stuck, cands, asked):
        """+ dictionary only. Re-prompts for stuck slots: unresolved slots with nothing left
        to ask (pattern and clue alone both asked, or every letter fixed by crossings).
        Their crossing words are probably wrong (seen with Qwen3-14B: GIZMO instead of GIMIX
        turned row 3 into AZOVO, and the loop stopped with 16 re-prompts unused). For each
        stuck slot, least confident crossing word first:
          - re-ask the stuck slot ignoring that crossing word's letter, if some word-list
            word fits that relaxed pattern, so it gets candidates that can beat the
            crossing word in the search;
          - re-ask the crossing word, with the letters of the other placed words, so it
            gets alternatives.
        Returns (slot, [pattern], conflict info) jobs, skipping anything asked before.

        Plain A* skips this: without the word list nothing tells which crossing word is
        wrong, and on a fake-model dev check (20 puzzles) it added confident wrong words
        that fit the board: word accuracy 90.5% -> 85.5%."""
        jobs = []
        for s in stuck:
            crossing = sorted((c for c in CROSSING[s] if goal[c] != UNRESOLVED),
                              key=lambda c: (cands[c][goal[c]], SLOTS.index(c)))
            for c in crossing:
                without_c = _board({t: w for t, w in goal.items() if t != c})
                relaxed = _pattern(without_c, s)
                if (s, relaxed) not in asked and "_" in relaxed and relaxed != "_____":
                    from .wordlist import match
                    if match(relaxed):
                        jobs.append((s, [relaxed], {"stuck": s, "ignoring": c}))
                p = _pattern(without_c, c)
                if (c, p) not in asked:
                    jobs.append((c, [p], {"stuck": s}))
        seen, out = set(), []
        for job in jobs:                        # a crossing word may cross several stuck slots
            if (job[0], job[1][0]) not in seen:
                seen.add((job[0], job[1][0]))
                out.append(job)
        return out

    @staticmethod
    def _conflict_note(goal, slot, conflict) -> str:
        if not conflict:
            return ""
        if "ignoring" in conflict:
            return f" (stuck; ignoring {conflict['ignoring']} = {goal[conflict['ignoring']]})"
        return f" (was {goal[slot]}; conflicts with stuck {conflict['stuck']})"

    # --- full solve -------------------------------------------------------------
    def solve(self, puzzle: Puzzle) -> dict:
        before = self.llm.usage.copy()
        cands = self.propose(puzzle)
        n_initial = sum(len(v) for v in cands.values())
        gold_initial = sum(a in cands[s] for s, a in zip(SLOTS, puzzle.answers))
        asked: set[tuple[str, str]] = set()
        reprompts, nodes, rounds = [], 0, 0
        while True:
            rounds += 1
            goal, expanded = self.search(cands)
            nodes += expanded
            unresolved = [s for s in SLOTS if goal[s] == UNRESOLVED]
            if not unresolved or not self.cfg.reprompt or len(reprompts) >= self.cfg.max_reprompts:
                break
            # re-prompt unresolved slots with the letters their crossing words fixed
            board = _board(goal)
            todo, stuck = [], []
            for s in unresolved:
                # If nothing fits the pattern, the crossing letters are probably wrong:
                # ask again with the clue alone ("_____"). A pattern with no blanks
                # (crossings fixed every letter) is not asked: the model would just echo it
                # back as a "word" (seen with Qwen3-8B: UANIO, DOUGN).
                p = _pattern(board, s)
                pats = [q for q in ([p, "_____"] if "_" in p and p != "_____" else ["_____"])
                        if (s, q) not in asked]
                (todo.append((s, pats, None)) if pats else stuck.append(s))
            if self.cfg.dictionary:   # see _conflict_jobs for why plain A* skips this
                todo += self._conflict_jobs(goal, stuck, cands, asked)
            todo = todo[:min(self.cfg.reprompts_per_round, self.cfg.max_reprompts - len(reprompts))]
            if not todo:
                break
            for slot, pats, conflict in todo:
                for p in pats:
                    if (slot, p) in asked or len(reprompts) >= self.cfg.max_reprompts:
                        continue
                    asked.add((slot, p))
                    tried = sorted(cands[slot], key=lambda w: -cands[slot][w])
                    dict_words = self.dictionary_words(p, tried)
                    new = self.propose_pattern(puzzle, slot, p, tried, dict_words)
                    dropped = []
                    if self.cfg.dictionary:   # see AStarConfig.nonword_factor
                        from .wordlist import is_word
                        dropped = sorted(w for w in new if not is_word(w))
                        new = {w: q for w, q in new.items() if is_word(w)}
                    fresh = {w: q for w, q in new.items() if w not in cands[slot]}
                    cands[slot].update(fresh)
                    reprompts.append({"slot": slot, "pattern": p, "new": sorted(fresh),
                                      "new_conf": {w: round(q, 2) for w, q in fresh.items()},
                                      "dict_shown": len(dict_words),
                                      "dropped_nonwords": dropped,
                                      "conflict": conflict})
                    if self.verbose:
                        shown = ", ".join(f"{w} {q:.2f}" for w, q in sorted(fresh.items(), key=lambda x: -x[1]))
                        print(f"  re-prompt {slot} {' '.join(p)}"
                              f"{self._conflict_note(goal, slot, conflict)}"
                              f"{f' [{len(dict_words)} dictionary words listed]' if dict_words else ''}"
                              f" -> {shown or 'nothing new'}"
                              f"{f' (dropped {len(dropped)} non-words)' if dropped else ''}")
                    if fresh:
                        break
            # No break when nothing new came back: the next round finds the same grid, and
            # its stuck slots then get conflict re-prompts. Each round asks only questions
            # not asked before, so the loop ends.
        assign = goal
        complete = not any(w == UNRESOLVED for w in assign.values())
        board = [c or "_" for c in _board(assign)]
        used = self.llm.usage.minus(before)
        if self.verbose:
            print(f"  {'complete grid' if complete else 'grid with unresolved slots'} after {rounds} "
                  f"search round(s), {nodes} nodes, {len(reprompts)} re-prompts")
        return {
            "method": self.name, "model": self.llm.model, "config": asdict(self.cfg),
            "idx": puzzle.idx, "board": "".join(board), "complete": complete,
            "scores": score_board(board, puzzle.solution),
            "nodes": nodes, "rounds": rounds,
            "n_candidates_initial": n_initial,
            # diagnostics: was the right answer ever available to the search?
            "gold_in_initial": gold_initial,
            "gold_in_candidates": sum(a in cands[s] for s, a in zip(SLOTS, puzzle.answers)),
            "reprompts": reprompts,
            "assignment": assign,
            "usage": used.as_dict(),
        }
