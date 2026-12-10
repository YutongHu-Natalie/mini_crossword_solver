"""Tests for the A* solver, replaying the Qwen3-14B failure on dev puzzle 1.

Run: python -m pytest tests   (or, without pytest: python tests/test_astar.py)

Puzzle 1's answers are AGEND WIRER AMOVE RISEN EXERT / AWARE GIMIX EROSE NEVER DRENT.
Qwen3-14B was confident in modern words for three columns (GIZMO, ERODE, DROWN), which
turned rows 3-5 into AZOVO, RMDEW, EOERN. The scripted model below does the same, and
(like a real LLM) finds the archaic answers only when given some of their letters.
"""
import re

from crossword.astar import AStarConfig, AStarSolver, UNRESOLVED, CELLS, _board, _pattern
from crossword.data import load_puzzles, SLOTS
from crossword.llm import ScriptedLLM
from crossword.wordlist import is_word

PUZZLE = load_puzzles()[1]
FIRST_CALL = """h1. AGEND 95
h2. WIRER 90
h3. EJECT 100
h3. OUSTS 100
h4. AWAKE 85
h5. BEGIN 95
v1. AWARE 95
v2. GIZMO 95
v3. ERODE 95
v4. NEVER 95
v5. DROWN 90"""


def scripted_14b():
    gold = dict(zip(PUZZLE.clues, PUZZLE.answers))

    def fn(prompt, n):
        if not prompt.startswith("Crossword clue:"):
            return [FIRST_CALL] * n
        clue = re.search(r"Crossword clue: (.*)", prompt).group(1)
        pat = re.search(r"unknown letter: (.*)", prompt).group(1).replace(" ", "")
        g = gold[clue]
        found = pat != "_____" and all(p in ("_", c) for p, c in zip(pat, g))
        return [f"{g} 60" if found else ""] * n

    return ScriptedLLM(fn)


def nonsense_slots(assign):
    """Unresolved slots whose letters are all fixed but spell no word-list word."""
    board = _board(assign)
    return [s for s in SLOTS if assign[s] == UNRESOLVED
            and "_" not in (p := _pattern(board, s)) and not is_word(p)]


def test_plain_search_reproduces_the_failure():
    solver = AStarSolver(scripted_14b(), AStarConfig(reprompt=False))
    goal, _ = solver.search(solver.propose(PUZZLE))
    assert sorted(nonsense_slots(goal)) == ["h3", "h4", "h5"]


def test_dictionary_search_rejects_nonsense_rows():
    solver = AStarSolver(scripted_14b(), AStarConfig(dictionary=True, reprompt=False))
    goal, _ = solver.search(solver.propose(PUZZLE))
    assert nonsense_slots(goal) == []
    assert goal["h1"] == "AGEND" and goal["h2"] == "WIRER"


def test_dictionary_variant_recovers_the_rows():
    plain = AStarSolver(scripted_14b(), AStarConfig()).solve(PUZZLE)
    dict_ = AStarSolver(scripted_14b(), AStarConfig(dictionary=True)).solve(PUZZLE)
    assert dict_["scores"]["word"] > plain["scores"]["word"]
    # the rows were re-asked with some letters known, not just the clue alone
    assert any(r["slot"] in ("h3", "h4", "h5") and r["pattern"] != "_____"
               for r in dict_["reprompts"])


def test_stuck_slot_reasks_its_crossings():
    rec = AStarSolver(scripted_14b(), AStarConfig(dictionary=True)).solve(PUZZLE)
    crossing = [r for r in rec["reprompts"] if r["conflict"] and "ignoring" not in r["conflict"]]
    relaxed = [r for r in rec["reprompts"] if r["conflict"] and "ignoring" in r["conflict"]]
    assert crossing and relaxed, "stuck rows should re-ask their crossings and be re-asked relaxed"
    for r in crossing:
        assert r["slot"][0] != r["conflict"]["stuck"][0]
    # AMOVE came from row 3 asked without GIZMO's Z
    assert any(r["slot"] == "h3" and "AMOVE" in r["new"] for r in relaxed)


def test_plain_astar_has_no_conflict_reprompts():
    rec = AStarSolver(scripted_14b(), AStarConfig()).solve(PUZZLE)
    assert not any(r["conflict"] for r in rec["reprompts"])


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
