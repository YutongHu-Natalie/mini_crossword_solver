"""The 5-letter word list (data/words5.txt) and letter-pattern lookup.

Built by scripts/build_wordlist.py from GCIDE (Webster 1913), ENABLE and dwyl: general
vocabularies, never the puzzle answers. Covers ~93-94% of this dataset's answers.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from .data import DATA_DIR

WORDLIST_FILE = DATA_DIR / "words5.txt"


@lru_cache(maxsize=4)
def load_words(path: str | Path = WORDLIST_FILE) -> tuple[str, ...]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run  python scripts/build_wordlist.py")
    return tuple(w for w in path.read_text().split() if len(w) == 5)


def match(pattern: str, path: str | Path = WORDLIST_FILE) -> list[str]:
    """Words matching a pattern like "A_EN_" (_ = any letter)."""
    pattern = pattern.upper()
    return [w for w in load_words(path) if all(p in ("_", c) for p, c in zip(pattern, w))]


@lru_cache(maxsize=4)
def word_set(path: str | Path = WORDLIST_FILE) -> frozenset[str]:
    return frozenset(load_words(path))


def is_word(word: str, path: str | Path = WORDLIST_FILE) -> bool:
    return word.upper() in word_set(path)
