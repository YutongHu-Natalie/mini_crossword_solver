"""Build data/words5.txt: every 5-letter word from three free English word lists.

Used by the "+ dictionary" variant of our solver (AStarConfig.dictionary): when a slot's
letter pattern matches few enough words, the re-prompt shows the LLM those words, so the
LLM only has to judge which fits the clue (it is bad at fitting letters, good at clues).

Sources (combined coverage of puzzle answers: 94.4% dev, 93.0% test):
  GCIDE 0.53   GNU Collaborative International Dictionary of English, based on Webster's
               1913: the archaic words this dataset is full of. GPL-3.0.
               https://ftp.gnu.org/gnu/gcide/
  ENABLE       word-game list, public domain.
               https://raw.githubusercontent.com/dolph/dictionary/master/enable1.txt
  dwyl         english-words (~370k words, from infochimps), public domain (Unlicense).
               https://github.com/dwyl/english-words

These are general vocabularies, not clue/answer lists. NEVER add the puzzle answers to the
word list: that would leak the answers into the method.

Usage (from the repo root):  python scripts/build_wordlist.py
"""
from __future__ import annotations

import io
import json
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "words5.txt"

ENABLE_URL = "https://raw.githubusercontent.com/dolph/dictionary/master/enable1.txt"
DWYL_URL = "https://raw.githubusercontent.com/dwyl/english-words/master/words_alpha.txt"
GCIDE_URL = "https://ftp.gnu.org/gnu/gcide/gcide-0.53.tar.gz"


def fetch(url: str) -> bytes:
    print("downloading", url, flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "wordlist-builder"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def five(words) -> set[str]:
    return {w.upper() for w in words if len(w) == 5 and w.isascii() and w.isalpha()}


def from_lines(data: bytes) -> set[str]:
    return five(line.strip() for line in data.decode("utf-8", "ignore").splitlines())


def from_gcide(data: bytes) -> set[str]:
    """Headwords (<hw>) and entry names (<ent>) from the GCIDE CIDE.A ... CIDE.Z files."""
    out: set[str] = set()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for m in tar.getmembers():
            if not re.search(r"/CIDE\.[A-Z]$", m.name):
                continue
            text = tar.extractfile(m).read().decode("latin-1")
            out |= five(re.sub(r"[^A-Za-z]", "", w) for w in re.findall(r"<ent>([^<]+)</ent>", text))
            out |= five(re.sub(r"[\"*`'-]", "", w) for w in re.findall(r"<hw>([^<]+)</hw>", text))
    return out


def coverage(words: set[str]) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from crossword import get_split
    for split in ("dev", "test"):
        ans = [a for p in get_split(split) for a in p.answers]
        print(f"  {split}: {100 * sum(a in words for a in ans) / len(ans):.1f}% of answers in the list")


def main():
    lists = {
        "GCIDE": from_gcide(fetch(GCIDE_URL)),
        "ENABLE": from_lines(fetch(ENABLE_URL)),
        "dwyl": from_lines(fetch(DWYL_URL)),
    }
    words = set().union(*lists.values())
    for name, w in lists.items():
        print(f"  {name}: {len(w):,} five-letter words")
    OUT.write_text("\n".join(sorted(words)) + "\n")
    print(f"wrote {len(words):,} words to {OUT.relative_to(ROOT)}")
    coverage(words)


if __name__ == "__main__":
    main()
