"""Pauses inside a Vietnamese phrase. No torch here.

The duration predictor sometimes stretches the last sound of a word into a silence of 125 to 400 ms where the text has no
punctuation: "xoay tròn | giữa dòng nước". The space after the word stays short, so the word's last token is what has to be
limited. A pause before a word that starts a new clause ("và", "rồi", "để", ...) sounds right and is left alone."""
from functools import lru_cache

from audio_tools import PAUSES

SPACE_ID = 16                                             # " " in Kokoro's vocabulary
LIMIT = 3                                                 # frames of 25 ms; 90% of last sounds are not longer
CLAUSE_WORDS = "và rồi nhưng để mà vì nên thì hoặc nếu khi còn do bởi"


@lru_cache(maxsize=1)
def _tables():
    """-> (token ids of each clause word, Vietnamese tone tokens)"""
    from may_kokoro.tokens import default_map, encode_ids
    words, w = set(), []
    for t in [*encode_ids(CLAUSE_WORDS, "vi"), SPACE_ID]:
        if t in PAUSES:
            if w: words.add(tuple(w))
            w = []
        else: w.append(t)
    return words, frozenset(default_map().vi_tone_row.values())


def last_sounds(ids):
    """Positions in `ids` of the last sound of every Vietnamese word that should run on into the next word."""
    clause, tones = _tables(); out, start = [], 0         # start: first token of the current word
    for k, t in enumerate(ids):
        if t not in PAUSES: continue
        word, start = ids[start:k], k + 1
        if t != SPACE_ID or not word or k + 1 == len(ids) or ids[k + 1] in PAUSES or not tones.intersection(word): continue
        end = next((j for j in range(k + 1, len(ids)) if ids[j] in PAUSES), len(ids))
        if tuple(ids[k + 1:end]) not in clause: out.append(k - 1)
    return out
