"""Word / phrase boundaries for the prosody planner (docs/CAI-TIEN-SAU-300K.md #1).

Vietnamese is written one syllable per space, so every space token of the frontend is a pause candidate, also inside
compounds ("cáp | treo"). The segmenter marks, for each junction between two words of the frontend's word list (=
syllables for Vietnamese), whether it lies inside a lexical word, between two words, or before a phrase-opening
function word. Pure Python, deterministic, no model: weighted longest match (Segmenter) over a word list that ships as a
data file (text/data/<version>.txt, built by scripts/build_seg_lexicon.py from training text), so it runs on a phone.

Versioned like the text frontend (text/frontend.py, docs/FRONTEND-V2.md): a version names ONE word list, pinned by its
sha256; the planner learns the classes of that list, so the version travels with the model (V3Config.seg_version)
and with cache items (item["seg_version"], stamped by v3.data.load_cache), and a mismatch is an error.

    none   no segmentation: the planner has no boundary input (every checkpoint up to and including 300k)
    seg1   scripts/build_seg_lexicon.py over the laptop's Vietnamese text + viet74k + Wiktionary (65,169 words,
           inputs and thresholds in the header of text/data/seg1.txt)

Junction classes (per word: the junction AFTER it; per phone: the class of a space token, J_NONE elsewhere):
    J_NONE   not a plain junction: speech phones, punctuation, the space after punctuation, <bos> / <eos>
    J_INTRA  space between two syllables of one lexical word (never a pause in fluent speech)
    J_WORD   space between two lexical words
    J_PHRASE space before a phrase-opening function word (và, nhưng, thì, khi, ...: listed in the data file)
"""
from __future__ import annotations

import hashlib
import unicodedata
from functools import lru_cache
from pathlib import Path

SEG_NONE = "none"
SEG_V1 = "seg1"
SEG_V2 = "seg2"            # seg1 words, phrase openers from audio pause statistics (scripts/make_seg2.py)
SEG_VERSIONS = (SEG_NONE, SEG_V1, SEG_V2)
SEG_LEGACY = SEG_NONE         # what an item / checkpoint without the field was built with
DATA_DIR = Path(__file__).with_name("data")
# version -> sha256 of its data file: a released list never changes (a new list = a new version string)
SEG_SHA256 = {
    SEG_V1: "57600520bd7990ef972b8e2156b01a67f74cf6c4ea044808b2ab9625dab40bee",
    SEG_V2: "160e44402ee086a2b12cdebd3aedb2f90fcc7c4fb28651ca9e791d4975066f17",
}

J_NONE, J_INTRA, J_WORD, J_PHRASE = 0, 1, 2, 3
N_SEG = 4
LANG_PUNCT, LANG_VI = 0, 1    # tokenizer.LANG_ID


class SegMismatchError(ValueError):
    """Data and model (or two data sources) built with different segmenter versions, or a modified word list."""


def check_seg(version: str) -> str:
    if version not in SEG_VERSIONS:
        raise ValueError(f"unknown segmenter {version!r} (known: {', '.join(SEG_VERSIONS)})")
    return version


def check_seg_match(data_version: str, model_version: str, what: str = "cache") -> None:
    if data_version != model_version:
        raise SegMismatchError(f"segmenter mismatch: {what} is {data_version}, model is {model_version}. The planner "
                               f"learns the boundary classes of one word list (text/segment.py)")


def norm(word: str) -> str:
    return unicodedata.normalize("NFC", word).lower()


def parse_list(text: str):
    """Data file -> (lexical words: {syllable tuple: weight}, phrase openers: set of tuples). Lines: '# ...' comments,
    'W <weight> <syllables>' a lexical word of >= 2 syllables with an integer weight (how strongly the syllables
    bind; 'W <syllables>' = weight 1), 'P <syllables>' a phrase-opening function word."""
    words, phrase = {}, set()
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        kind, _, rest = line.partition(" ")
        t = tuple(norm(rest).split())
        if kind == "W":
            wt = 1
            if t and t[0].isdigit():
                wt, t = int(t[0]), t[1:]
            if len(t) < 2:
                raise ValueError(f"bad segmenter list line: {line!r}")
            words[t] = max(wt, words.get(t, 0))
        elif kind == "P" and t:
            phrase.add(t)
        else:
            raise ValueError(f"bad segmenter list line: {line!r}")
    return words, phrase


class Segmenter:
    """Dictionary segmentation of consecutive Vietnamese syllables into listed lexical words (>= 2 syllables, up to
    max_n), never across punctuation or a change of language: the split with the largest total weight of listed
    words (dynamic programming, O(n * max_n)), so a strong word wins an overlap ("trong | quá khứ", not "trong quá |
    khứ"). Ties: the longer word at the earlier position. Deterministic, a few microseconds per sentence."""

    def __init__(self, words, phrase, version="custom"):
        self.words = dict(words) if isinstance(words, dict) else {tuple(w): 1 for w in words}
        self.phrase, self.version = set(phrase), version
        self.max_n = max((len(w) for w in self.words), default=1)
        self.max_p = max((len(p) for p in self.phrase), default=1)

    @classmethod
    def from_file(cls, path, version, sha256=None):
        raw = Path(path).read_bytes()
        if sha256 is not None:
            got = hashlib.sha256(raw).hexdigest()
            if got != sha256:
                raise SegMismatchError(f"{path}: sha256 {got} is not the pinned {sha256} of segmenter {version}; "
                                       f"a changed word list must get a new version (text/segment.py)")
        return cls(*parse_list(raw.decode("utf-8")), version=version)

    def junctions(self, words, langs):
        """words: the frontend's word texts; langs: per word 0 punct, 1 vi, 2+ other. -> class of the junction after
        each word (len(words) ints; the last word and punctuation on either side: J_NONE)."""
        n = len(words)
        low = [norm(w) for w in words]
        out = [J_NONE] * n
        best, take = [0] * (n + 1), [1] * (n + 1)              # best total weight of words[i:], length taken at i
        for i in range(n - 1, -1, -1):
            best[i] = best[i + 1]
            if langs[i] != LANG_VI:
                continue
            for k in range(2, min(self.max_n, n - i) + 1):
                if langs[i + k - 1] != LANG_VI:
                    break
                w = self.words.get(tuple(low[i:i + k]))
                if w is not None and w + best[i + k] >= best[i]:
                    best[i], take[i] = w + best[i + k], k
        i = 0
        while i < n:
            for j in range(i, i + take[i] - 1):
                out[j] = J_INTRA                               # inside a listed word; its last junction: below
            i += take[i]
        for i in range(n - 1):
            if out[i] == J_INTRA or langs[i] == LANG_PUNCT or langs[i + 1] == LANG_PUNCT:
                continue
            out[i] = J_PHRASE if self._opens_phrase(low, langs, i + 1) else J_WORD
        return out

    def _opens_phrase(self, low, langs, s):
        for k in range(min(self.max_p, len(low) - s), 0, -1):
            if all(langs[j] != LANG_PUNCT for j in range(s, s + k)) and tuple(low[s:s + k]) in self.phrase:
                return True
        return False


@lru_cache(maxsize=4)
def get_segmenter(version: str) -> Segmenter | None:
    """The pinned segmenter of a version (None for 'none'); the data file is checked against its sha256."""
    check_seg(version)
    if version == SEG_NONE:
        return None
    return Segmenter.from_file(DATA_DIR / f"{version}.txt", version, SEG_SHA256[version])


def word_langs(lang_ids, word_index, n_words):
    """Per word language from the per-phone lang ids (tokenizer: a word's phones share one lang; punctuation 0)."""
    out = [LANG_PUNCT] * n_words
    for lg, w in zip(lang_ids, word_index):
        if 0 <= w < n_words and int(lg) > out[w]:
            out[w] = int(lg)
    return out


def phone_seg_ids(seg: Segmenter | None, words, phone_ids, lang_ids, word_index, space_id):
    """THE per-phone boundary feature (cache items, Dataset, text_batch all call this): the junction class of every
    space token, J_NONE for every other token. Works on the ids with or without <bos> / <eos> (those are not spaces).
    seg None -> all J_NONE."""
    n = len(words)
    if seg is None or n == 0:
        return [J_NONE] * len(phone_ids)
    junc = seg.junctions(words, word_langs(lang_ids, word_index, n))
    return [junc[w] if int(p) == space_id and 0 <= int(w) < n else J_NONE for p, w in zip(phone_ids, word_index)]
