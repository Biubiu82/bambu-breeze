"""Block B — IPA tokenizer.

Turns the words of block A into parallel id sequences:

    phone_ids[T]   symbol id from the shared, append-only table symbols_v1.json
    tone_ids[T]    0 none, 1 ngang, 2 huyền, 3 sắc, 4 hỏi, 5 ngã, 6 nặng,
                   7 sắc on a checked syllable (-p -t -c -k), 8 nặng on a checked syllable
    stress_ids[T]  0 none, 1 primary (ˈ), 2 secondary (ˌ)
    lang_ids[T]    0 punct/space, 1 vi, 2 en
    word_index[T]  index into the word list (what the context encoder reads)

Tone is an attribute of every phone of its syllable, never a token of its own
(a duration model would have to spend frames on a soundless token). sea-g2p
writes tones as digits after the nucleus, except sắc, which it writes as "ɜ";
"ɜ" followed by "ː" is the English vowel, and in English words a bare "ɜ" is
also the vowel.
"""
from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .language import Word

SYMBOLS_PATH = Path(__file__).with_name("symbols_v1.json")
CAPACITY = 512
SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>", " "]
PUNCTUATION = [",", ".", "!", "?", ";", ":", "…", "—", "-", "(", ")", "\"", "'"]
_PUNCT_MAP = {"–": "—", "“": "\"", "”": "\"", "‘": "'", "’": "'"}

# Multi-character units, matched longest first. Single characters (with their
# combining marks and length marks attached) are units on their own.
MULTI = sorted([
    "tʃ", "dʒ", "t̪", "e-", "iɛ", "uə", "yə", "ɨə",
    "eɪ", "aɪ", "aʊ", "oʊ", "ɔɪ", "əʊ", "eə", "ɪə", "ʊə",
], key=len, reverse=True)

TONE_DIGITS = {"2": 2, "4": 4, "5": 5, "6": 6}
SAC = 3
STOP_CODAS = {"p", "t", "t̪", "c", "k"}
VOWEL_CHARS = set("aeiouyɑɐɒæɛɜəɚɪʊʌɔɨɯøœɤᵻ")


def _is_vowel(unit: str) -> bool:
    return unit[0] in VOWEL_CHARS


class SymbolTable:
    """Append-only: new symbols go at the end, existing ids never change."""

    def __init__(self, path: Path = SYMBOLS_PATH):
        self.path = path
        if path.exists():
            self.symbols = json.loads(path.read_text(encoding="utf-8"))["symbols"]
        else:
            self.symbols = SPECIALS + PUNCTUATION
        self.index = {s: i for i, s in enumerate(self.symbols)}
        self.unknown: dict[str, int] = {}

    def __len__(self):
        return len(self.symbols)

    def id(self, sym: str, grow: bool = False) -> int:
        if sym in self.index:
            return self.index[sym]
        if grow:
            if len(self.symbols) >= CAPACITY:
                raise RuntimeError("symbol table full")
            self.index[sym] = len(self.symbols)
            self.symbols.append(sym)
            return self.index[sym]
        self.unknown[sym] = self.unknown.get(sym, 0) + 1
        return self.index["<unk>"]

    def save(self):
        self.path.write_text(json.dumps({"version": 1, "capacity": CAPACITY, "symbols": self.symbols},
                                        ensure_ascii=False, indent=0), encoding="utf-8")


def split_units(syllable: str) -> list[str]:
    """Split one phonemized syllable into units, keeping stress/tone marks as separate items."""
    out: list[str] = []
    i = 0
    s = unicodedata.normalize("NFC", syllable)
    while i < len(s):
        ch = s[i]
        if ch in "ˈˌ" or ch in TONE_DIGITS:
            out.append(ch)
            i += 1
            continue
        for m in MULTI:
            if s.startswith(m, i):
                unit, i = m, i + len(m)
                break
        else:
            unit, i = ch, i + 1
        # "ː" length, combining marks, and sea-g2p's "1" (short vowel, as in â = ə1)
        while i < len(s) and (unicodedata.category(s[i]) == "Mn" or s[i] in "ː1"):
            unit += s[i]
            i += 1
        out.append(unit)
    return out


@dataclass
class Encoded:
    phone_ids: list[int] = field(default_factory=list)
    tone_ids: list[int] = field(default_factory=list)
    stress_ids: list[int] = field(default_factory=list)
    lang_ids: list[int] = field(default_factory=list)
    word_index: list[int] = field(default_factory=list)
    words: list[str] = field(default_factory=list)

    def __len__(self):
        return len(self.phone_ids)


LANG_ID = {"punct": 0, "vi": 1, "en": 2, "th": 3, "id": 4}  # append-only, like the symbol table


class IpaTokenizer:
    def __init__(self, table: SymbolTable | None = None, grow: bool = False):
        self.table = table or SymbolTable()
        self.grow = grow

    def _push(self, enc: Encoded, sym: str, tone: int, stress: int, lang: int, widx: int):
        enc.phone_ids.append(self.table.id(sym, self.grow))
        enc.tone_ids.append(tone)
        enc.stress_ids.append(stress)
        enc.lang_ids.append(lang)
        enc.word_index.append(widx)

    def _syllable(self, enc: Encoded, syl: str, lang: str, widx: int):
        units = split_units(syl)
        phones, stress_of, tone = [], [], 0
        pending_stress = 0
        for k, u in enumerate(units):
            if u == "ˈ":
                pending_stress = 1
            elif u == "ˌ":
                pending_stress = 2
            elif u in TONE_DIGITS and lang == "vi":
                tone = TONE_DIGITS[u]
            elif u == "ɜ" and lang == "vi":
                tone = SAC
            elif u in TONE_DIGITS:
                continue
            else:
                stress = 0
                if pending_stress and _is_vowel(u):
                    stress, pending_stress = pending_stress, 0
                phones.append(u)
                stress_of.append(stress)
        if lang == "vi":
            tone = tone or 1
            if phones and phones[-1] in STOP_CODAS:
                tone = {SAC: 7, 6: 8}.get(tone, tone)
            # a Vietnamese syllable carries its word stress on every phone
            word_stress = max(stress_of) if stress_of else 0
            stress_of = [word_stress] * len(phones)
        for p, st in zip(phones, stress_of):
            self._push(enc, p, tone if lang == "vi" else 0, st, LANG_ID[lang], widx)

    def encode(self, words: list[Word]) -> Encoded:
        enc = Encoded(words=[w.text for w in words])
        for widx, w in enumerate(words):
            if w.lang == "punct":
                if enc.phone_ids and enc.phone_ids[-1] == self.table.id(" "):
                    for name in ("phone_ids", "tone_ids", "stress_ids", "lang_ids", "word_index"):
                        getattr(enc, name).pop()
                self._push(enc, _PUNCT_MAP.get(w.text, w.text), 0, 0, 0, widx)
                self._push(enc, " ", 0, 0, 0, widx)
                continue
            for syl in w.phonemes.split():
                self._syllable(enc, syl, w.lang, widx)
            self._push(enc, " ", 0, 0, 0, widx)
        while enc.phone_ids and enc.phone_ids[-1] == self.table.id(" "):
            for name in ("phone_ids", "tone_ids", "stress_ids", "lang_ids", "word_index"):
                getattr(enc, name).pop()
        return enc

    def decode(self, ids: list[int]) -> str:
        return "".join(self.table.symbols[i] for i in ids)
