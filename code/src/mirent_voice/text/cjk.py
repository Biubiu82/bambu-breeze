"""Frontend v3, Chinese and Japanese. Vietnamese and English are NOT here:
under v3 they keep the v2 path byte for byte (language.analyze + IpaTokenizer.encode).

One slot = one syllable (mv2/syllable.py splits a syllable wherever word_index changes), so every Chinese character /
Japanese mora gets its own word_index; a space token marks only a word (zh, jieba) or accent-phrase (ja) boundary,
punctuation as in Vietnamese. Phones come from the shared append-only table symbols_v3.json (= symbols_v1.json + new
symbols at the end, ids of the first 93 unchanged).

Tone slots (n_tones = 16, Vietnamese uses 1-8): zh tone 1-4 -> 9-12, neutral 5 -> 13; ja pitch High 14, Low 15.
Every phone of a syllable / mora carries its tone, like Vietnamese.

zh readings: the exact jieba-posseg + pypinyin + PaddleSpeech tone-sandhi + erhua rules Kokoro v1.1-zh read its text
with (vendored misaki 0.9.4, text/zh_vendor), so labels match the audio. ja readings and accent: pyopenjtalk full
context labels (what misaki-ja / Kokoro use), Tokyo-type H/L from accent type and mora position.
"""
from __future__ import annotations

import re
import threading
from functools import lru_cache
from pathlib import Path

from .tokenizer import Encoded, SymbolTable

SYMBOLS_V3_PATH = Path(__file__).with_name("symbols_v3.json")
LANG_ZH, LANG_JA = 5, 6
TONE_ZH0, TONE_JA_H, TONE_JA_L = 8, 14, 15            # zh tone t -> 8 + t
PUNCT = {"，": ",", "、": ",", "。": ".", "．": ".", "！": "!", "？": "?", "；": ";", "：": ":", "…": "…", "—": "—",
         "（": "(", "）": ")", "“": "\"", "”": "\"", "「": "\"", "」": "\"", "『": "\"", "』": "\"", "《": "\"", "》": "\"",
         ",": ",", ".": ".", "!": "!", "?": "?", ";": ";", ":": ":", "-": "-", "(": "(", ")": ")", "\"": "\""}

# ---- Chinese: pinyin initials / finals (pypinyin strict style, as PaddleSpeech) -> IPA units -----------------------
ZH_INITIAL = {"b": ["p"], "p": ["pʰ"], "m": ["m"], "f": ["f"], "d": ["t"], "t": ["tʰ"], "n": ["n"], "l": ["l"],
              "g": ["k"], "k": ["kʰ"], "h": ["x"], "j": ["tɕ"], "q": ["tɕʰ"], "x": ["ɕ"], "zh": ["ʈʂ"], "ch": ["ʈʂʰ"],
              "sh": ["ʂ"], "r": ["ʐ"], "z": ["ts"], "c": ["tsʰ"], "s": ["s"], "": []}
ZH_FINAL = {"a": ["a"], "o": ["o"], "e": ["ɤ"], "ie": ["j", "e"], "ai": ["aɪ"], "ei": ["eɪ"], "ao": ["aʊ"],
            "ou": ["oʊ"], "an": ["a", "n"], "en": ["ə", "n"], "ang": ["a", "ŋ"], "eng": ["ə", "ŋ"], "er": ["ɚ"],
            "i": ["i"], "u": ["u"], "v": ["y"], "ii": ["ɹ̩"], "iii": ["ɻ̩"], "ve": ["ɥ", "e"], "ia": ["j", "a"],
            "ian": ["j", "ɛ", "n"], "iang": ["j", "a", "ŋ"], "iao": ["j", "aʊ"], "in": ["i", "n"], "ing": ["i", "ŋ"],
            "iong": ["j", "ʊ", "ŋ"], "iou": ["j", "oʊ"], "ong": ["ʊ", "ŋ"], "ua": ["w", "a"], "uai": ["w", "aɪ"],
            "uan": ["w", "a", "n"], "uang": ["w", "a", "ŋ"], "uei": ["w", "eɪ"], "uen": ["w", "ə", "n"],
            "ueng": ["w", "ə", "ŋ"], "uo": ["w", "o"], "van": ["ɥ", "ɛ", "n"], "vn": ["y", "n"], "n": ["n̩"],
            "ng": ["ŋ"], "m": ["m"], "io": ["j", "o"]}
ERHUA = "ɻ"
_FINAL_RE = re.compile(r"^([a-z]+?)(R?)([1-5])$")

# ---- Japanese: pyopenjtalk phonemes -> IPA units ---------------------------------------------------------------------
JA_PHONE = {"a": "a", "i": "i", "u": "ɯ", "e": "e", "o": "o", "A": "ḁ", "I": "i̥", "U": "ɯ̥", "E": "e̥", "O": "o̥",
            "N": "ɴ", "cl": "cl", "k": "k", "g": "ɡ", "s": "s", "sh": "ɕ", "z": "z", "j": "dʑ", "t": "t", "ch": "tɕ",
            "ts": "ts", "d": "d", "n": "n", "h": "h", "f": "ɸ", "b": "b", "p": "p", "m": "m", "y": "j", "r": "ɾ",
            "w": "w", "v": "v", "ky": "kʲ", "gy": "ɡʲ", "ny": "ɲ", "hy": "ç", "by": "bʲ", "my": "mʲ", "py": "pʲ",
            "ry": "ɾʲ", "dy": "dʲ", "ty": "tʲ", "kw": "kʷ", "gw": "ɡʷ"}

NEW_SYMBOLS = sorted({u for v in ZH_INITIAL.values() for u in v} | {u for v in ZH_FINAL.values() for u in v}
                     | {ERHUA} | set(JA_PHONE.values()))


def symbols_v3() -> list[str]:
    """symbols_v1 + every new zh/ja unit appended in a fixed (sorted) order. Pure function of the two tables above."""
    base = SymbolTable().symbols
    return base + [s for s in NEW_SYMBOLS if s not in set(base)]


def v3_table() -> SymbolTable:
    if not SYMBOLS_V3_PATH.exists():
        raise FileNotFoundError(f"{SYMBOLS_V3_PATH} missing: run python -m mirent_voice.text.cjk --write-symbols")
    t = SymbolTable(SYMBOLS_V3_PATH)
    assert t.symbols[:93] == SymbolTable().symbols[:93], "symbols_v3 must start with symbols_v1"
    return t


class _Builder:
    """Collects tokens; raises on an unknown symbol (never grows the table: workers must agree on ids)."""

    def __init__(self, table: SymbolTable):
        self.t, self.enc = table, Encoded()

    def _push(self, sym, tone, lang, widx):
        if sym not in self.t.index:
            raise KeyError(f"symbol {sym!r} not in symbols_v3")
        e = self.enc
        e.phone_ids.append(self.t.index[sym]); e.tone_ids.append(tone); e.stress_ids.append(0)
        e.lang_ids.append(lang); e.word_index.append(widx)

    def syllable(self, text, units, tone, lang):
        widx = len(self.enc.words); self.enc.words.append(text)
        for u in units:
            self._push(u, tone, lang, widx)

    def space(self):
        if self.enc.phone_ids and self.enc.phone_ids[-1] != self.t.index[" "]:
            self._push(" ", 0, 0, max(len(self.enc.words) - 1, 0))

    def punct(self, p):
        if self.enc.phone_ids and self.enc.phone_ids[-1] == self.t.index[" "]:
            for name in ("phone_ids", "tone_ids", "stress_ids", "lang_ids", "word_index"):
                getattr(self.enc, name).pop()
        widx = len(self.enc.words); self.enc.words.append(p)
        self._push(p, 0, 0, widx); self._push(" ", 0, 0, widx)

    def done(self) -> Encoded:
        e = self.enc
        while e.phone_ids and e.phone_ids[-1] == self.t.index[" "]:
            for name in ("phone_ids", "tone_ids", "stress_ids", "lang_ids", "word_index"):
                getattr(e, name).pop()
        return e


_ZH_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _zh_load():
    import jieba.posseg as psg
    from .zh_vendor.zh_frontend import ZHFrontend
    fe = ZHFrontend(); psg.lcut("你好")      # loads the jieba tables too
    return fe


def _zh():
    with _ZH_LOCK:                           # two first readings at once would load the dictionaries over each other
        return _zh_load()


def zh_syllables(text: str):
    """-> list of words; word = list of (char, initial, final, R, tone) or a punctuation string."""
    import cn2an
    import jieba.posseg as psg
    fe = _zh()
    text = cn2an.transform(text, "an2cn")
    out = []
    seg = fe.tone_modifier.pre_merge_for_modify(psg.lcut(text))
    for word, pos in seg:
        if all(c in PUNCT or c.isspace() for c in word):
            out += [PUNCT[c] for c in word if c in PUNCT]
            continue
        if not all("\u4e00" <= c <= "\u9fff" for c in word):
            raise ValueError(f"non-Chinese token {word!r}")
        ini, fin = fe._get_initials_finals(word)
        fin = fe.tone_modifier.modified_tone(word, pos, fin)
        ini, fin = fe._merge_erhua(ini, fin, word, pos)
        chars = [c for c in word]
        if len(fin) == len(chars) - 1 and chars[-1] == "儿":          # erhua merged into the previous syllable
            chars = chars[:-2] + [chars[-2] + chars[-1]]
        if len(fin) != len(chars):
            raise ValueError(f"syllable count {word!r} {fin}")
        syl = []
        for ch, c, v in zip(chars, ini, fin):
            m = _FINAL_RE.match(v)
            if not m or m.group(1) not in ZH_FINAL or c not in ZH_INITIAL:
                raise ValueError(f"unknown pinyin {c!r}+{v!r} in {word!r}")
            syl.append((ch, c, m.group(1), bool(m.group(2)), int(m.group(3))))
        out.append(syl)
    return out


def encode_zh(text: str, table: SymbolTable) -> Encoded:
    b = _Builder(table)
    for w in zh_syllables(text):
        if isinstance(w, str):
            b.punct(w); continue
        for ch, c, v, r, tone in w:
            b.syllable(ch, ZH_INITIAL[c] + ZH_FINAL[v] + ([ERHUA] if r else []), TONE_ZH0 + tone, LANG_ZH)
        b.space()
    return b.done()


_LAB = re.compile(r"^[^\^]*\^[^-]*-([^+]+)\+.*?/A:([0-9\-]+)\+(\d+)\+(\d+)/.*?/F:(\d+)_(\d+)#[^@]*@(\d+)_(\d+)\|.*?/I:[^@]*@(\d+)\+")


def ja_morae(text: str):
    """-> list of accent phrases; phrase = list of (mora_phones[list], high[bool]) or a punctuation string.
    Labels: p3 phoneme, a2 mora position in the accent phrase (1-based), f1 morae in the phrase, f2 accent type,
    f5 phrase position in the breath group, i? breath group position. H/L (Tokyo): type 0 -> L H H ...; type 1 ->
    H L L ...; type n -> L H .. H(n) L ..; the first mora is H when type is 1 only."""
    import pyopenjtalk
    labs = pyopenjtalk.extract_fullcontext(text)
    out, cur, key, mora = [], None, None, None
    puncts = [PUNCT[c] for c in text if c in PUNCT and PUNCT[c] in ",.!?…"]
    pi = 0
    for lab in labs:
        ph = lab.split("-")[1].split("+")[0]
        if ph == "sil":
            continue
        if ph == "pau":
            if cur:
                out.append(cur); cur, key = None, None
            p = puncts[pi] if pi < len(puncts) else ","
            pi += 1
            out.append(p if p != "." else ",")
            continue
        m = _LAB.match(lab)
        if not m:
            raise ValueError(f"label parse {lab[:120]}")
        a2, f2, f5, bg = int(m.group(3)), int(m.group(6)), int(m.group(7)), int(m.group(9))
        if ph not in JA_PHONE:
            raise ValueError(f"unknown ja phone {ph!r}")
        phrase_key = (bg, f5)
        if cur is None or phrase_key != key:
            if cur:
                out.append(cur)
            cur, key, mora = [], phrase_key, None
        high = (f2 == 0 and a2 > 1) or (f2 == 1 and a2 == 1) or (f2 > 1 and 1 < a2 <= f2)
        if mora is None or mora != a2:
            cur.append(([], high)); mora = a2
        cur[-1][0].append(JA_PHONE[ph])
    if cur:
        out.append(cur)
    tail = [PUNCT[c] for c in text.rstrip()[-1:] if c in PUNCT]
    if tail:
        out.append(tail[0])
    return out


def encode_ja(text: str, table: SymbolTable) -> Encoded:
    b = _Builder(table)
    for ph in ja_morae(text):
        if isinstance(ph, str):
            b.punct(ph); continue
        for units, high in ph:
            b.syllable("".join(units), units, TONE_JA_H if high else TONE_JA_L, LANG_JA)
        b.space()
    return b.done()


def encode_cjk(text: str, lang: str, table: SymbolTable) -> Encoded:
    if lang == "zh":
        return encode_zh(text, table)
    if lang == "ja":
        return encode_ja(text, table)
    raise ValueError(f"cjk frontend has no language {lang!r}")


if __name__ == "__main__":
    import json
    import sys
    if "--write-symbols" in sys.argv:
        syms = symbols_v3()
        SYMBOLS_V3_PATH.write_text(json.dumps({"version": 3, "capacity": 512, "symbols": syms}, ensure_ascii=False, indent=0),
                                   encoding="utf-8")
        print(len(syms), "symbols ->", SYMBOLS_V3_PATH)
