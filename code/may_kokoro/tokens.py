"""# MAY: M14 -- frontend v3 `Encoded` -> Kokoro-v1.0 token ids (178-row table, unchanged size).

Frontend v3 is untouched (sea-g2p for vi/en, text/cjk.py for zh/ja). This module is the ONE converter used for the
TTS list files, the aligner, PL-BERT and the SLM out-of-distribution texts (GIAI-DOAN-0 §2.3-2.4).

Rules (decided 26-27/11, see docs/TONG-KET-VA-KE-HOACH-26-11.md Part VII §4):
  * 1 v3 symbol = 1 Kokoro row. Same sound -> Kokoro's learned row (direct or misaki alias). New sound -> a free row
    (Kokoro has 63 unused rows), initialised by make_init.py as a copy (or mean) of the closest learned rows.
  * Tone = a token right AFTER the last vowel unit of the syllable (Kokoro v1.0 zh convention, lite-vi digits).
      vi: 8 new rows <T1>..<T8>.  zh: tones 1-4 reuse Kokoro's arrows -> ↗ ↓ ↘, neutral tone gets no token.
      ja: pitch accent dropped, exactly like Kokoro (user approved 27/11).
  * en stress: ˈ / ˌ re-emitted right before the stressed vowel (misaki convention, rows 156/157).
  * Sentence boundary 0 is added by the dataset (StyleTTS2 meldataset inserts 0 at both ends), not here.
"""
from __future__ import annotations

import json
import unicodedata
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
KOKORO_CONFIG = HERE / "kokoro_config.json"

# misaki aliases: v3 multi-char unit -> the single Kokoro char for the same sound
ALIAS = {"tʃ": "ʧ", "dʒ": "ʤ", "ts": "ʦ", "tɕ": "ʨ", "dʑ": "ʥ", "ʈʂ": "ꭧ", "aɪ": "I", "eɪ": "A", "oʊ": "O", "aʊ": "W",
         "ɔɪ": "Y", "əʊ": "Q", "ɹ̩": "ɨ", "ɻ̩": "ɨ", "cl": "ʔ", "-": "—", "'": '"'}
# new rows: v3 unit -> init source ("a+b" = mean of rows a and b). ɗ goes to row 79 as in StyleTTS2's own table.
INIT = {"t̪": "t", "əː": "ə", "e-": "e", "yə": "i+ə", "iɛ": "i+ɛ", "uə": "u+ə", "ə1": "ə", "e1": "e", "iɛ1": "i+ɛ",
        "aː": "a", "ɗ": "d", "n̩": "n", "ɑ̃": "ɑ+̃", "ḁ": "a", "e̥": "e", "i̥": "i", "o̥": "o", "ɯ̥": "ɯ", "iː": "i+ː",
        "uː": "u+ː", "ɑː": "ɑ+ː", "ɔː": "ɔ+ː", "ɜː": "ɜ+ː", "ɪə": "ɪ+ə", "tsʰ": "ʦ+ʰ", "tɕʰ": "ʨ+ʰ", "ʈʂʰ": "ꭧ+ʰ",
        "kʰ": "k+ʰ", "pʰ": "p+ʰ", "tʰ": "t+ʰ", "bʲ": "b+ʲ", "dʲ": "d+ʲ", "kʲ": "k+ʲ", "mʲ": "m+ʲ", "pʲ": "p+ʲ",
        "tʲ": "t+ʲ", "ɡʲ": "ɡ+ʲ", "ɾʲ": "ɾ+ʲ", "kʷ": "k+w", "ɡʷ": "ɡ+w", "ʐ": "ɻ"}
FIXED_ROW = {"ɗ": 79}
# vi tone rows: tone id (tokenizer.py) -> init source (Kokoro zh arrows)
VI_TONES = {1: "→", 2: "↘", 3: "↗", 4: "↓", 5: "↗", 6: "↘", 7: "↗", 8: "↘"}
ZH_TONE_TOKEN = {9: "→", 10: "↗", 11: "↓", 12: "↘"}          # 13 = neutral -> no token
SPECIAL_ZERO = {"<pad>", "<bos>", "<eos>"}
VOWEL_CHARS = set("aeiouyɑɐɒæɛɜəɚɪʊʌɔɨɯøœɤᵻ")
LANG_VI, LANG_EN, LANG_ZH, LANG_JA = 1, 2, 5, 6


def is_vowel_unit(u: str) -> bool:
    base = unicodedata.normalize("NFD", u)
    return base[0] in VOWEL_CHARS or "̩" in base          # ̩ = syllabic consonant (ɹ̩ ɻ̩ n̩) carries the tone


class KokoroMap:
    """v3 id -> Kokoro row; plus tone/stress rows and the init plan for every new row."""

    def __init__(self, v3_symbols: list[str], kokoro_vocab: dict[str, int], n_token: int = 178):
        self.v3 = v3_symbols
        self.kv = kokoro_vocab
        used = set(kokoro_vocab.values())
        free = [i for i in range(1, n_token) if i not in used]
        self.row: dict[int, int] = {}            # v3 id -> kokoro row (unk -> absent)
        self.init: dict[int, list[int]] = {}     # new kokoro row -> source rows to copy/average
        self.names: dict[int, str] = {}          # new kokoro row -> readable name
        self.unk_v3 = v3_symbols.index("<unk>") if "<unk>" in v3_symbols else -1

        def take(name: str, fixed: int | None = None) -> int:
            r = fixed if fixed is not None else free[0]
            assert r in free, f"row {r} for {name!r} is not free"
            free.remove(r)
            self.names[r] = name
            return r

        def src_rows(spec: str) -> list[int]:
            out = []
            for part in spec.split("+"):
                assert part in kokoro_vocab, f"init source {part!r} not in Kokoro vocab"
                out.append(kokoro_vocab[part])
            return out

        nfc = lambda x: unicodedata.normalize("NFC", x)
        alias = {nfc(k): v for k, v in ALIAS.items()}
        initm = {nfc(k): v for k, v in INIT.items()}
        fixed = {nfc(k): v for k, v in FIXED_ROW.items()}
        for i, s0 in enumerate(v3_symbols):
            s = nfc(s0)
            if s in SPECIAL_ZERO:
                self.row[i] = 0
            elif s == "<unk>":
                continue
            elif s in kokoro_vocab:
                self.row[i] = kokoro_vocab[s]
            elif s in alias:
                self.row[i] = kokoro_vocab[alias[s]]
            elif s in initm:
                r = take(s, fixed.get(s))
                self.row[i] = r
                self.init[r] = src_rows(initm[s])
            else:
                raise KeyError(f"v3 symbol {s!r} has no Kokoro mapping (add to ALIAS or INIT)")
        self.vi_tone_row: dict[int, int] = {}
        for t, src in VI_TONES.items():
            r = take(f"<T{t}>")
            self.vi_tone_row[t] = r
            self.init[r] = src_rows(src)
        self.zh_tone_row = {t: kokoro_vocab[a] for t, a in ZH_TONE_TOKEN.items()}
        self.stress_row = {1: kokoro_vocab["ˈ"], 2: kokoro_vocab["ˌ"]}
        self.free_left = free

    # ------------------------------------------------------------------------------------------------------------
    def convert(self, enc, src: list | None = None) -> list[int]:
        """Encoded -> Kokoro ids (no boundary zeros). Raises ValueError on <unk>.
        src: if a list is given, it receives the Encoded position of every output id (for word timestamps)."""
        P, T, S, L, W = enc.phone_ids, enc.tone_ids, enc.stress_ids, enc.lang_ids, enc.word_index
        n = len(P)
        # last vowel unit of each (lang, word_index) syllable group for vi / zh
        tone_after: dict[int, int] = {}
        k = 0
        while k < n:
            j = k
            while j + 1 < n and W[j + 1] == W[k] and L[j + 1] == L[k]:
                j += 1
            if L[k] in (LANG_VI, LANG_ZH):
                vow = [q for q in range(k, j + 1) if is_vowel_unit(self.v3[P[q]])]
                if L[k] == LANG_VI:
                    # a vi word_index group is one syllable (mv2/syllable.py); tone on its last vowel unit
                    if vow:
                        tone_after[vow[-1]] = self.vi_tone_row[T[vow[-1]]]
                else:
                    t = T[k]
                    if t in self.zh_tone_row:
                        q = vow[-1] if vow else j
                        tone_after[q] = self.zh_tone_row[t]
            k = j + 1
        out: list[int] = []
        for q in range(n):
            if P[q] == self.unk_v3 or P[q] not in self.row:
                raise ValueError("unknown symbol")
            n0 = len(out)
            if L[q] == LANG_EN and S[q] in self.stress_row and is_vowel_unit(self.v3[P[q]]):
                out.append(self.stress_row[S[q]])
            out.append(self.row[P[q]])
            if q in tone_after:
                out.append(tone_after[q])
            if src is not None:
                src.extend([q] * (len(out) - n0))
        return out

    def syllable_report(self, enc) -> dict:
        """Counts for the '1 vowel run per vi syllable' check: groups with 0 or >1 vowel units."""
        P, L, W = enc.phone_ids, enc.lang_ids, enc.word_index
        rep = {"vi_syl": 0, "vi_no_vowel": 0, "vi_multi_vowel": 0, "zh_syl": 0, "zh_no_vowel": 0}
        n, k = len(P), 0
        while k < n:
            j = k
            while j + 1 < n and W[j + 1] == W[k] and L[j + 1] == L[k]:
                j += 1
            nv = sum(is_vowel_unit(self.v3[P[q]]) for q in range(k, j + 1))
            if L[k] == LANG_VI:
                rep["vi_syl"] += 1
                rep["vi_no_vowel"] += nv == 0
                rep["vi_multi_vowel"] += nv > 1
            elif L[k] == LANG_ZH:
                rep["zh_syl"] += 1
                rep["zh_no_vowel"] += nv == 0
            k = j + 1
        return rep

    def decode(self, ids: list[int]) -> str:
        inv = {v: k for k, v in self.kv.items()}
        return "".join(inv.get(i, self.names.get(i, f"<{i}>")) for i in ids)

    def table(self) -> dict:
        return {"v3_to_row": {self.v3[i]: r for i, r in self.row.items()},
                "new_rows": {self.names[r]: {"row": r, "init": src} for r, src in self.init.items()},
                "free_left": self.free_left}


@lru_cache(maxsize=1)
def default_map() -> KokoroMap:
    from mirent_voice.text.encode import make_tokenizer
    tok = make_tokenizer("v3")
    kv = json.loads(KOKORO_CONFIG.read_text(encoding="utf-8"))["vocab"]
    return KokoroMap(tok.table.symbols, kv)


_VI_TONES = ("", "\u0300", "\u0301", "\u0303", "\u0309", "\u0323")
_VI_LETTERS = {__import__("unicodedata").normalize("NFC", v + t) for v in "aăâeêioôơuưy" for t in _VI_TONES} | {"đ"}
_FOLD = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "ß": "ss", "ł": "l", "Ł": "L", "œ": "oe", "Œ": "OE"})


def fold_foreign(text: str) -> str:
    """A word with a letter outside the Vietnamese alphabet is foreign: the whole word loses its diacritics
    (Chişinău -> Chisinau, Søren -> Soren). Vietnamese words stay as they are."""
    import re
    import unicodedata as ud

    def plain(m):
        w = m.group()
        if all(c.isascii() or not c.isalpha() or c.lower() in _VI_LETTERS for c in w):
            return w
        w = w.translate(_FOLD).replace("đ", "d").replace("Đ", "D")
        return "".join(x for x in ud.normalize("NFKD", w) if not ud.combining(x))
    return re.sub(r"\w+", plain, ud.normalize("NFC", text))


def drop_unknown(enc, unk: int) -> list:
    """Last resort at inference: remove phones the model has no symbol for, so one odd letter cannot stop a sentence.
    Returns the words they came from."""
    keep = [i for i, p in enumerate(enc.phone_ids) if p != unk]
    bad = sorted({enc.word_index[i] for i, p in enumerate(enc.phone_ids) if p == unk})
    for name in ("phone_ids", "tone_ids", "stress_ids", "lang_ids", "word_index"):
        v = getattr(enc, name); setattr(enc, name, [v[i] for i in keep])
    return [enc.words[b] for b in bad]


def encode_ids(text: str, lang: str) -> list[int]:
    return encode_ids_words(text, lang)[0]


def encode_ids_words(text: str, lang: str):
    """-> (ids, word_of_id, words): word_of_id[k] = index into `words` (normalized text words, punctuation included)
    for Kokoro id k; spaces after a word belong to that word."""
    from mirent_voice.text.encode import encode_text, make_tokenizer, text_reject
    tok = make_tokenizer("v3")
    enc = encode_text(text, lang, tok, "v3")
    if text_reject(enc, tok) == "unknown_symbol":   # foreign letters (ş, ø, ñ ...): fold to plain Latin and retry
        enc = encode_text(fold_foreign(text), lang, tok, "v3")
    if text_reject(enc, tok) == "unknown_symbol":
        import warnings
        warnings.warn(f"Bambu: no symbol for some sounds in {drop_unknown(enc, tok.table.id('<unk>'))}; skipped them")
    if text_reject(enc, tok):
        raise ValueError(text_reject(enc, tok))
    src: list[int] = []
    ids = default_map().convert(enc, src)
    return ids, [enc.word_index[q] for q in src], list(enc.words)
