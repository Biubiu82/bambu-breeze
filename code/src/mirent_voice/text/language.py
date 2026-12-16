"""Block A — language module: normalize text, split into words, phonemize each word.

Versioned (text/frontend.py, docs/FRONTEND-V2.md): analyze(text, lang, frontend) — v1 is the frozen original,
v2 the sentence-level language decision for Vietnamese utterances.

Both Vietnamese and English go through sea-g2p (Vietnamese with English
code-switching), so the two languages share one IPA inventory. English text is
normalized with num2words first because sea-g2p's normalizer reads numbers in
Vietnamese.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from .frontend import FRONTEND_V1, FRONTEND_V2, FRONTEND_V3, check_frontend
from .vi_syllable import valid_syllable

PUNCT = set(",.!?;:…—–-()\"'“”‘’")
_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*|[,.!?;:…—–()\"“”‘’-]", re.UNICODE)

_VI_ONSETS = "ngh|ng|nh|ch|tr|th|ph|kh|gh|gi|qu|[bcdghklmnpqrstvx]"
_VI_ASCII_SYLLABLE = re.compile(
    rf"^(?:{_VI_ONSETS})?(?:[aeiouy]{{1,3}})(?:ng|nh|ch|[cmnpt]|[iyuo])?$"
)
_VI_DIACRITICS = re.compile(r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.I)


# Loanwords / proper nouns that sea-g2p would phonemize with its English engine ("Fansipan" -> "fan xe băng") although
# Vietnamese readers say them with Vietnamese syllables. Respelled BEFORE normalization into plain Vietnamese words
# (spaces, not hyphens: "-" is a punctuation token and would insert a pause). Keys are lower case; the first letter
# of the original is kept capitalized. Add entries here when a listening round finds a mis-read name.
PRONUNCIATION_OVERRIDES = {
    "fansipan": "Phan Xi Păng",
    "fanxipan": "Phan Xi Păng",
    "phanxipan": "Phan Xi Păng",
    "phan-xi-păng": "Phan Xi Păng",
}
_OVERRIDE_RE = re.compile(r"(?<![\w])(" + "|".join(re.escape(k) for k in sorted(PRONUNCIATION_OVERRIDES, key=len, reverse=True)) + r")(?![\w])", re.I)


def apply_overrides(text: str) -> str:
    def sub(m):
        out = PRONUNCIATION_OVERRIDES[m.group(1).lower()]
        return out if m.group(1)[:1].isupper() else out.lower()
    return _OVERRIDE_RE.sub(sub, text)


@dataclass
class Word:
    text: str          # normalized orthographic form, what the context encoder reads
    phonemes: str      # IPA from sea-g2p ("" for punctuation)
    lang: str          # "vi" | "en" | "punct"


@lru_cache(maxsize=1)
def _g2p():
    from sea_g2p import G2P
    return G2P("vi")


@lru_cache(maxsize=1)
def _vi_normalizer():
    from sea_g2p import Normalizer
    return Normalizer(lang="vi")


def _normalize_en(text: str) -> str:
    from num2words import num2words

    def ordinal(m):
        return num2words(int(m.group(1)), to="ordinal")

    def number(m):
        s = m.group(0).replace(",", "")
        try:
            return num2words(float(s) if "." in s else int(s))
        except ValueError:
            return s

    text = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", ordinal, text)
    text = re.sub(r"\d+(?:,\d{3})*(?:\.\d+)?", number, text)
    text = text.replace("&", " and ").replace("%", " percent")
    return re.sub(r"\s+", " ", text).strip()


def normalize(text: str, lang: str) -> str:
    if lang == "vi":
        from .vi_rules import pre_rules_vi
        return _vi_normalizer().normalize(apply_overrides(pre_rules_vi(text)))
    if lang == "en":
        return _normalize_en(text)
    raise ValueError(f"unsupported language {lang!r}")


# Units sea-g2p only emits from its English engine.
_EN_ONLY = ("aɪ", "aʊ", "oʊ", "eɪ", "ɔɪ", "ɚ", "ᵻ", "ɾ", "æ", "ʌ", "θ", "ð", "ʒ", "dʒ",
            "ɪ", "ʊ", "ɑː", "ɔː", "iː", "uː", "ɜː", "ɐ", "ɡ")


def word_language(word: str, utterance_lang: str, phonemes: str = "") -> str:
    if word in PUNCT:
        return "punct"
    if utterance_lang == "en":
        return "en"
    low = word.lower()
    if _VI_DIACRITICS.search(low):
        return "vi"
    if any(u in phonemes for u in _EN_ONLY):
        return "en"
    return "vi" if _VI_ASCII_SYLLABLE.match(low) else "en"


def analyze(text: str, lang: str, frontend: str = FRONTEND_V1) -> list[Word]:
    """Normalize, split into words, phonemize each word (batched).

    frontend (text/frontend.py): the version the consumer was built with. v1 (default: what every existing cache
    and checkpoint uses) is frozen bit-for-bit; v2 changes Vietnamese utterances only (_analyze_vi_v2). Callers that
    feed a model pass the model's / cache's version explicitly."""
    check_frontend(frontend)
    if frontend == FRONTEND_V3:
        if lang not in ("vi", "en"):
            raise ValueError(f"frontend v3 {lang!r} goes through text.cjk.encode_cjk, not analyze")
        frontend = FRONTEND_V2                       # v3 = v2 for vi/en, byte for byte
    if frontend == FRONTEND_V2 and lang == "vi":
        return _analyze_vi_v2(text)
    return _analyze_v1(text, lang)


def _analyze_v1(text: str, lang: str) -> list[Word]:
    """Frontend v1, unchanged since the first cache: every word phonemized on its own, so sea-g2p's English
    engine wins on diacritic-less words it knows ("bay" -> bˈeɪ, "sang" -> sˈæŋ), and the normalizer's acronym
    markup "<en>c e o</en>" becomes two spoken words "en"."""
    norm = normalize(text, lang)
    tokens = _WORD_RE.findall(norm)
    to_phonemize = [t for t in tokens if t not in PUNCT]
    phones = iter(_g2p().convert(to_phonemize) if to_phonemize else [])
    words = []
    for t in tokens:
        if t in PUNCT:
            words.append(Word(t, "", "punct"))
        else:
            ph = next(phones).strip()
            words.append(Word(t, ph, word_language(t, lang, ph)))
    return words


# --- frontend v2 (docs/FRONTEND-V2.md) -------------------------------------------------------------------------------
_EN_TAG = re.compile(r"(</?en>)")
# Valid Vietnamese syllables that, inside Vietnamese text, are mostly English (counts over the 60k VieNeu sentences
# in the doc): they stay English when a neighbouring word is English ("The Beatles", "Mohammed bin Salman",
# "My Left Foot", "back to the", "PayPal"), and are Vietnamese otherwise ("vải the", "con búp bê là My", "to lớn").
# Single letters follow the same rule ("i phone", "vitamin e", "Wilhelm I" stay English; "y tế", "khối u" do not).
# Loanwords such as internet, acid, wifi, email, online need no entry: they are not valid syllables.
EN_GUARDED = frozenset({"the", "by", "buy", "my", "sun", "bin", "to", "pay"})
_VI_ANCHOR = "ở"                 # a word sea-g2p only reads as Vietnamese: it puts the engine in Vietnamese mode
_TONE_MARKS = re.compile(r"[2456]|ɜ(?!ː)")


def _tokens_marked(norm: str) -> list[tuple[str, bool]]:
    """Tokens of the normalized text with an 'inside <en>...</en>' flag; the tags themselves are markup, not words."""
    out, inside = [], False
    for part in _EN_TAG.split(norm):
        if part in ("<en>", "</en>"):
            inside = part == "<en>"
            continue
        out += [(t, inside) for t in _WORD_RE.findall(part)]
    return out


@lru_cache(maxsize=8192)
def vi_reading(token: str) -> str | None:
    """Vietnamese phonemes of a diacritic-less valid syllable, from sea-g2p's Vietnamese engine (the reading it
    gives the word inside a Vietnamese sentence). No diacritic and no stop coda = tone ngang, so any tone mark
    sea-g2p guesses ("pa" -> pà, "toe" -> toé) is dropped. Onset p- (loan onset: "pin", "pô") has no Vietnamese
    entry in sea-g2p, so it is read as the b- syllable with the onset swapped (bˈin -> pˈin). None if the engine
    still answers with English units ("pay" -> pˈeɪ, "veo" -> vˈiːəʊ): the word then keeps its v1 reading."""
    if token.startswith("p") and not token.startswith("ph"):
        ph = vi_reading("b" + token[1:])
        return "p" + ph[1:] if ph and ph.startswith("b") else None
    g = _g2p()
    out = g.convert(f"{_VI_ANCHOR} {token}").split()
    if len(out) != 2 or out[0] != g.convert(_VI_ANCHOR).strip():
        return None
    ph = _TONE_MARKS.sub("", out[1])
    if any(u in ph for u in _EN_ONLY):
        return None
    return ph


def _foreign(w: Word, in_span: bool) -> bool:
    return in_span or (w.lang == "en" and not valid_syllable(w.text.lower()))


def promotable(words: list[Word], spans: list[bool], i: int) -> bool:
    """v2 rule for a word v1 tags English inside a Vietnamese utterance: Vietnamese if it is a valid Vietnamese
    syllable (plain ASCII letters, so tone ngang), outside <en> markup, and - for EN_GUARDED words and single
    letters only - not next to an English word."""
    w = words[i]
    t = w.text
    if w.lang != "en" or spans[i] or not (t.isascii() and t.isalpha()) or not valid_syllable(t.lower()):
        return False
    if len(t) == 1 or t.lower() in EN_GUARDED:
        for j in (i - 1, i + 1):
            if 0 <= j < len(words) and words[j].lang != "punct" and _foreign(words[j], spans[j]):
                return False
    return True


def _analyze_vi_v2(text: str) -> list[Word]:
    """Frontend v2 for a Vietnamese utterance: v1's words and readings, then (1) the <en>...</en> acronym tags are
    dropped (they were never spoken) and (2) diacritic-less valid Vietnamese syllables that v1 read as English are
    read as Vietnamese (`promotable`, `vi_reading`). Every other word keeps its v1 reading byte for byte."""
    marked = _tokens_marked(normalize(text, "vi"))
    to_phonemize = [t for t, _ in marked if t not in PUNCT]
    phones = iter(_g2p().convert(to_phonemize) if to_phonemize else [])
    words, spans = [], []
    for t, inside in marked:
        if t in PUNCT:
            words.append(Word(t, "", "punct"))
        else:
            ph = next(phones).strip()
            words.append(Word(t, ph, word_language(t, "vi", ph)))
        spans.append(inside)
    out = []
    for i, w in enumerate(words):
        ph = vi_reading(w.text.lower()) if promotable(words, spans, i) else None
        out.append(Word(w.text, ph, "vi") if ph else w)
    return out
