"""Text side of Bambu without torch: sentence splitting for streaming, LLM sentence buffer, espeak-ng languages.
Shared by bambu_server.py (GPU, torch) and the CPU demo (onnxruntime)."""
import json, re
from pathlib import Path

VOCAB_JSON = Path(__file__).resolve().parent / "may_kokoro" / "kokoro_config.json"

_SENT_END = re.compile(r"(?<=[.!?…])\s+|(?<=[。！？；])\s*|\n+")
_ABBR = re.compile(r"(?:^|\s)(?:[A-ZĐ][A-Za-z]{0,3}|[a-z]{1,2})\.$")   # "TP." "ThS." "Q." "v.v." are not sentence ends


_WRAP = re.compile(r"(?<=[,;，、；])[ \t]*\n[ \t]*(?=\S)")


def unwrap(text):
    """A single line break after a comma is a wrapped line, not the end of a sentence."""
    return _WRAP.sub(" ", text)


def _ends(text, start=0):
    for m in _SENT_END.finditer(text, start):
        if m.group().strip(" \t") == "" and "\n" not in m.group() and _ABBR.search(text[:m.start()]):
            continue
        yield m


def split_sentences(text, lang="vi", max_tokens=400):
    """Sentence chunks for synthesis. A very short sentence (under 5 words in Vietnamese, 3 in other languages) is read together
    with the next one, or with the previous one at the end of the text: on its own it can sound distorted. A piece longer than ~max_tokens characters is cut again at commas."""
    if lang in ("zh", "ja"):
        max_tokens = min(max_tokens, 100)          # ~4 tokens per character; PL-BERT takes 512 at most
    out, carry = [], ""
    text, pieces, a = unwrap(text.strip()), [], 0
    for m in _ends(text):
        pieces.append(text[a:m.start()]); a = m.end()
    pieces.append(text[a:])
    for p in pieces:
        p = p.strip()
        if not p:
            continue
        p = (carry + " " + p).strip() if carry else p
        if len(p.split()) < (5 if lang == "vi" else 3) and lang not in ("zh", "ja"):
            carry = p; continue
        carry = ""
        while len(p) > max_tokens:
            cut = max(p.rfind(c, 0, max_tokens) for c in ",，、")
            cut = cut if cut > 0 else p.rfind(" ", 0, max_tokens)
            if cut <= 0: break
            out.append(p[:cut + 1].strip()); p = p[cut + 1:].strip()
        out.append(p if p[-1] in ".!?…,;:。！？；，、\"'”’)" else p + ("。" if lang in ("zh", "ja") else "."))   # title or line without a full stop
    if carry:
        if out: out[-1] = out[-1] + " " + carry
        else: out.append(carry)
    return out


class SentenceBuffer:
    """For LLM output: feed text deltas as they stream in, get back finished sentences to pass to BambuServer.speak.
        buf = SentenceBuffer()
        for delta in llm_text_stream: for s in buf.feed(delta): speak(s)
        for s in buf.flush(): speak(s)"""
    def __init__(self, min_words=5):
        self.buf, self.min_words = "", min_words

    def feed(self, delta):
        self.buf += delta; out = []
        while True:
            ms = [m for m in _ends(self.buf) if len(self.buf[:m.start()].split()) >= self.min_words]
            if not ms: break
            m = ms[0]
            if m.end() == len(self.buf): break                 # the boundary may still grow ("TP" + "." + " HCM")
            out.append(self.buf[:m.start()].strip()); self.buf = self.buf[m.end():]
        return [s for s in out if s]

    def flush(self):
        s, self.buf = self.buf.strip(), ""
        return [s] if s else []


# Languages through espeak-ng (es, fr, it, pt, hi): espeak-ng IPA -> Kokoro vocab, as Kokoro/misaki do. No Bambu training
# data in these languages, so they come out with a Vietnamese accent. Needs `pip install phonemizer` + espeak-ng.
ESPEAK_LANGS = {"es": "es", "fr": "fr-fr", "it": "it", "pt": "pt-br", "hi": "hi"}
_E2M = [("a^ɪ", "I"), ("a^ʊ", "W"), ("d^ʒ", "ʤ"), ("e^ɪ", "A"), ("t^ʃ", "ʧ"), ("ɔ^ɪ", "Y"), ("ə^l", "ᵊl"), ("o^ʊ", "O"),
        ("t^s", "ʦ"), ("d^z", "ʣ"), ("ʲ", "j"), ("ɚ", "əɹ"), ("^", ""), ("ɫ", "l"), ("ʱ", "ʰ"), ("ɦ", "h")]


def espeak_ids(text, lang):
    from phonemizer.backend import EspeakBackend
    vocab = json.load(open(VOCAB_JSON, encoding="utf8"))["vocab"]
    ph = EspeakBackend(ESPEAK_LANGS[lang], preserve_punctuation=True, with_stress=True, tie="^",
                       language_switch="remove-flags").phonemize([text])[0]
    for a, b in _E2M: ph = ph.replace(a, b)
    return [vocab[c] for c in ph if c in vocab]


def encode(text, lang="vi"):
    """Text -> Kokoro token ids, any supported language."""
    if lang in ESPEAK_LANGS:
        return espeak_ids(text, lang)
    from may_kokoro.tokens import encode_ids
    return encode_ids(text, lang)
