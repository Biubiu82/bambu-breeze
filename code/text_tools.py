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


# Years the way people say them: "nam 2024" -> "hai nghin khong tram hai tu", not "... hai muoi bon". Years only: amounts and
# counts keep the full reading. Done on the raw text at synthesis time, so training text is not touched.
_D = "không một hai ba bốn năm sáu bảy tám chín".split()
_YEAR_AFTER = re.compile(r"(?i)\b(năm|tết|giai đoạn|niên khóa|niên khoá|khóa|khoá|mùa)( +)((?:19|20)\d\d)(?=\D|$)(?![.,/:%]\d)( *(?:[-–]|đến|tới|và) *(?:năm +)?(?:19|20)\d\d(?!\d|[.,/:%-]\d))?")
_YEAR_SPAN = re.compile(r"(?i)\b(từ +)((?:19|20)\d\d)( +(?:đến|tới) +)((?:19|20)\d\d)(?!\d|[.,/:%-]\d)(?= *(?:[.,;:!?)]|$))")
_DATE = re.compile(r"(?i)(?<![\d/.-])(ngày +)?(0?[1-9]|[12]\d|3[01])([/-])(0?[1-9]|1[0-2])\3((?:19|20)\d\d)(?![\d/-]|[.,]\d)")
_MONTH = re.compile(r"(?i)\b(tháng +)(0?[1-9]|1[0-2])[/-]((?:19|20)\d\d)(?![\d/-]|[.,]\d)")


def year_words(y):
    """'2024' -> 'hai nghìn không trăm hai tư'; '2004' / '2010' / '2011' / '2020' as usual."""
    t, u = int(y[2]), int(y[3]); head = "một nghìn chín trăm" if y[:2] == "19" else "hai nghìn không trăm"
    if t == 0: return head if y[2:] == "00" and y[0] == "1" else "hai nghìn" if u == 0 else f"{head} lẻ {_D[u]}"
    last = {1: "mốt" if t > 1 else "một", 4: "tư" if t > 1 else "bốn", 5: "lăm"}.get(u, _D[u])
    if t == 1: return f"{head} mười" + (f" {last}" if u else "")
    return f"{head} {_D[t]} " + (last if u else "mươi")


def short_years(text):
    sub = lambda s: re.sub(r"(?:19|20)\d\d", lambda m: year_words(m[0]), s)
    text = _DATE.sub(lambda m: f"{m[1] or 'ngày '}{int(m[2])} tháng {int(m[4])} năm {year_words(m[5])}", text)
    text = _MONTH.sub(lambda m: f"{m[1]}{int(m[2])} năm {year_words(m[3])}", text)
    text = _YEAR_AFTER.sub(lambda m: m[1] + m[2] + year_words(m[3]) + sub(re.sub(r"^ *[-–] *", " đến ", m[4] or "")), text)
    return _YEAR_SPAN.sub(lambda m: m[1] + year_words(m[2]) + m[3] + year_words(m[4]), text)


def encode(text, lang="vi"):
    """Text -> Kokoro token ids, any supported language."""
    if lang in ESPEAK_LANGS:
        return espeak_ids(text, lang)
    from may_kokoro.tokens import encode_ids
    return encode_ids(short_years(text) if lang == "vi" else text, lang)
