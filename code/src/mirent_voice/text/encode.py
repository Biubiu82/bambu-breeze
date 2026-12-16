"""Text -> Encoded ids, the ONE path shared by the TTS cache (v2/prep.py pass1) and the PL-BERT text corpus
(corpus_phon.py), so both see identical token ids. No torch import here (corpus_phon runs it in many workers).

    tok = make_tokenizer("v3")
    enc = encode_text(text, lang, tok, "v3")      # may raise (bad text): callers count the exception type
    reason = text_reject(enc, tok)                # None | "too_few_phones" | "unknown_symbol"
"""
from __future__ import annotations

from .frontend import FRONTEND_V3
from .tokenizer import Encoded, IpaTokenizer


def make_tokenizer(frontend: str) -> IpaTokenizer:
    if frontend == FRONTEND_V3:
        from .cjk import v3_table
        return IpaTokenizer(v3_table())
    return IpaTokenizer()


def encode_text(text: str, lang: str, tok: IpaTokenizer, frontend: str) -> Encoded:
    """vi/en: analyze (sea-g2p) + IpaTokenizer.encode; zh/ja: text.cjk.encode_cjk (frontend v3 only)."""
    if lang in ("zh", "ja"):
        if frontend != FRONTEND_V3:
            raise ValueError(f"{lang!r} needs frontend v3, got {frontend!r}")
        from .cjk import encode_cjk
        return encode_cjk(text, lang, tok.table)
    from .language import analyze
    return tok.encode(analyze(text, lang, frontend=frontend))


def text_reject(enc: Encoded, tok: IpaTokenizer) -> str | None:
    """The text-only rejects of prep pass1 (same order)."""
    if len(enc) < 3:
        return "too_few_phones"
    if tok.table.id("<unk>") in enc.phone_ids:
        return "unknown_symbol"
    return None
