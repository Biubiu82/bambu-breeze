"""Grow symbols_v1.json from text samples. Append-only: existing ids never move.

    python -m mirent_voice.text.build_symbols --vi-arrow <file> --en-parquet <file> [--limit N]
"""
from __future__ import annotations

import argparse
from collections import Counter

from .frontend import FRONTEND_V1, FRONTEND_VERSIONS
from .language import analyze
from .tokenizer import PUNCTUATION, SPECIALS, IpaTokenizer, SymbolTable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vi-arrow")
    ap.add_argument("--en-parquet")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--frontend", default=FRONTEND_V1, choices=FRONTEND_VERSIONS)
    a = ap.parse_args()

    from ..data import read_en_parquet, read_vi_arrow

    table = SymbolTable()
    for s in SPECIALS + PUNCTUATION:
        table.id(s, grow=True)
    tok = IpaTokenizer(table, grow=True)
    counts = Counter()
    sources = []
    if a.vi_arrow:
        sources.append(("vi", (r["text"] for r in read_vi_arrow(a.vi_arrow, a.limit, audio=False))))
    if a.en_parquet:
        sources.append(("en", (r["text"] for r in read_en_parquet(a.en_parquet, a.limit, audio=False))))
    for lang, texts in sources:
        for t in texts:
            enc = tok.encode(analyze(t, lang, frontend=a.frontend))
            counts.update(table.symbols[i] for i in enc.phone_ids)
    table.save()
    print(f"{len(table)} symbols")
    print(" ".join(f"{s}:{c}" for s, c in counts.most_common()))


if __name__ == "__main__":
    main()
