"""Compare two text-frontend versions on real text (CPU): which sentences / words change, and how.

    python -m mirent_voice.text.frontend_diff --jsonl <file>[:<lang key>] ... --out report.json [--old v1 --new v2]
        [--limit N] [--sample 50]

Each jsonl row needs "text"; the language comes from the given key (e.g. manifest.jsonl:lang) or is "vi". The report
(per file and in total): sentences / words compared and changed, changed sentences in %, words whose reading changed
(with before / after phonemes and counts), dropped words (v2: the "<en>" acronym tags), unknown symbols of the new
version, and a seeded random sample of changed sentences for checking by ear / eye. Used for docs/FRONTEND-V2.md;
run it again before releasing any later version.
"""
from __future__ import annotations

import argparse
import difflib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .frontend import FRONTEND_V1, FRONTEND_V2, FRONTEND_VERSIONS
from .language import analyze
from .tokenizer import IpaTokenizer


def diff_sentence(text, lang, old, new):
    """-> (changes, dropped, n_words_old): changes = [(i_old, word, old phonemes/lang, new phonemes/lang)]."""
    a, b = analyze(text, lang, frontend=old), analyze(text, lang, frontend=new)
    sm = difflib.SequenceMatcher(a=[w.text for w in a], b=[w.text for w in b], autojunk=False)
    changes, dropped = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                if (a[i].phonemes, a[i].lang) != (b[j].phonemes, b[j].lang):
                    changes.append((i, a[i].text, f"{a[i].phonemes}/{a[i].lang}", f"{b[j].phonemes}/{b[j].lang}"))
        else:
            dropped += [a[i].text for i in range(i1, i2)]
            changes += [(None, b[j].text, "-", f"{b[j].phonemes}/{b[j].lang}") for j in range(j1, j2)]
    return a, b, changes, dropped


def run(files, old=FRONTEND_V1, new=FRONTEND_V2, limit=None, sample=50, seed=0):
    tok = IpaTokenizer()
    report, pool = {"old": old, "new": new, "files": {}}, []
    tot = Counter()
    words_all, ex = Counter(), defaultdict(list)
    for spec in files:
        path, key = spec, None
        head, sep, tail = spec.rpartition(":")
        if sep and tail.isidentifier() and not Path(spec).exists():      # "file:lang"; a drive letter is not a key
            path, key = head, tail
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        rows = rows[:limit] if limit else rows
        c = Counter()
        for r in rows:
            lang = r.get(key, "vi") if key else "vi"
            a, b, changes, dropped = diff_sentence(r["text"], lang, old, new)
            n_words = sum(w.lang != "punct" for w in a)
            tok.encode(b)
            c["sentences"] += 1
            c["words"] += n_words
            c[f"sentences_{lang}"] += 1
            changed = [ch for ch in changes if ch[0] is not None]
            if changed or dropped:
                c["sentences_changed"] += 1
                c[f"sentences_changed_{lang}"] += 1
                pool.append({"file": Path(path).name, "text": r["text"],
                             "changes": [f"{w}: {p} -> {q}" for _, w, p, q in changed] +
                                        ([f"dropped: {' '.join(dropped)}"] if dropped else [])})
            if changed:
                c["sentences_reread"] += 1
            if dropped:
                c["sentences_markup"] += 1
            c["words_changed"] += len(changed)
            c["words_dropped"] += len(dropped)
            for _, w, p, q in changed:
                words_all[(w, p, q)] += 1
                if len(ex[(w, p, q)]) < 2:
                    ex[(w, p, q)].append(r["text"][:140])
        c["pct_sentences_changed"] = round(100 * c["sentences_changed"] / max(1, c["sentences"]), 2)
        c["pct_words_changed"] = round(100 * (c["words_changed"] + c["words_dropped"]) / max(1, c["words"]), 3)
        report["files"][spec] = dict(c)
        tot.update({k: v for k, v in c.items() if not k.startswith("pct")})
    tot["pct_sentences_changed"] = round(100 * tot["sentences_changed"] / max(1, tot["sentences"]), 2)
    tot["pct_words_changed"] = round(100 * (tot["words_changed"] + tot["words_dropped"]) / max(1, tot["words"]), 3)
    report["total"] = dict(tot)
    report["unknown_symbols_new"] = dict(tok.table.unknown)
    report["top_words"] = [{"word": w, "old": p, "new": q, "count": n, "examples": ex[(w, p, q)]}
                           for (w, p, q), n in words_all.most_common()]
    report["sample"] = random.Random(seed).sample(pool, min(sample, len(pool)))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", nargs="+", required=True, help="file[:lang key]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--old", default=FRONTEND_V1, choices=FRONTEND_VERSIONS)
    ap.add_argument("--new", default=FRONTEND_V2, choices=FRONTEND_VERSIONS)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sample", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rep = run(a.jsonl, a.old, a.new, a.limit, a.sample, a.seed)
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"total": rep["total"], "files": rep["files"], "unknown": rep["unknown_symbols_new"]},
                     ensure_ascii=False, indent=1))
    for t in rep["top_words"][:40]:
        print(f"{t['count']:6d}  {t['word']:10s} {t['old']:16s} -> {t['new']}")


if __name__ == "__main__":
    main()
